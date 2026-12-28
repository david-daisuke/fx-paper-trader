"""自動売買エンジンのメインスケジューラ・状態復元・コマンドライン実行エントリポイント。

5分ごと（デフォルト `POLL_INTERVAL_SEC=300`）に1サイクルを回し、以下の順番で処理を進めます。
1. 最新の為替レート（5分足）を取得してDBへ保存
2. 保有中ポジションの利確・損切り・時間切れ決済・建値移動・トレーリングストップを処理
3. 毎朝7時(JST)を過ぎていれば日次スワップポイントを付与
4. 証拠金維持率をチェックし、50%未満なら強制ロスカットを実行
5. 前回学習から24時間以上経っていれば LightGBM モデルを再学習
6. 全15ペアの特徴量と予測スコアを計算し、市場が開いていれば新規エントリーを発注
7. 資産推移と死活監視用の heartbeat（生存時刻）を記録し、毎朝7時なら日次レポートを出力

実行モード:
  python main.py                 # 常駐モード（Docker コンテナの通常運用）
  python main.py --once          # 1サイクルだけ実行して終了（本番DBに反映）
  python main.py --dry-run       # 本番DBを一時コピーして1サイクル＋レポート出力（本番DBは一切変更しない）
      [--ignore-market-hours]    # 週末などの市場クローズ判定を無視して発注テストまで行う
      [--synthetic]              # yfinance を使わずオフライン合成データで動かす
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import market_data as md
from broker_sim import Broker
from config import PAIRS, Settings
from database import Database, from_iso, to_iso, utcnow
from features import build_features, latest_feature_rows, training_set
from model import Scorer
from report_generator import generate_report
from strategy import StrategyEngine

log = logging.getLogger("engine")
JST = ZoneInfo("Asia/Tokyo")

# 特徴量計算・再学習のためにDBから読み込む1ペアあたりの直近ローソク足本数（5分足6000本 ≈ 約3週間分）
BAR_LIMIT = 6000


class Engine:
    """データ取得・モデル学習・戦略執行・レポート出力を統合して回すメインエンジンクラス。"""

    def __init__(self, settings: Settings, db: Database | None = None, synthetic: bool = False,
                 ignore_market_hours: bool = False, daily_reports: bool = True):
        self.s = settings
        self.daily_reports = daily_reports
        self.db = db or Database(settings.db_path)
        self.broker = Broker(self.db, settings)
        self.strategy = StrategyEngine(self.broker, settings)
        self.scorer = Scorer(settings.model_path, settings.min_train_samples)
        self.pairs = list(settings.pairs)
        self.synthetic = synthetic
        self.ignore_market_hours = ignore_market_hours
        self._stop = False
        self.phase6_bridge = None
        if self.s.phase7_mode or self.s.phase7_candidate_config:
            from phase7_live_bridge import Phase7LiveBridge

            self.phase6_bridge = Phase7LiveBridge(
                settings=self.s, db=self.db, broker=self.broker, synthetic=self.synthetic
            )
            needed = sorted(set(self.phase6_bridge.target_pairs) | {"USDJPY"})
            self.pairs = [p for p in needed if p in settings.pairs]
        elif self.s.phase6_mode or self.s.phase6_candidate_config:
            from phase6_live_bridge import Phase6LiveBridge

            self.phase6_bridge = Phase6LiveBridge(
                settings=self.s, db=self.db, broker=self.broker, synthetic=self.synthetic
            )
            # P6_D 対象5ペア＋円換算に必要なペアのみ取得して負荷とノイズを最小化
            needed = sorted(set(self.phase6_bridge.target_pairs) | {"USDJPY"})
            self.pairs = [p for p in needed if p in settings.pairs]

    # ------------------------------------------------------------ 価格データの取得・補充
    def fetch(self, period: str) -> int:
        """yfinance から価格を取得してDBへ保存する（合成モード時や `ALLOW_SYNTHETIC=1` 時は合成データで補完）。"""
        n = 0
        if not self.synthetic:
            try:
                data = md.fetch_yfinance(self.pairs, period, self.s.yf_interval)
                for p, df in data.items():
                    n += md.store_bars(self.db, p, df)
                got = sum(1 for df in data.values() if not df.empty)
                log.info("yfinance 取得: %d/%d ペア, %d 本", got, len(self.pairs), n)
                if got > 0:
                    return n
            except Exception as e:  # noqa: BLE001
                log.warning("yfinance 取得エラー: %s", e)
            if not self.s.allow_synthetic:
                return n
            log.warning("ALLOW_SYNTHETIC=1 のため合成データで継続します")
        return self.extend_synthetic()

    def extend_synthetic(self) -> int:
        """オフライン検証用に、DBの最終価格から滑らかにつながる新しい合成ローソク足を生成して追加する。"""
        now = utcnow()
        n = 0
        freq_min = 60 if self.s.yf_interval == "1h" else 5
        step_sec = freq_min * 60
        vol = 0.0020 if freq_min == 60 else 0.0006
        last_rows = {r["pair"]: r for r in self.db.query(
            "SELECT pair, MAX(ts) ts, close FROM prices GROUP BY pair")}
        seed = int(now.timestamp()) % (2 ** 31)
        if not last_rows:
            data = md.synthetic_bars(self.pairs, n=4000, end=now, seed=seed, freq_min=freq_min, vol=vol)
        else:
            last_ts = min(from_iso(r["ts"]) for r in last_rows.values())
            k = int((now - last_ts).total_seconds() // step_sec)
            if k <= 0:
                return 0
            data = md.synthetic_bars(self.pairs, n=min(k, 4000), end=now, seed=seed, freq_min=freq_min, vol=vol)
            for p, df in data.items():
                if p in last_rows:
                    # 既存の最終終値と新しい合成バーの始値が段差なくつながるようスケールを合わせる
                    df[md.COLS] *= last_rows[p]["close"] / df["open"].iloc[0]
                    data[p] = df[df.index > pd.Timestamp(from_iso(last_rows[p]["ts"]))]
        for p, df in data.items():
            n += md.store_bars(self.db, p, df)
        log.info("合成データ追加: %d 本", n)
        return n

    def load_bars(self) -> dict[str, pd.DataFrame]:
        """全対象ペアの直近 `BAR_LIMIT` 本のローソク足をDBから読み込む。"""
        return {p: md.load_bars(self.db, p, BAR_LIMIT) for p in self.pairs}

    # ------------------------------------------------------------ 起動時の初期化・状態復元
    def bootstrap(self) -> None:
        """起動時に一度だけ呼ばれ、口座・保有建玉の復元、初回データ取得、モデルの読込または初回学習を行う。"""
        acct = self.broker.account_summary({})  # 口座レコードの存在を保証
        opens = self.broker.open_positions()
        log.info(
            "状態復元: mode=%s / 残高 %.0f円 / 建玉 %d 件 / 最終スワップ付与日 %s",
            self.s.execution_mode,
            acct["balance"],
            len(opens),
            self.db.get_state("last_swap_date", "-"),
        )
        cnt = self.db.query("SELECT COUNT(*) c FROM prices")[0]["c"]
        if self.phase6_bridge is not None:
            pair_counts = {
                r["pair"]: int(r["c"])
                for r in self.db.query("SELECT pair, COUNT(*) c FROM prices GROUP BY pair")
            }
            missing_history = any(pair_counts.get(p, 0) < 1000 for p in self.pairs)
            self.fetch(self.s.yf_period if (cnt < 5000 or missing_history) else "5d")
            self.phase6_bridge.train_and_select_pairs(self.load_bars(), utcnow())
            return
        # DBがまだほぼ空なら設定期間をまとめて取得し、2回目以降の起動なら直近5日分だけ差分取得する
        self.fetch(self.s.yf_period if cnt < 1000 else "5d")
        self.scorer.load()
        if self.scorer.booster is None or self.retrain_due(utcnow()):
            self.train(self.load_bars())

    def retrain_due(self, now: datetime) -> bool:
        """前回のモデル学習から `retrain_interval_hours`（デフォルト24時間）以上経過したか判定する。"""
        last = self.db.get_state("last_train_at")
        return last is None or now - from_iso(last) >= timedelta(hours=self.s.retrain_interval_hours)

    def train(self, bars) -> dict:
        """特徴量を構築してモデルを再学習し、学習日時と精度メトリクスを `state` テーブルへ記録する。"""
        m = self.scorer.train(training_set(build_features(bars)))
        self.db.set_state("last_train_at", to_iso(utcnow()))
        self.db.set_state("model_metrics", str(m))
        self.db.set_state("model_source", self.scorer.source)
        return m

    # ------------------------------------------------------------ 定期実行の1サイクル処理
    def cycle(self, now: datetime | None = None, fetch: bool = True) -> dict:
        """5分ごとに実行される1サイクル分の全処理（価格更新→決済管理→スワップ→ロスカット→予測→新規発注→記録）。"""
        now = now or utcnow()
        if fetch:
            self.fetch("5d")
        bars = self.load_bars()
        rates = md.latest_rates(bars)
        missing = [p for p in self.pairs if p not in rates]
        if missing:
            log.warning("価格なし: %s", missing)
        result = {"ts": to_iso(now), "closed": [], "opened": [], "swap": 0, "losscut": 0}

        last_ts = max((df.index[-1].to_pydatetime() for df in bars.values() if not df.empty), default=None)
        closed = md.is_market_closed(now, last_ts, self.s.stale_minutes)
        market_open = self.ignore_market_hours or not closed
        result["market_open"] = market_open

        if self.phase6_bridge is not None:
            p6_res = self.phase6_bridge.run_cycle(
                raw_bars=bars,
                rates=rates,
                now_utc=now,
                market_open=market_open,
                retrain_needed=self.retrain_due(now),
            )
            result.update(p6_res)
            acct = self.broker.record_equity(rates, now)
            result["account"] = acct
            self.db.set_state("heartbeat", to_iso(utcnow()))
            log.info(
                "Phase6サイクル完了 [mode=%s pattern=%s]: 新規 %d / 決済 %d / guard=%s(%s) / active=%s / 有効証拠金 %.0f円 / 建玉 %d",
                p6_res["execution_mode"],
                self.phase6_bridge.pattern_name,
                len(result["opened"]),
                len(result["closed"]),
                p6_res["guard_action"],
                p6_res["guard_trigger"],
                ",".join(p6_res["active_pairs"]),
                acct["equity"],
                acct["open_positions"],
            )
            if self.daily_reports and self.daily_report_due(now):
                generate_report(self.db, self.s, rates, prefix="daily")
                self.db.set_state("last_daily_report_date", now.astimezone(JST).date().isoformat())
            return result

        # 1. 既存ポジションの利確・損切り・時間切れ・SL移動
        result["closed"] = self.strategy.manage_positions(bars, rates)
        # 2. 日次スワップポイント付与（毎朝7時JST以降に1日1回）
        result["swap"] = self.broker.apply_daily_swap(now)
        # 3. 証拠金維持率チェックと強制ロスカット
        result["losscut"] = self.broker.check_losscut(rates, now)

        # 4. 24時間ごとのモデル自動再学習
        if self.retrain_due(now):
            self.train(bars)

        # 5. 最新バーの特徴量計算とモデル予測スコアの保存
        feats = build_features(bars)
        scored = self.scorer.score(latest_feature_rows(feats))
        if not scored.empty:
            self.db.conn.executemany(
                "INSERT OR REPLACE INTO signals VALUES (?,?,?,?,?,?,?)",
                [(to_iso(ts.to_pydatetime()), r["pair"], float(r["prob_up"]), float(r["expected_value"]),
                  float(r["str_diff_12"]), float(r["atr"]), r["source"]) for ts, r in scored.iterrows()])

        # 6. 市場オープン判定と新規エントリー発注
        if not market_open:
            log.info("市場クローズ中 (最新バー %s) → 新規発注なし", last_ts)
        result["opened"] = self.strategy.generate_entries(scored, rates, now, market_open)

        # 7. 有効証拠金履歴の保存と Docker ヘルスチェック用の heartbeat 更新
        acct = self.broker.record_equity(rates, now)
        result["account"] = acct
        self.db.set_state("heartbeat", to_iso(utcnow()))
        log.info("サイクル完了: 新規 %d / 決済 %d / 有効証拠金 %.0f円 / 建玉 %d", len(result["opened"]),
                 len(result["closed"]), acct["equity"], acct["open_positions"])

        # 8. 毎朝7時（JST）以降、当日分の取引報告書がまだ作られていなければ自動生成する
        if self.daily_reports and self.daily_report_due(now):
            generate_report(self.db, self.s, rates, prefix="daily")
            self.db.set_state("last_daily_report_date", now.astimezone(JST).date().isoformat())
        return result

    def daily_report_due(self, now: datetime) -> bool:
        """日本時間で指定時刻（朝7時）を過ぎており、かつ今日の日次レポートが未出力かどうかを判定する。"""
        jst = now.astimezone(JST)
        return jst.hour >= self.s.daily_report_hour_jst and \
            self.db.get_state("last_daily_report_date") != jst.date().isoformat()

    # ------------------------------------------------------------ 常駐ループと安全な終了処理
    def stop(self, *_):
        """Docker 停止（SIGTERM）や Ctrl+C（SIGINT）を受け取ったときにフラグを立て、現在のサイクル完了後に安全終了させる。"""
        log.info("停止シグナル受信")
        self._stop = True

    def run_forever(self):
        """停止シグナルを受け取るまで、`poll_interval_sec`（5分）間隔でサイクルを繰り返し実行する。"""
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        self.bootstrap()
        while not self._stop:
            t0 = time.time()
            try:
                self.cycle()
            except Exception:  # noqa: BLE001
                # 一時的な通信エラー等で1回失敗してもプロセスを落とさず、次の5分後に自動で再試行する
                log.exception("サイクル失敗 (次回再試行)")
            # 停止シグナルにすぐ反応できるよう、1秒刻みでスリープしながら次の実行時刻を待つ
            while not self._stop and time.time() - t0 < self.s.poll_interval_sec:
                time.sleep(1)
        self.db.close()
        log.info("正常終了")


def dry_run(settings: Settings, synthetic: bool, ignore_market_hours: bool) -> dict:
    """本番DBを一時ディレクトリへ丸ごとバックアップコピーし、本番データを一切汚さずに1サイクル＋レポート出力を試す。"""
    tmpdir = tempfile.mkdtemp(prefix="fx_dryrun_")
    tmp_db = os.path.join(tmpdir, "dryrun.db")
    if os.path.exists(settings.db_path):
        # SQLite 公式のオンラインバックアップAPIを使うため、稼働中の本番DBからも安全にコピーできる
        src = sqlite3.connect(settings.db_path)
        dst = sqlite3.connect(tmp_db)
        src.backup(dst)
        src.close()
        dst.close()
    model_src = settings.model_path
    s2 = Settings(**{**settings.__dict__, "db_path": tmp_db, "model_path": os.path.join(tmpdir, "model.txt")})
    if os.path.exists(model_src):
        import shutil
        shutil.copyfile(model_src, s2.model_path)
    eng = Engine(s2, synthetic=synthetic, ignore_market_hours=ignore_market_hours, daily_reports=False)
    eng.bootstrap()
    res = eng.cycle(fetch=False)
    # update_latest=False にすることで、本番の latest.html をドライラン結果で上書きしないようにする
    rep = generate_report(eng.db, s2, prefix="dryrun", out_dir=settings.report_dir, update_latest=False)
    log.info("ドライラン完了: 新規 %d 件 / レポート %s", len(res["opened"]), rep["paths"]["html"])
    print({"opened": res["opened"], "market_open": res["market_open"], "model": eng.scorer.source,
           "metrics": eng.scorer.metrics, "report": rep["paths"]})
    return rep


def main(argv=None):
    """CLI引数を解析して、ドライラン・1回実行・常駐ループのいずれかのモードでエンジンを起動する。"""
    logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), stream=sys.stdout,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--ignore-market-hours", action="store_true")
    a = ap.parse_args(argv)
    cfg = Settings.from_env()
    if a.dry_run:
        dry_run(cfg, a.synthetic, a.ignore_market_hours)
        return
    eng = Engine(cfg, synthetic=a.synthetic, ignore_market_hours=a.ignore_market_hours)
    if a.once:
        eng.bootstrap()
        eng.cycle(fetch=False)
        return
    eng.run_forever()


if __name__ == "__main__":
    main()
