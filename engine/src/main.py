"""メインスケジューラ＆状態復元ループ。

usage:
  python main.py                 # 常駐 (POLL_INTERVAL_SEC ごとにサイクル)
  python main.py --once          # 1サイクルのみ実行 (本番DBに反映)
  python main.py --dry-run       # DBの一時コピーで1サイクル + レポート生成 (本番DBは不変)
      [--ignore-market-hours]    # 週末/データ鮮度によるクローズ判定を無視して発注判定まで実行
      [--synthetic]              # yfinance を使わず合成データで実行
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
BAR_LIMIT = 6000  # 特徴量・学習に使う直近本数/ペア (約3週間)


class Engine:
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

    # ------------------------------------------------------------ データ
    def fetch(self, period: str) -> int:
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
        now = utcnow()
        n = 0
        last_rows = {r["pair"]: r for r in self.db.query(
            "SELECT pair, MAX(ts) ts, close FROM prices GROUP BY pair")}
        seed = int(now.timestamp()) % (2 ** 31)
        if not last_rows:
            data = md.synthetic_bars(self.pairs, n=4000, end=now, seed=seed)
        else:
            last_ts = min(from_iso(r["ts"]) for r in last_rows.values())
            k = int((now - last_ts).total_seconds() // 300)
            if k <= 0:
                return 0
            data = md.synthetic_bars(self.pairs, n=min(k, 4000), end=now, seed=seed)
            for p, df in data.items():
                if p in last_rows:
                    df[md.COLS] *= last_rows[p]["close"] / df["open"].iloc[0]
                    data[p] = df[df.index > pd.Timestamp(from_iso(last_rows[p]["ts"]))]
        for p, df in data.items():
            n += md.store_bars(self.db, p, df)
        log.info("合成データ追加: %d 本", n)
        return n

    def load_bars(self) -> dict[str, pd.DataFrame]:
        return {p: md.load_bars(self.db, p, BAR_LIMIT) for p in self.pairs}

    # ------------------------------------------------------------ 起動・復元
    def bootstrap(self) -> None:
        acct = self.broker.account_summary({})  # 口座行を保証
        opens = self.broker.open_positions()
        log.info("状態復元: 残高 %.0f円 / 建玉 %d 件 / 最終スワップ付与日 %s", acct["balance"], len(opens),
                 self.db.get_state("last_swap_date", "-"))
        cnt = self.db.query("SELECT COUNT(*) c FROM prices")[0]["c"]
        self.fetch(self.s.yf_period if cnt < 1000 else "5d")
        self.scorer.load()
        if self.scorer.booster is None or self.retrain_due(utcnow()):
            self.train(self.load_bars())

    def retrain_due(self, now: datetime) -> bool:
        last = self.db.get_state("last_train_at")
        return last is None or now - from_iso(last) >= timedelta(hours=self.s.retrain_interval_hours)

    def train(self, bars) -> dict:
        m = self.scorer.train(training_set(build_features(bars)))
        self.db.set_state("last_train_at", to_iso(utcnow()))
        self.db.set_state("model_metrics", str(m))
        self.db.set_state("model_source", self.scorer.source)
        return m

    # ------------------------------------------------------------ 1サイクル
    def cycle(self, now: datetime | None = None, fetch: bool = True) -> dict:
        now = now or utcnow()
        if fetch:
            self.fetch("5d")
        bars = self.load_bars()
        rates = md.latest_rates(bars)
        missing = [p for p in self.pairs if p not in rates]
        if missing:
            log.warning("価格なし: %s", missing)
        result = {"ts": to_iso(now), "closed": [], "opened": [], "swap": 0, "losscut": 0}

        result["closed"] = self.strategy.manage_positions(bars, rates)
        result["swap"] = self.broker.apply_daily_swap(now)
        result["losscut"] = self.broker.check_losscut(rates, now)

        if self.retrain_due(now):
            self.train(bars)

        feats = build_features(bars)
        scored = self.scorer.score(latest_feature_rows(feats))
        if not scored.empty:
            self.db.conn.executemany(
                "INSERT OR REPLACE INTO signals VALUES (?,?,?,?,?,?,?)",
                [(to_iso(ts.to_pydatetime()), r["pair"], float(r["prob_up"]), float(r["expected_value"]),
                  float(r["str_diff_12"]), float(r["atr"]), r["source"]) for ts, r in scored.iterrows()])

        last_ts = max((df.index[-1].to_pydatetime() for df in bars.values() if not df.empty), default=None)
        closed = md.is_market_closed(now, last_ts, self.s.stale_minutes)
        market_open = self.ignore_market_hours or not closed
        result["market_open"] = market_open
        if not market_open:
            log.info("市場クローズ中 (最新バー %s) → 新規発注なし", last_ts)
        result["opened"] = self.strategy.generate_entries(scored, rates, now, market_open)

        acct = self.broker.record_equity(rates, now)
        result["account"] = acct
        self.db.set_state("heartbeat", to_iso(utcnow()))
        log.info("サイクル完了: 新規 %d / 決済 %d / 有効証拠金 %.0f円 / 建玉 %d", len(result["opened"]),
                 len(result["closed"]), acct["equity"], acct["open_positions"])

        if self.daily_reports and self.daily_report_due(now):
            generate_report(self.db, self.s, rates, prefix="daily")
            self.db.set_state("last_daily_report_date", now.astimezone(JST).date().isoformat())
        return result

    def daily_report_due(self, now: datetime) -> bool:
        jst = now.astimezone(JST)
        return jst.hour >= self.s.daily_report_hour_jst and \
            self.db.get_state("last_daily_report_date") != jst.date().isoformat()

    # ------------------------------------------------------------ 常駐
    def stop(self, *_):
        log.info("停止シグナル受信")
        self._stop = True

    def run_forever(self):
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        self.bootstrap()
        while not self._stop:
            t0 = time.time()
            try:
                self.cycle()
            except Exception:  # noqa: BLE001
                log.exception("サイクル失敗 (次回再試行)")
            while not self._stop and time.time() - t0 < self.s.poll_interval_sec:
                time.sleep(1)
        self.db.close()
        log.info("正常終了")


def dry_run(settings: Settings, synthetic: bool, ignore_market_hours: bool) -> dict:
    """本番DBの一時コピー上で bootstrap + 1サイクル + レポート生成。"""
    tmpdir = tempfile.mkdtemp(prefix="fx_dryrun_")
    tmp_db = os.path.join(tmpdir, "dryrun.db")
    if os.path.exists(settings.db_path):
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
    rep = generate_report(eng.db, s2, prefix="dryrun", out_dir=settings.report_dir, update_latest=False)
    log.info("ドライラン完了: 新規 %d 件 / レポート %s", len(res["opened"]), rep["paths"]["html"])
    print({"opened": res["opened"], "market_open": res["market_open"], "model": eng.scorer.source,
           "metrics": eng.scorer.metrics, "report": rep["paths"]})
    return rep


def main(argv=None):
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
