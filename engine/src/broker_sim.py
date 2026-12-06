"""仮想FXブローカー（口座残高・証拠金・疑似スプレッド・約定判定・日次スワップ・強制ロスカット）を再現するモジュール。

実際のFX業者の取引ルールに近づけるため、以下の仕組みを忠実にシミュレートしています。
- **Bid（売値）/ Ask（買値）**: 仲値（mid）からスプレッドの半分だけ不利な価格で新規・決済が約定する
- **円換算と必要証拠金**: 外貨建てペア（EURUSD や EURGBP など）もリアルタイムの対円レートで円換算する
- **保守的な約定判定**: 同じ5分足の中で損切り(SL)と利確(TP)の両方に届いた場合は、都合の良い結果にならないよう「SL優先」とする
- **窓開け（ギャップ）再現**: 週末明けなどで始値がすでにSL/TPを飛び越えていた場合は、始値（スリッページ込み）で約定する
- **スワップポイント**: 毎朝7時(JST)に金利差調整額を付与し、木曜朝は週末3日分（水曜NYクローズ持ち越し分）を付与する
- **ロスカット**: 証拠金維持率が基準（デフォルト50%）を下回ったら、全ポジションを成行で強制決済する
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from config import Settings, quote_to_jpy
from database import Database, from_iso, to_iso, utcnow

log = logging.getLogger(__name__)
JST = ZoneInfo("Asia/Tokyo")

# 売買方向を数値（買い=+1、売り=-1）に変換する辞書。損益やSL/TP計算の式を1本化するために使います。
DIR = {"BUY": 1, "SELL": -1}


@dataclass
class Bar:
    """1本のローソク足（時刻・始値・高値・安値・終値）を表すシンプルなデータ構造。"""

    ts: datetime
    open: float
    high: float
    low: float
    close: float


class Broker:
    """仮想口座の状態管理・発注・決済・スワップ付与・ロスカット判定を行うクラス。"""

    def __init__(self, db: Database, settings: Settings):
        self.db = db
        self.s = settings
        # 初回起動時のみ初期残高で口座レコードを作成する（既存DBなら何もしない）
        db.init_account(settings.initial_balance)

    # ------------------------------------------------------------ 価格（Bid / Ask）計算
    def bid_ask(self, pair: str, mid: float) -> tuple[float, float]:
        """仲値（mid）から売値（Bid）と買値（Ask）を計算して返す。

        Bid = 仲値 − スプレッド/2（トレーダーが売るときの価格、安い方）
        Ask = 仲値 ＋ スプレッド/2（トレーダーが買うときの価格、高い方）
        """
        half = self.s.pairs[pair].spread / 2
        return mid - half, mid + half

    def exec_price(self, pair: str, side: str, mid: float, opening: bool) -> float:
        """注文が実際に約定する価格（Ask または Bid）を返す。

        - 買い(BUY)の新規注文 / 売り(SELL)の決済注文（買い戻し） → 市場から「買う」ので Ask（高い方）
        - 売り(SELL)の新規注文 / 買い(BUY)の決済注文（転売）     → 市場へ「売る」ので Bid（安い方）
        """
        bid, ask = self.bid_ask(pair, mid)
        buy_side = (side == "BUY") == opening
        return ask if buy_side else bid

    # ------------------------------------------------------------ 口座・ポジション照会
    def balance(self) -> float:
        """現在の確定口座残高（決済済み損益のみ反映された円残高）を返す。"""
        return float(self.db.query("SELECT balance FROM account WHERE id=1")[0]["balance"])

    def initial_balance(self) -> float:
        """運用開始時の初期口座残高（円）を返す。"""
        return float(self.db.query("SELECT initial_balance FROM account WHERE id=1")[0]["initial_balance"])

    def open_positions(self, pair: str | None = None, strategy: str | None = None) -> list[dict]:
        """現在保有中（未決済: status='OPEN'）のポジション一覧を取得する。ペアや戦略での絞り込みも可能。"""
        sql, params = "SELECT * FROM positions WHERE status='OPEN'", []
        if pair:
            sql += " AND pair=?"
            params.append(pair)
        if strategy:
            sql += " AND strategy=?"
            params.append(strategy)
        return [dict(r) for r in self.db.query(sql + " ORDER BY id", params)]

    def get_position(self, pid: int) -> dict:
        """指定IDのポジション情報を1件取得して辞書で返す。"""
        return dict(self.db.query("SELECT * FROM positions WHERE id=?", (pid,))[0])

    def margin_required(self, pair: str, mid: float, units: int, rates: dict[str, float]) -> float:
        """ポジションを持つために必要な担保金「必要証拠金（円）」を計算する。

        計算式: 取引通貨数 × 価格 × 決済通貨の円換算レート ÷ レバレッジ倍率
        例: USDJPY=150円で 10,000通貨・レバレッジ25倍なら、10,000 × 150 × 1 ÷ 25 = 60,000円。
        """
        return units * mid * quote_to_jpy(self.s.pairs[pair].quote, rates) / self.s.leverage

    def unrealized_fx(self, pos: dict, rates: dict[str, float]) -> float:
        """保有中ポジション1件の「いま成行決済したらいくらになるか」の為替含み損益（円、スワップ除く）を計算する。"""
        mid = rates.get(pos["pair"])
        if mid is None:
            return 0.0
        px = self.exec_price(pos["pair"], pos["side"], mid, opening=False)
        return self.pl_jpy(pos, px, rates)

    def pl_jpy(self, pos: dict, exit_price: float, rates: dict[str, float]) -> float:
        """指定した決済価格 `exit_price` での為替売買損益（円）を計算する。

        買い(DIR=+1)なら (決済価格 − 約定価格)、売り(DIR=-1)なら (約定価格 − 決済価格) がプラスの利益になり、
        最後に `quote_to_jpy` を掛けて日本円に換算します。
        """
        q = self.s.pairs[pos["pair"]].quote
        return (exit_price - pos["entry_price"]) * pos["units"] * DIR[pos["side"]] * quote_to_jpy(q, rates)

    def account_summary(self, rates: dict[str, float]) -> dict:
        """口座全体の最新状況（残高・含み損益・有効証拠金・必要証拠金・証拠金維持率）をまとめて計算する。

        - 有効証拠金 (equity)     = 確定残高 + 含み損益（未実現スワップを含む）
        - 証拠金維持率 (margin_level) = 有効証拠金 ÷ 必要証拠金（建玉が無いときは None）
        """
        bal = self.balance()
        opens = self.open_positions()
        unreal = sum(self.unrealized_fx(p, rates) + p["swap_jpy"] for p in opens)
        margin = sum(p["margin_jpy"] for p in opens)
        equity = bal + unreal
        return {"balance": bal, "unrealized_jpy": unreal, "equity": equity, "margin_used": margin,
                "margin_level": (equity / margin) if margin > 0 else None,
                "open_positions": len(opens), "initial_balance": self.initial_balance()}

    # ------------------------------------------------------------ 新規発注・決済処理
    def open_position(self, pair: str, strategy: str, side: str, mid: float, atr_value: float,
                      sl: float, tp: float, ts: datetime, rates: dict[str, float],
                      score: float | None = None, units: int | None = None,
                      bar_ts: datetime | None = None) -> int | None:
        """新しいポジションを成行注文で建てる。証拠金が足りない場合は発注を拒否して `None` を返す。"""
        units = units or self.s.units
        price = self.exec_price(pair, side, mid, opening=True)
        margin = self.margin_required(pair, mid, units, rates)
        acct = self.account_summary(rates)
        # 余剰証拠金チェック: 新規注文後の必要証拠金合計が有効証拠金を超える場合は注文不可
        if acct["equity"] - (acct["margin_used"] + margin) < 0:
            log.warning("証拠金不足で発注拒否 %s %s (必要 %.0f円)", pair, side, margin)
            return None
        with self.db.transaction() as c:
            cur = c.execute(
                """INSERT INTO positions(pair, strategy, side, units, entry_price, entry_time, sl, tp,
                   initial_sl, atr_at_entry, best_price, margin_jpy, score, last_bar_ts)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (pair, strategy, side, units, price, to_iso(ts), sl, tp, sl, atr_value, price,
                 margin, score, to_iso(bar_ts or ts)))
            pid = cur.lastrowid
        log.info("新規 #%d %s %s %s %d @%.5f SL=%.5f TP=%.5f", pid, strategy, pair, side, units, price, sl, tp)
        return pid

    def close_position(self, pid: int, exit_price: float, ts: datetime, reason: str,
                       rates: dict[str, float]) -> float:
        """指定した決済価格 `exit_price` でポジションを閉じ、売買損益と累積スワップを口座残高へ確定反映する。"""
        with self.db.transaction() as c:
            pos = dict(c.execute("SELECT * FROM positions WHERE id=?", (pid,)).fetchone())
            # すでに決済済みなら二重決済しない
            if pos["status"] != "OPEN":
                return 0.0
            pl = self.pl_jpy(pos, exit_price, rates)
            pips = (exit_price - pos["entry_price"]) * DIR[pos["side"]] / self.s.pairs[pos["pair"]].pip_size
            c.execute("""UPDATE positions SET status='CLOSED', exit_price=?, exit_time=?, exit_reason=?,
                         pips=?, realized_pl_jpy=? WHERE id=?""",
                      (exit_price, to_iso(ts), reason, pips, pl, pid))
            # 決済した瞬間に「為替売買損益 + 保有中に貯まったスワップ損益」が確定残高に加算される
            c.execute("UPDATE account SET balance = balance + ?, updated_at=? WHERE id=1",
                      (pl + pos["swap_jpy"], to_iso(utcnow())))
        log.info("決済 #%d %s %s @%.5f %s 損益=%.0f円 swap=%.0f円", pid, pos["pair"], pos["side"],
                 exit_price, reason, pl, pos["swap_jpy"])
        return pl

    def close_market(self, pid: int, mid: float, ts: datetime, reason: str, rates: dict[str, float]) -> float:
        """現在の仲値 `mid` にスプレッドを加味した成行価格でポジションを即時決済する（時間切れ・ロスカット等）。"""
        pos = self.get_position(pid)
        return self.close_position(pid, self.exec_price(pos["pair"], pos["side"], mid, opening=False),
                                   ts, reason, rates)

    # ------------------------------------------------------------ ローソク足による SL / TP 約定判定
    def stop_reason(self, pos: dict) -> str:
        """ストップ（逆指値）にかかったときの決済理由ラベルを返す。

        `be_moved` の状態に応じて:
        - 0: 初期損切りのまま → "SL"（損切り）
        - 1: 建値へ移動済み   → "BE"（建値決済＝ほぼ±0）
        - 2: トレーリング中   → "TRAIL"（利益確保トレール決済）
        """
        return {0: "SL", 1: "BE", 2: "TRAIL"}.get(int(pos["be_moved"]), "SL")

    def check_exit(self, pos: dict, bar: Bar) -> tuple[float, str] | None:
        """1本の5分足（OHLC）の中で損切り（SL）または利確（TP）に到達したかを判定する。

        保守的な3つのルール:
        1. 買いポジションの決済は Bid（仲値 − スプレッド/2）、売りポジションの決済は Ask（仲値 + スプレッド/2）で判定する。
        2. 始値（open）の時点ですでに SL や TP を飛び越えていた場合（窓開け）は、指値ではなく「始値」で約定させる。
        3. 1本のバーの高値・安値が SL と TP の両方に触れていた場合は、検証が甘くならないよう必ず「SL（不利な方）」を優先する。
        """
        half = self.s.pairs[pos["pair"]].spread / 2
        sl, tp = pos["sl"], pos["tp"]
        if pos["side"] == "BUY":  # 買い建玉の決済は売値（Bid = 仲値 − half）で判定
            o, h, l = bar.open - half, bar.high - half, bar.low - half
            if o <= sl:
                return o, self.stop_reason(pos)
            if o >= tp:
                return o, "TP"
            if l <= sl:
                return sl, self.stop_reason(pos)
            if h >= tp:
                return tp, "TP"
        else:  # 売り建玉の決済は買値（Ask = 仲値 + half）で判定
            o, h, l = bar.open + half, bar.high + half, bar.low + half
            if o >= sl:
                return o, self.stop_reason(pos)
            if o <= tp:
                return o, "TP"
            if h >= sl:
                return sl, self.stop_reason(pos)
            if l <= tp:
                return tp, "TP"
        return None

    def update_position(self, pid: int, **fields) -> None:
        """指定ポジションの任意カラム（`sl`, `be_moved`, `best_price`, `last_bar_ts` など）を更新する。"""
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        self.db.execute(f"UPDATE positions SET {cols} WHERE id=?", (*fields.values(), pid))

    # ------------------------------------------------------------ 日次スワップポイント処理
    @staticmethod
    def swap_multiplier(d: date) -> int:
        """日本時間の日付 `d`（朝7時のロールオーバー時点）に何日分のスワップが付くかを返す。

        FXの受け渡し（2営業日後決済）の慣行により、水曜NYクローズ＝日本時間の木曜早朝に持ち越すと
        土日分の金利もまとめて「3日分（スワップ3倍デー）」が付与されます。日・月曜朝は付与がありません。
        """
        wd = d.weekday()  # 月=0, 火=1, 水=2, 木=3, 金=4, 土=5, 日=6
        if wd == 3:
            return 3
        if wd in (1, 2, 4, 5):
            return 1
        return 0

    def apply_daily_swap(self, now_utc: datetime) -> int:
        """毎朝7時（JST）を過ぎていてまだ付与していない日があれば、保有ポジションにスワップを加算する。

        特徴:
        - `state` テーブルの `last_swap_date` に最終処理日を記録するため、同じ日に何度呼ばれても二重付与されない（冪等）。
        - PCスリープやコンテナ停止で数日動いていなかった場合でも、最大10日分さかのぼって自動補填する。
        - その日の付与時刻（朝7時）より「後」に建てた新しいポジションには、その日のスワップを付けない。
        """
        jst_now = now_utc.astimezone(JST)
        today = jst_now.date()
        # まだ今日の付与時刻（朝7時）前なら、処理対象の上限日は「昨日」までとする
        if jst_now.hour < self.s.swap_hour_jst:
            today = today - timedelta(days=1)
        last = self.db.get_state("last_swap_date")
        start = (date.fromisoformat(last) + timedelta(days=1)) if last else today
        start = max(start, today - timedelta(days=10))
        applied = 0
        d = start
        while d <= today:
            grant = datetime(d.year, d.month, d.day, self.s.swap_hour_jst, tzinfo=JST).astimezone(timezone.utc)
            mult = self.swap_multiplier(d)
            with self.db.transaction() as c:
                if mult:
                    for pos in self.open_positions():
                        # 付与時刻以降に建てたポジションはその日のロールオーバー対象外
                        if from_iso(pos["entry_time"]) >= grant:
                            continue
                        spec = self.s.pairs[pos["pair"]]
                        per10k = spec.swap_long if pos["side"] == "BUY" else spec.swap_short
                        amt = per10k * pos["units"] / 10_000 * mult
                        c.execute("UPDATE positions SET swap_jpy = swap_jpy + ? WHERE id=?", (amt, pos["id"]))
                        applied += 1
                c.execute("INSERT OR REPLACE INTO state(key, value) VALUES ('last_swap_date', ?)", (d.isoformat(),))
            d += timedelta(days=1)
        if applied:
            log.info("スワップ付与 %d 件 (〜%s)", applied, today)
        return applied

    # ------------------------------------------------------------ 強制ロスカット判定
    def check_losscut(self, rates: dict[str, float], ts: datetime) -> int:
        """証拠金維持率がロスカット基準（デフォルト50%）を下回っていたら、全保有ポジションを強制成行決済する。"""
        acct = self.account_summary(rates)
        lvl = acct["margin_level"]
        if lvl is None or lvl >= self.s.losscut_level:
            return 0
        log.error("ロスカット発動: 証拠金維持率 %.1f%%", lvl * 100)
        n = 0
        for pos in self.open_positions():
            if pos["pair"] in rates:
                self.close_market(pos["id"], rates[pos["pair"]], ts, "LOSSCUT", rates)
                n += 1
        return n

    # ------------------------------------------------------------ 資産推移の記録
    def record_equity(self, rates: dict[str, float], ts: datetime) -> dict:
        """現在の口座指標を `equity_history` テーブルに1行記録し、グラフ描画やドローダウン集計に使えるようにする。"""
        a = self.account_summary(rates)
        self.db.execute("INSERT OR REPLACE INTO equity_history VALUES (?,?,?,?,?,?,?)",
                        (to_iso(ts), a["balance"], a["unrealized_jpy"], a["equity"], a["margin_used"],
                         a["margin_level"], a["open_positions"]))
        return a
