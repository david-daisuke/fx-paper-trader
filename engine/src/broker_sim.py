"""仮想口座エンジン (証拠金・疑似スプレッド・日次スワップ・約定判定・ロスカット)。"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from config import Settings, quote_to_jpy
from database import Database, from_iso, to_iso, utcnow

log = logging.getLogger(__name__)
JST = ZoneInfo("Asia/Tokyo")
DIR = {"BUY": 1, "SELL": -1}


@dataclass
class Bar:
    ts: datetime
    open: float
    high: float
    low: float
    close: float


class Broker:
    def __init__(self, db: Database, settings: Settings):
        self.db = db
        self.s = settings
        db.init_account(settings.initial_balance)

    # ------------------------------------------------------------ 価格
    def bid_ask(self, pair: str, mid: float) -> tuple[float, float]:
        half = self.s.pairs[pair].spread / 2
        return mid - half, mid + half

    def exec_price(self, pair: str, side: str, mid: float, opening: bool) -> float:
        bid, ask = self.bid_ask(pair, mid)
        buy_side = (side == "BUY") == opening  # BUY新規/SELL決済 は ask
        return ask if buy_side else bid

    # ------------------------------------------------------------ 照会
    def balance(self) -> float:
        return float(self.db.query("SELECT balance FROM account WHERE id=1")[0]["balance"])

    def initial_balance(self) -> float:
        return float(self.db.query("SELECT initial_balance FROM account WHERE id=1")[0]["initial_balance"])

    def open_positions(self, pair: str | None = None, strategy: str | None = None) -> list[dict]:
        sql, params = "SELECT * FROM positions WHERE status='OPEN'", []
        if pair:
            sql += " AND pair=?"
            params.append(pair)
        if strategy:
            sql += " AND strategy=?"
            params.append(strategy)
        return [dict(r) for r in self.db.query(sql + " ORDER BY id", params)]

    def get_position(self, pid: int) -> dict:
        return dict(self.db.query("SELECT * FROM positions WHERE id=?", (pid,))[0])

    def margin_required(self, pair: str, mid: float, units: int, rates: dict[str, float]) -> float:
        return units * mid * quote_to_jpy(self.s.pairs[pair].quote, rates) / self.s.leverage

    def unrealized_fx(self, pos: dict, rates: dict[str, float]) -> float:
        mid = rates.get(pos["pair"])
        if mid is None:
            return 0.0
        px = self.exec_price(pos["pair"], pos["side"], mid, opening=False)
        return self.pl_jpy(pos, px, rates)

    def pl_jpy(self, pos: dict, exit_price: float, rates: dict[str, float]) -> float:
        q = self.s.pairs[pos["pair"]].quote
        return (exit_price - pos["entry_price"]) * pos["units"] * DIR[pos["side"]] * quote_to_jpy(q, rates)

    def account_summary(self, rates: dict[str, float]) -> dict:
        bal = self.balance()
        opens = self.open_positions()
        unreal = sum(self.unrealized_fx(p, rates) + p["swap_jpy"] for p in opens)
        margin = sum(p["margin_jpy"] for p in opens)
        equity = bal + unreal
        return {"balance": bal, "unrealized_jpy": unreal, "equity": equity, "margin_used": margin,
                "margin_level": (equity / margin) if margin > 0 else None,
                "open_positions": len(opens), "initial_balance": self.initial_balance()}

    # ------------------------------------------------------------ 発注・決済
    def open_position(self, pair: str, strategy: str, side: str, mid: float, atr_value: float,
                      sl: float, tp: float, ts: datetime, rates: dict[str, float],
                      score: float | None = None, units: int | None = None,
                      bar_ts: datetime | None = None) -> int | None:
        units = units or self.s.units
        price = self.exec_price(pair, side, mid, opening=True)
        margin = self.margin_required(pair, mid, units, rates)
        acct = self.account_summary(rates)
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
        with self.db.transaction() as c:
            pos = dict(c.execute("SELECT * FROM positions WHERE id=?", (pid,)).fetchone())
            if pos["status"] != "OPEN":
                return 0.0
            pl = self.pl_jpy(pos, exit_price, rates)
            pips = (exit_price - pos["entry_price"]) * DIR[pos["side"]] / self.s.pairs[pos["pair"]].pip_size
            c.execute("""UPDATE positions SET status='CLOSED', exit_price=?, exit_time=?, exit_reason=?,
                         pips=?, realized_pl_jpy=? WHERE id=?""",
                      (exit_price, to_iso(ts), reason, pips, pl, pid))
            c.execute("UPDATE account SET balance = balance + ?, updated_at=? WHERE id=1",
                      (pl + pos["swap_jpy"], to_iso(utcnow())))
        log.info("決済 #%d %s %s @%.5f %s 損益=%.0f円 swap=%.0f円", pid, pos["pair"], pos["side"],
                 exit_price, reason, pl, pos["swap_jpy"])
        return pl

    def close_market(self, pid: int, mid: float, ts: datetime, reason: str, rates: dict[str, float]) -> float:
        pos = self.get_position(pid)
        return self.close_position(pid, self.exec_price(pos["pair"], pos["side"], mid, opening=False),
                                   ts, reason, rates)

    # ------------------------------------------------------------ 約定判定
    def stop_reason(self, pos: dict) -> str:
        return {0: "SL", 1: "BE", 2: "TRAIL"}.get(int(pos["be_moved"]), "SL")

    def check_exit(self, pos: dict, bar: Bar) -> tuple[float, str] | None:
        """1本のバーで SL/TP 約定を判定。同一バーで両方なら SL 優先。ギャップは始値約定。"""
        half = self.s.pairs[pos["pair"]].spread / 2
        sl, tp = pos["sl"], pos["tp"]
        if pos["side"] == "BUY":  # 決済は bid
            o, h, l = bar.open - half, bar.high - half, bar.low - half
            if o <= sl:
                return o, self.stop_reason(pos)
            if o >= tp:
                return o, "TP"
            if l <= sl:
                return sl, self.stop_reason(pos)
            if h >= tp:
                return tp, "TP"
        else:  # 決済は ask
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
        if not fields:
            return
        cols = ", ".join(f"{k}=?" for k in fields)
        self.db.execute(f"UPDATE positions SET {cols} WHERE id=?", (*fields.values(), pid))

    # ------------------------------------------------------------ スワップ
    @staticmethod
    def swap_multiplier(d: date) -> int:
        """JST 付与日の倍率: 火〜土=1、木=3、日月=0。"""
        wd = d.weekday()  # Mon=0
        if wd == 3:
            return 3
        if wd in (1, 2, 4, 5):
            return 1
        return 0

    def apply_daily_swap(self, now_utc: datetime) -> int:
        """未付与日の JST 付与時刻を過ぎていれば付与 (冪等・取りこぼし最大10日キャッチアップ)。"""
        jst_now = now_utc.astimezone(JST)
        today = jst_now.date()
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

    # ------------------------------------------------------------ ロスカット
    def check_losscut(self, rates: dict[str, float], ts: datetime) -> int:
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

    # ------------------------------------------------------------ 資産記録
    def record_equity(self, rates: dict[str, float], ts: datetime) -> dict:
        a = self.account_summary(rates)
        self.db.execute("INSERT OR REPLACE INTO equity_history VALUES (?,?,?,?,?,?,?)",
                        (to_iso(ts), a["balance"], a["unrealized_jpy"], a["equity"], a["margin_used"],
                         a["margin_level"], a["open_positions"]))
        return a
