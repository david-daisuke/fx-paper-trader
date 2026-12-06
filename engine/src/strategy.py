"""2戦略 (SCALP: 短期ブレイクイーブン型 / SWING: ワイドS/Lスイング型) 執行＆建値移動。"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from broker_sim import DIR, Bar, Broker
from config import STRATEGIES, Settings
from database import from_iso, to_iso

log = logging.getLogger(__name__)


class StrategyEngine:
    def __init__(self, broker: Broker, settings: Settings):
        self.b = broker
        self.s = settings

    # ------------------------------------------------------------ パラメータ
    def params(self, strategy: str) -> dict:
        s = self.s
        if strategy == "SCALP":
            return dict(tp=s.scalp_tp_atr, sl=s.scalp_sl_atr, be=s.scalp_be_trigger_atr, trail=None,
                        max_hold=timedelta(minutes=5 * s.scalp_max_hold_bars), thr=s.score_threshold)
        return dict(tp=s.swing_tp_atr, sl=s.swing_sl_atr, be=s.swing_be_trigger_atr, trail=s.swing_trail_atr,
                    max_hold=timedelta(days=s.swing_max_hold_days), thr=s.score_threshold + 0.05)

    # ------------------------------------------------------------ 建玉管理
    def update_stops(self, pos: dict, bar: Bar) -> dict:
        """バー確定後に最良価格を更新し、建値移動・トレーリングを適用 (次バーから有効)。"""
        p = self.params(pos["strategy"])
        d = DIR[pos["side"]]
        half = self.s.pairs[pos["pair"]].spread / 2
        A = pos["atr_at_entry"]
        fav = (bar.high - half) if d == 1 else (bar.low + half)  # 決済側価格の最良値
        best = pos["best_price"] if pos["best_price"] is not None else pos["entry_price"]
        best = max(best, fav) if d == 1 else min(best, fav)
        changes = {"best_price": best}
        sl, be_moved = pos["sl"], int(pos["be_moved"])
        profit = (best - pos["entry_price"]) * d
        if be_moved == 0 and profit >= p["be"] * A:
            be_sl = pos["entry_price"]  # 約定価格(スプレッド込み)=実質建値
            if (be_sl - sl) * d > 0:
                sl, be_moved = be_sl, 1
        if be_moved >= 1 and p["trail"]:
            cand = best - d * p["trail"] * A
            if (cand - sl) * d > 0 and (cand - pos["entry_price"]) * d > 0:
                sl, be_moved = cand, 2
        if sl != pos["sl"]:
            changes.update(sl=sl, be_moved=be_moved)
            log.info("SL移動 #%d %s %s → %.5f (%s)", pos["id"], pos["strategy"], pos["pair"], sl,
                     "建値" if be_moved == 1 else "トレール")
        return changes

    def manage_positions(self, bars: dict[str, pd.DataFrame], rates: dict[str, float]) -> list[int]:
        """未判定バーを古い順に処理: 約定判定 → 時間切れ → SL更新。"""
        closed = []
        for pos in self.b.open_positions():
            df = bars.get(pos["pair"])
            if df is None or df.empty:
                continue
            last = pd.Timestamp(from_iso(pos["last_bar_ts"]))
            new = df[df.index > last]
            p = self.params(pos["strategy"])
            entry_t = from_iso(pos["entry_time"])
            for ts, r in new.iterrows():
                bar = Bar(ts.to_pydatetime(), r.open, r.high, r.low, r.close)
                hit = self.b.check_exit(pos, bar)
                if hit:
                    self.b.close_position(pos["id"], hit[0], bar.ts, hit[1], rates)
                    closed.append(pos["id"])
                    break
                bar_close_t = bar.ts + timedelta(minutes=5)
                if bar_close_t - entry_t >= p["max_hold"]:
                    self.b.close_market(pos["id"], bar.close, bar_close_t, "TIME", rates)
                    closed.append(pos["id"])
                    break
                changes = self.update_stops(pos, bar)
                changes["last_bar_ts"] = to_iso(bar.ts)
                pos.update(changes)
                self.b.update_position(pos["id"], **changes)
        return closed

    # ------------------------------------------------------------ エントリー
    def decide_side(self, strategy: str, row) -> str | None:
        thr = self.params(strategy)["thr"]
        p = float(row["prob_up"])
        side = "BUY" if p >= thr else "SELL" if p <= 1 - thr else None
        if side and strategy == "SWING":
            if np.sign(row["str_diff_48"]) != DIR[side]:
                return None
        return side

    def generate_entries(self, scored: pd.DataFrame, rates: dict[str, float], now: datetime,
                         market_open: bool = True) -> list[int]:
        if not market_open or scored.empty:
            return []
        opened = []
        ranked = scored.assign(_abs_ev=scored["expected_value"].abs()).sort_values("_abs_ev", ascending=False)
        for strategy in STRATEGIES:
            p = self.params(strategy)
            held = {x["pair"] for x in self.b.open_positions(strategy=strategy)}
            for _, row in ranked.iterrows():
                if len(held) >= self.s.max_positions_per_strategy:
                    break
                pair = row["pair"]
                if pair in held or pair not in rates:
                    continue
                A = float(row["atr"])
                if not np.isfinite(A) or A <= 0:
                    continue
                if self.s.pairs[pair].spread > self.s.max_spread_atr_ratio * A:
                    continue
                side = self.decide_side(strategy, row)
                if side is None:
                    continue
                d = DIR[side]
                mid = rates[pair]
                entry = self.b.exec_price(pair, side, mid, opening=True)
                sl, tp = entry - d * p["sl"] * A, entry + d * p["tp"] * A
                bar_ts = row.name.to_pydatetime() if isinstance(row.name, pd.Timestamp) else now
                pid = self.b.open_position(pair, strategy, side, mid, A, sl, tp, now, rates,
                                           score=float(row["expected_value"]), bar_ts=bar_ts)
                if pid:
                    opened.append(pid)
                    held.add(pair)
        return opened
