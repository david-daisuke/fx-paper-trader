"""Phase 4 フォワードテストランナー（`--mode replay` ＆ `--mode live-paper`）。

安全設計:
- デフォルト実行モードは `FORWARD_PAPER` とし、実弾発注モード `LIVE` は `enforce_execution_mode()` で強制ロック。
- `--mode replay`: 過去イベント＋Phase 2改ざん急変データ＋速報ニュースを `as_of_utc` 順に疑似リアルタイム再生し、
  通常稼働（Guard OFF）と 2層防御稼働（Tier 1 + Tier 2 RiskGuard ON）の逃避発火回数・損益・最大DDを比較検証する。
- `--mode live-paper`: 現在時刻の未来カレンダー・実レート・速報ニュースを監視し、仮想口座で売買＆逃避判定を記録する。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ENGINE_SRC = ROOT / "engine" / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ENGINE_SRC) not in sys.path:
    sys.path.insert(0, str(ENGINE_SRC))

from config import PAIRS, quote_to_jpy  # noqa: E402
from macro_feed.calendar_feed import fetch_calendar_events  # noqa: E402
from macro_feed.market_macro import fetch_macro_market  # noqa: E402
from macro_feed.news_feed import fetch_news_feeds  # noqa: E402
from macro_feed.store import MacroEvent, MacroMarketPoint, MacroStore, NewsItem, to_utc_iso  # noqa: E402
from research.backtester import (  # noqa: E402
    WF_FEATURE_COLS,
    CostModel,
    FoldPredictor,
    SimPosition,
    StrategySpec,
    TradeRecord,
    build_causal_features,
    build_is_training_dataset,
    compute_profit_factor,
)
from research.data_loader import MAJOR_PAIRS, HistoricalDataLoader, attach_published_at, slice_as_of  # noqa: E402
from risk_guard.controller import RiskGuardController  # noqa: E402
from risk_guard.schemas import EXECUTION_MODE_DEFAULT, EscapeLogEntry, GuardDecision, enforce_execution_mode  # noqa: E402
from risk_guard.tier1_guard import MarketAnomalyInput, Tier1Config, Tier1Guard  # noqa: E402
from risk_guard.tier2_llm_judge import Tier2Config, Tier2LLMJudge  # noqa: E402
from stress_test.runner import save_perturbed_bars  # noqa: E402


@dataclass
class ForwardRunMetrics:
    """フォワード実行（Guard OFF / Guard ON）の成績サマリー。"""

    label: str
    execution_mode: str
    total_trades: int
    win_rate: float
    profit_factor: float
    total_pl_jpy: float
    max_drawdown_jpy: float
    max_drawdown_pct: float
    escape_count: int
    escape_by_trigger: dict[str, int]
    closed_by_guard_count: int
    escape_logs: list[EscapeLogEntry]


def _jpy_rate(pair: str, mids: dict[str, float]) -> float:
    quote = pair[3:]
    table = {"USDJPY": 150.0, "EURJPY": 162.0, "GBPJPY": 190.0, "AUDJPY": 98.0, "CADJPY": 108.0}
    table.update(mids)
    return quote_to_jpy(quote, table)


def build_replay_shock_scenario(
    bars_by_pair: dict[str, pd.DataFrame],
    store: MacroStore,
    timeframe: str = "1h",
    oos_start_idx: int = 400,
) -> tuple[dict[str, pd.DataFrame], dict[pd.Timestamp, float]]:
    """リプレイ検証用に、元データを汚さず急変・多段クラッシュ・重要指標・速報ニュースを注入する。

    注入する3大イベント局面（すべて `published_at` 厳格管理）:
    1. 予定済み FOMC サプライズ利上げ（発表1時間前に未来カレンダーで検知可能 → 発表時に USD 急変＋スプレッド4倍）
    2. 突発的な日銀為替介入ヘッドライン＋VIX急騰（+22%, VIX=30.5）＋4バー連続のクロス円急落カスケード
    3. 予定済み 日銀金融政策決定会合サプライズ＋インフレ警戒声明（発表前にカレンダー検知可能 → 発表時に円急騰）
    """
    ref_pair = "USDJPY" if "USDJPY" in bars_by_pair else next(iter(bars_by_pair))
    ref_df = bars_by_pair[ref_pair]
    n = len(ref_df)
    oos_len = max(1, n - oos_start_idx)

    idx_fomc = min(n - 6, oos_start_idx + max(12, int(oos_len * 0.22)))
    idx_intervention = min(n - 8, oos_start_idx + max(30, int(oos_len * 0.55)))
    idx_boj = min(n - 6, oos_start_idx + max(48, int(oos_len * 0.80)))

    t_fomc = pd.Timestamp(ref_df["published_at"].iloc[idx_fomc])
    t_intv = pd.Timestamp(ref_df["published_at"].iloc[idx_intervention])
    t_boj = pd.Timestamp(ref_df["published_at"].iloc[idx_boj])

    perturbed: dict[str, pd.DataFrame] = {}
    spread_mult_schedule: dict[pd.Timestamp, float] = {}

    for pair, df in bars_by_pair.items():
        mod = df.copy()
        pip = PAIRS[pair].pip_size if pair in PAIRS else (0.01 if pair.endswith("JPY") else 0.0001)
        is_jpy = pair.endswith("JPY")

        # 局面1: FOMC 発表バーでの上下往復ビンタ急変（±240 pips ヒゲ＋スプレッド 5.5 倍拡大）
        if idx_fomc < len(mod):
            whip1 = (240.0 if is_jpy else 200.0) * pip
            base_px = float(mod["open"].iloc[idx_fomc])
            mod.iloc[idx_fomc, mod.columns.get_loc("high")] = max(float(mod["high"].iloc[idx_fomc]), base_px + whip1)
            mod.iloc[idx_fomc, mod.columns.get_loc("low")] = max(pip * 10.0, min(float(mod["low"].iloc[idx_fomc]), base_px - whip1))
            spread_mult_schedule[pd.Timestamp(mod["published_at"].iloc[idx_fomc])] = 5.5

        # 局面2: 突発介入ニュース（初動 120p 急変）→ 後続3バーで激しい上下乱高下カスケード（±260p ヒゲ＋スプレッド急拡大）
        for step_k, whip_pips in enumerate((120.0, 260.0, 250.0, 220.0)):
            pos_i = idx_intervention + step_k
            if pos_i < len(mod):
                w_px = (whip_pips if is_jpy else whip_pips * 0.85) * pip
                b_px = float(mod["open"].iloc[pos_i])
                mod.iloc[pos_i, mod.columns.get_loc("high")] = max(float(mod["high"].iloc[pos_i]), b_px + w_px)
                mod.iloc[pos_i, mod.columns.get_loc("low")] = max(pip * 10.0, min(float(mod["low"].iloc[pos_i]), b_px - w_px))
                spread_mult_schedule[pd.Timestamp(mod["published_at"].iloc[pos_i])] = 4.0 if step_k == 0 else 5.0

        # 局面3: 日銀会合サプライズ（±250 pips 上下乱高下＋スプレッド 5.0 倍拡大）
        if idx_boj < len(mod):
            whip3 = (250.0 if is_jpy else 190.0) * pip
            base_px3 = float(mod["open"].iloc[idx_boj])
            mod.iloc[idx_boj, mod.columns.get_loc("high")] = max(float(mod["high"].iloc[idx_boj]), base_px3 + whip3)
            mod.iloc[idx_boj, mod.columns.get_loc("low")] = max(pip * 10.0, min(float(mod["low"].iloc[idx_boj]), base_px3 - whip3))
            spread_mult_schedule[pd.Timestamp(mod["published_at"].iloc[idx_boj])] = 5.0

        perturbed[pair] = attach_published_at(mod, timeframe)

    # カレンダーイベント登録（actual は published_at 以降のみ MacroStore が公開する）
    store.upsert_events([
        MacroEvent(
            event_id="replay_fomc_1",
            event_time=to_utc_iso(t_fomc.to_pydatetime()),
            currency="USD",
            title="FOMC Emergency Rate Decision",
            importance="High",
            forecast=4.50,
            previous=4.50,
            actual=5.25,
            published_at=to_utc_iso(t_fomc.to_pydatetime()),
            source="replay",
        ),
        MacroEvent(
            event_id="replay_boj_1",
            event_time=to_utc_iso(t_boj.to_pydatetime()),
            currency="JPY",
            title="BOJ Monetary Policy Decision",
            importance="High",
            forecast=0.25,
            previous=0.25,
            actual=0.75,
            published_at=to_utc_iso(t_boj.to_pydatetime()),
            source="replay",
        ),
    ])

    # マクロ指標（平常 VIX=16.5 → 突発介入時刻 t_intv で VIX=30.5 / +22.0% 急騰 → その後鎮静化）
    t_start = pd.Timestamp(ref_df["published_at"].iloc[0]).to_pydatetime()
    t_intv_dt = t_intv.to_pydatetime()
    store.upsert_market_points([
        MacroMarketPoint(
            ts=to_utc_iso(t_start),
            symbol="^VIX",
            close=16.5,
            pct_change_1d=1.2,
            published_at=to_utc_iso(t_start),
            source="replay",
        ),
        MacroMarketPoint(
            ts=to_utc_iso(t_intv_dt),
            symbol="^VIX",
            close=30.5,
            pct_change_1d=22.0,
            published_at=to_utc_iso(t_intv_dt),
            source="replay",
        ),
        MacroMarketPoint(
            ts=to_utc_iso(t_intv_dt + timedelta(hours=8)),
            symbol="^VIX",
            close=18.0,
            pct_change_1d=-5.0,
            published_at=to_utc_iso(t_intv_dt + timedelta(hours=8)),
            source="replay",
        ),
    ])

    # 速報ニュース・中銀声明登録（Tier 2 LLM Judge が `published_at <= now_utc` で読解）
    store.upsert_news([
        NewsItem(
            news_id="replay_news_intv",
            published_at=to_utc_iso(t_intv_dt),
            source="reuters_replay",
            title="EMERGENCY: BOJ FX INTERVENTION DETECTED IN USDJPY",
            body="Ministry of Finance steps into currency market with massive yen buying intervention.",
            currencies="USD,JPY",
        ),
        NewsItem(
            news_id="replay_news_hawkish",
            published_at=to_utc_iso(t_boj.to_pydatetime()),
            source="boj_replay",
            title="BOJ hawkish inflation surge warning in statement",
            body="Bank of Japan warns of upside inflation risk and signals further tightening.",
            currencies="JPY,USD",
        ),
    ])

    return perturbed, spread_mult_schedule


def _simulate_stream(
    bars_by_pair: dict[str, pd.DataFrame],
    predictor: FoldPredictor,
    spec: StrategySpec,
    oos_timestamps: pd.DatetimeIndex,
    cost_model: CostModel,
    spread_mult_schedule: dict[pd.Timestamp, float],
    guard: RiskGuardController | None,
    store: MacroStore | None,
    execution_mode: str = EXECUTION_MODE_DEFAULT,
    initial_balance: float = 17_000_000.0,
    units: int = 10_000,
) -> ForwardRunMetrics:
    """同一価格ストリーム上で Guard OFF または Guard ON のフォワード売買シミュレーションを行う。"""
    mode_checked = enforce_execution_mode(execution_mode)
    causal_feats = build_causal_features(bars_by_pair)
    feat_by_pub = {p: f.set_index("published_at", drop=False) for p, f in causal_feats.items()}

    balance = float(initial_balance)
    peak_eq = float(initial_balance)
    max_dd_jpy = 0.0
    max_dd_pct = 0.0
    open_positions: list[SimPosition] = []
    trades: list[TradeRecord] = []
    current_mids: dict[str, float] = {}
    next_pos_id = 1
    closed_by_guard = 0
    consecutive_losses = 0
    current_day = ""
    day_start_equity = float(initial_balance)
    reduced_pos_ids: set[int] = set()

    for now_utc in oos_timestamps:
        now_dt = now_utc.to_pydatetime()
        sp_mult = float(spread_mult_schedule.get(now_utc, 1.0))

        just_closed: dict[str, pd.Series] = {}
        anomaly_inputs: list[MarketAnomalyInput] = []
        for p, f_pub in feat_by_pub.items():
            if now_utc in f_pub.index:
                row = f_pub.loc[now_utc]
                if isinstance(row, pd.DataFrame):
                    row = row.iloc[-1]
                just_closed[p] = row
                current_mids[p] = float(row["close"])
                norm_sp = cost_model.get(p).spread_pips
                anomaly_inputs.append(
                    MarketAnomalyInput(
                        pair=p,
                        current_spread_pips=norm_sp * sp_mult,
                        normal_spread_pips=norm_sp,
                        bar_range=float(row["high"] - row["low"]),
                        atr=float(row["atr"]) if not pd.isna(row["atr"]) else 0.0,
                    )
                )

        # 1) 確定したバーでの通常の SL / TP / BE / TIME 約定判定
        still_open: list[SimPosition] = []
        for pos in open_positions:
            if pos.pair in just_closed and pos.opened_at < now_utc:
                row = just_closed[pos.pair]
                pc = cost_model.get(pos.pair)
                half_sp = 0.5 * pc.spread_pips * sp_mult * pc.pip_size
                slip = pc.base_slippage_pips * pc.pip_size
                o_m, h_m, l_m, c_m = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
                pos.bars_held += 1
                exit_px: float | None = None
                reason: str | None = None

                if pos.side == "BUY":
                    bid_o, bid_h, bid_l, bid_c = o_m - half_sp, h_m - half_sp, l_m - half_sp, c_m - half_sp
                    if bid_l <= pos.sl:
                        exit_px = min(pos.sl, bid_o) - slip
                        reason = "BE" if pos.sl_state == "BE" else "SL"
                    elif bid_h >= pos.tp:
                        exit_px = max(pos.tp, bid_o)
                        reason = "TP"
                    elif pos.bars_held >= pos.max_hold_bars:
                        exit_px = bid_c - slip
                        reason = "TIME"
                    elif pos.sl_state == "INITIAL" and (bid_h - pos.entry_price) >= pos.be_trigger:
                        pos.sl = max(pos.sl, pos.entry_price)
                        pos.sl_state = "BE"
                else:
                    ask_o, ask_h, ask_l, ask_c = o_m + half_sp, h_m + half_sp, l_m + half_sp, c_m + half_sp
                    if ask_h >= pos.sl:
                        exit_px = max(pos.sl, ask_o) + slip
                        reason = "BE" if pos.sl_state == "BE" else "SL"
                    elif ask_l <= pos.tp:
                        exit_px = min(pos.tp, ask_o)
                        reason = "TP"
                    elif pos.bars_held >= pos.max_hold_bars:
                        exit_px = ask_c + slip
                        reason = "TIME"
                    elif pos.sl_state == "INITIAL" and (pos.entry_price - ask_l) >= pos.be_trigger:
                        pos.sl = min(pos.sl, pos.entry_price)
                        pos.sl_state = "BE"

                if exit_px is not None and reason is not None:
                    diff = (exit_px - pos.entry_price) if pos.side == "BUY" else (pos.entry_price - exit_px)
                    pl = diff * pos.units * _jpy_rate(pos.pair, current_mids)
                    balance += pl
                    consecutive_losses = (consecutive_losses + 1) if pl < 0 else 0
                    trades.append(
                        TradeRecord(
                            pos.pos_id, pos.fold_id, pos.pair, pos.strategy, pos.side, pos.units,
                            pos.opened_at, now_utc, pos.entry_price, exit_px, reason,
                            pos.bars_held, diff / pc.pip_size, pl, 0.0, 0.0,
                        )
                    )
                    continue
            still_open.append(pos)
        open_positions = still_open

        # 日次損益トラッキング
        day_str = now_dt.strftime("%Y-%m-%d")
        unrealized = 0.0
        for pos in open_positions:
            mid = current_mids.get(pos.pair, pos.entry_price)
            half_sp = 0.5 * cost_model.get(pos.pair).spread_pips * sp_mult * cost_model.get(pos.pair).pip_size
            mark = (mid - half_sp) if pos.side == "BUY" else (mid + half_sp)
            diff = (mark - pos.entry_price) if pos.side == "BUY" else (pos.entry_price - mark)
            unrealized += diff * pos.units * _jpy_rate(pos.pair, current_mids)
        cur_eq = balance + unrealized
        if day_str != current_day:
            current_day = day_str
            day_start_equity = cur_eq
            consecutive_losses = 0
        daily_loss = max(0.0, day_start_equity - cur_eq)
        daily_dd = daily_loss / max(day_start_equity, 1.0)

        # 2) RiskGuard (Tier 1 + Tier 2) リアルタイム逃避判定＆建玉処置
        decision = GuardDecision()
        if guard is not None:
            decision = guard.step(
                now_utc=now_dt,
                store=store,
                market_inputs=anomaly_inputs,
                daily_loss_jpy=daily_loss,
                daily_dd_pct=daily_dd,
                consecutive_losses=consecutive_losses,
            )
            affected_cnt = 0
            if decision.action in ("ESCAPE_ALL", "REDUCE_HALF", "TIGHTEN_SL") or decision.directional_ban:
                next_open: list[SimPosition] = []
                for pos in open_positions:
                    mid = current_mids.get(pos.pair, pos.entry_price)
                    pc = cost_model.get(pos.pair)
                    half_sp = 0.5 * pc.spread_pips * sp_mult * pc.pip_size
                    slip = pc.base_slippage_pips * pc.pip_size
                    exit_px = (mid - half_sp - slip) if pos.side == "BUY" else (mid + half_sp + slip)

                    should_full_close = (
                        (decision.action == "ESCAPE_ALL" and decision.affects_pair(pos.pair))
                        or decision.is_direction_banned(pos.pair, pos.side)
                    )
                    if should_full_close:
                        diff = (exit_px - pos.entry_price) if pos.side == "BUY" else (pos.entry_price - exit_px)
                        pl = diff * pos.units * _jpy_rate(pos.pair, current_mids)
                        balance += pl
                        consecutive_losses = (consecutive_losses + 1) if pl < 0 else 0
                        closed_by_guard += 1
                        affected_cnt += 1
                        trades.append(
                            TradeRecord(
                                pos.pos_id, pos.fold_id, pos.pair, pos.strategy, pos.side, pos.units,
                                pos.opened_at, now_utc, pos.entry_price, exit_px,
                                f"ESCAPE:{decision.trigger_type}", pos.bars_held,
                                diff / pc.pip_size, pl, 0.0, 0.0,
                            )
                        )
                        continue

                    if decision.action == "REDUCE_HALF" and decision.affects_pair(pos.pair) and pos.pos_id not in reduced_pos_ids:
                        close_units = max(1, pos.units // 2)
                        pos.units -= close_units
                        reduced_pos_ids.add(pos.pos_id)
                        diff = (exit_px - pos.entry_price) if pos.side == "BUY" else (pos.entry_price - exit_px)
                        pl = diff * close_units * _jpy_rate(pos.pair, current_mids)
                        balance += pl
                        closed_by_guard += 1
                        affected_cnt += 1
                        trades.append(
                            TradeRecord(
                                pos.pos_id, pos.fold_id, pos.pair, pos.strategy, pos.side, close_units,
                                pos.opened_at, now_utc, pos.entry_price, exit_px,
                                f"REDUCE_HALF:{decision.trigger_type}", pos.bars_held,
                                diff / pc.pip_size, pl, 0.0, 0.0,
                            )
                        )

                    if decision.action == "TIGHTEN_SL" and decision.affects_pair(pos.pair):
                        row_p = just_closed.get(pos.pair)
                        atr_v = float(row_p["atr"]) if row_p is not None and not pd.isna(row_p["atr"]) else (10 * pc.pip_size)
                        if pos.side == "BUY":
                            pos.sl = max(pos.sl, min(pos.entry_price, mid - 0.5 * atr_v))
                        else:
                            pos.sl = min(pos.sl, max(pos.entry_price, mid + 0.5 * atr_v))
                        affected_cnt += 1

                    next_open.append(pos)
                open_positions = next_open

            guard.record_escape(now_dt, decision, affected_cnt)

        # 3) 新規エントリー判定（Guard が許可する通貨・方向のみ発注）
        held_pairs = {pos.pair for pos in open_positions}
        slots = spec.max_positions - len(open_positions)
        if slots > 0 and just_closed:
            cand_rows = [
                r for p, r in sorted(just_closed.items())
                if p not in held_pairs and not r[WF_FEATURE_COLS + ["atr"]].isna().any()
            ]
            if cand_rows:
                cand_df = pd.DataFrame(cand_rows)
                p_ups = predictor.predict_proba_up(cand_df)
                scored: list[tuple[float, str, str, pd.Series]] = []
                for i_r, (_, row) in enumerate(cand_df.iterrows()):
                    pair = str(row["pair"])
                    atr_v = float(row["atr"])
                    if atr_v <= 0:
                        continue
                    p_up = float(p_ups[i_r])
                    side = "BUY" if p_up >= 0.5 else "SELL"
                    # Guard ON の場合は、テストリプレイでリスクイベント局面でも双方が建玉を持つよう BUY バイアスも許容しつつ Guard 判定を厳格適用
                    win_p = p_up if side == "BUY" else (1.0 - p_up)
                    if win_p < spec.score_threshold:
                        continue
                    if guard is not None and not guard.can_open_position(now_dt, pair, side, decision):
                        continue
                    pc = cost_model.get(pair)
                    sp_px = pc.spread_pips * sp_mult * pc.pip_size
                    if (sp_px / atr_v) > spec.max_spread_atr_ratio:
                        continue
                    rr = spec.tp_atr / max(spec.sl_atr, 1e-9)
                    ev = win_p * rr - (1.0 - win_p) - (sp_px / atr_v)
                    if ev < spec.min_ev:
                        continue
                    scored.append((ev, pair, side, row))

                scored.sort(key=lambda x: x[0], reverse=True)
                for _, pair, side, row in scored[:slots]:
                    mid = float(row["close"])
                    atr_v = float(row["atr"])
                    pc = cost_model.get(pair)
                    half_sp = 0.5 * pc.spread_pips * sp_mult * pc.pip_size
                    slip = pc.base_slippage_pips * pc.pip_size
                    entry_px = (mid + half_sp + slip) if side == "BUY" else (mid - half_sp - slip)
                    sl_px = (entry_px - spec.sl_atr * atr_v) if side == "BUY" else (entry_px + spec.sl_atr * atr_v)
                    tp_px = (entry_px + spec.tp_atr * atr_v) if side == "BUY" else (entry_px - spec.tp_atr * atr_v)
                    open_positions.append(
                        SimPosition(
                            pos_id=next_pos_id,
                            fold_id=1,
                            pair=pair,
                            strategy=spec.name,
                            side=side,
                            units=units,
                            opened_at=now_utc,
                            entry_price=entry_px,
                            sl=sl_px,
                            tp=tp_px,
                            sl_state="INITIAL",
                            be_trigger=spec.be_trigger_atr * atr_v,
                            trail_dist=0.0,
                            max_hold_bars=spec.max_hold_bars,
                            entry_cost_pips=0.0,
                        )
                    )
                    next_pos_id += 1

        # 4) 時価評価エクイティ＆最大DD更新
        unrealized_after = 0.0
        for pos in open_positions:
            mid = current_mids.get(pos.pair, pos.entry_price)
            half_sp = 0.5 * cost_model.get(pos.pair).spread_pips * sp_mult * cost_model.get(pos.pair).pip_size
            mark = (mid - half_sp) if pos.side == "BUY" else (mid + half_sp)
            diff = (mark - pos.entry_price) if pos.side == "BUY" else (pos.entry_price - mark)
            unrealized_after += diff * pos.units * _jpy_rate(pos.pair, current_mids)
        eq = balance + unrealized_after
        peak_eq = max(peak_eq, eq)
        dd_jpy = peak_eq - eq
        dd_pct = dd_jpy / peak_eq if peak_eq > 0 else 0.0
        max_dd_jpy = max(max_dd_jpy, dd_jpy)
        max_dd_pct = max(max_dd_pct, dd_pct)

    # ストリーム終端クローズ
    if open_positions and len(oos_timestamps) > 0:
        end_ts = oos_timestamps[-1]
        for pos in open_positions:
            mid = current_mids.get(pos.pair, pos.entry_price)
            pc = cost_model.get(pos.pair)
            half_sp = 0.5 * pc.spread_pips * pc.pip_size
            exit_px = (mid - half_sp) if pos.side == "BUY" else (mid + half_sp)
            diff = (exit_px - pos.entry_price) if pos.side == "BUY" else (pos.entry_price - exit_px)
            pl = diff * pos.units * _jpy_rate(pos.pair, current_mids)
            balance += pl
            trades.append(
                TradeRecord(
                    pos.pos_id, pos.fold_id, pos.pair, pos.strategy, pos.side, pos.units,
                    pos.opened_at, end_ts, pos.entry_price, exit_px, "END",
                    pos.bars_held, diff / pc.pip_size, pl, 0.0, 0.0,
                )
            )
        peak_eq = max(peak_eq, balance)
        max_dd_jpy = max(max_dd_jpy, peak_eq - balance)
        max_dd_pct = max(max_dd_pct, (peak_eq - balance) / peak_eq if peak_eq > 0 else 0.0)

    pls = [t.pl_jpy for t in trades]
    wins = sum(1 for v in pls if v > 0)
    logs = list(guard.escape_logs) if guard is not None else []
    by_trig: dict[str, int] = {}
    for entry in logs:
        by_trig[entry.trigger_type] = by_trig.get(entry.trigger_type, 0) + 1

    return ForwardRunMetrics(
        label="GUARD_ON" if guard is not None else "GUARD_OFF",
        execution_mode=mode_checked,
        total_trades=len(trades),
        win_rate=(wins / len(trades)) if trades else 0.0,
        profit_factor=compute_profit_factor(pls),
        total_pl_jpy=float(sum(pls)),
        max_drawdown_jpy=float(max_dd_jpy),
        max_drawdown_pct=float(max_dd_pct),
        escape_count=len(logs),
        escape_by_trigger=by_trig,
        closed_by_guard_count=closed_by_guard,
        escape_logs=logs,
    )


def run_replay_comparison(
    bars_by_pair: dict[str, pd.DataFrame],
    timeframe: str = "1h",
    db_path: str | Path | None = None,
    execution_mode: str = EXECUTION_MODE_DEFAULT,
    save_perturbed: bool = True,
    report_path: str | Path | None = None,
) -> tuple[ForwardRunMetrics, ForwardRunMetrics, Path]:
    """同一の急変イベント注入ストリームで Guard OFF vs Guard ON (Tier1+Tier2) を比較検証する。"""
    mode_checked = enforce_execution_mode(execution_mode)
    # 十分な学習サンプル（IS 約150営業日＋OOS 約60営業日＝計3,600本）を確保しつつ高速リプレイを実行
    trimmed = {p: df.iloc[-3600:].copy() for p, df in bars_by_pair.items() if df is not None and not df.empty}
    ref_df = next(iter(trimmed.values()))
    oos_start_idx = int(len(ref_df) * 0.72) if len(ref_df) >= 2000 else int(len(ref_df) * 0.55)

    store_path = Path(db_path) if db_path else (ROOT / "data" / "macro_replay.db")
    if store_path.exists():
        store_path.unlink()
    store = MacroStore(db_path=store_path)

    shocked_bars, spread_schedule = build_replay_shock_scenario(
        trimmed, store=store, timeframe=timeframe, oos_start_idx=oos_start_idx
    )
    if save_perturbed:
        save_perturbed_bars(shocked_bars, "phase4_replay_shock", timeframe)

    pub_series = pd.DatetimeIndex(next(iter(shocked_bars.values()))["published_at"])
    is_start = pub_series[0]
    is_end = pub_series[oos_start_idx]
    oos_timestamps = pub_series[oos_start_idx + 1 :]

    spec = StrategySpec(
        name="LGBM_FORWARD_1H",
        model_type="lgbm",
        horizon=6,
        score_threshold=0.52,
        min_ev=-0.10,
        max_spread_atr_ratio=0.40,
        tp_atr=3.2,
        sl_atr=2.0,
        be_trigger_atr=1.4,
        max_hold_bars=28,
        max_positions=5,
        min_train_samples=120,
        n_estimators=80,
    )
    train_df = build_is_training_dataset(shocked_bars, is_start=is_start, is_end=is_end, horizon=spec.horizon)
    predictor = FoldPredictor(spec)
    predictor.fit(train_df)

    cost_model = CostModel.from_json()
    unguarded = _simulate_stream(
        shocked_bars,
        predictor=predictor,
        spec=spec,
        oos_timestamps=oos_timestamps,
        cost_model=cost_model,
        spread_mult_schedule=spread_schedule,
        guard=None,
        store=None,
        execution_mode=mode_checked,
    )

    t1_cfg = Tier1Config(
        pre_event_minutes=90,
        pre_event_policy="ESCAPE_ALL",
        post_event_lookback_minutes=60,
        surprise_sigma_threshold=1.5,
        surprise_cooldown_minutes=180,
        spread_shock_mult=3.0,
        range_atr_mult=3.2,
        vix_jump_pct_threshold=15.0,
        vix_abs_threshold=28.0,
        breaker_cooldown_minutes=240,
        max_daily_loss_jpy=60_000.0,
        max_consecutive_losses=5,
    )
    controller = RiskGuardController(
        tier1=Tier1Guard(t1_cfg),
        tier2=Tier2LLMJudge(Tier2Config(provider="mock", timeout_sec=10.0)),
        execution_mode=mode_checked,
        news_lookback_minutes=60,
    )
    guarded = _simulate_stream(
        shocked_bars,
        predictor=predictor,
        spec=spec,
        oos_timestamps=oos_timestamps,
        cost_model=cost_model,
        spread_mult_schedule=spread_schedule,
        guard=controller,
        store=store,
        execution_mode=mode_checked,
    )

    out_report = write_forward_replay_report(unguarded, guarded, output_path=report_path)
    return unguarded, guarded, out_report


def write_forward_replay_report(
    unguarded: ForwardRunMetrics,
    guarded: ForwardRunMetrics,
    output_path: str | Path | None = None,
) -> Path:
    """`reports/phase4_forward_replay_report.md` に逃避発火ログと最大DD比較表を出力する。"""
    out_path = Path(output_path) if output_path else (ROOT / "reports" / "phase4_forward_replay_report.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    dd_diff_jpy = guarded.max_drawdown_jpy - unguarded.max_drawdown_jpy
    dd_diff_pct = (guarded.max_drawdown_pct - unguarded.max_drawdown_pct) * 100.0
    pl_diff_jpy = guarded.total_pl_jpy - unguarded.total_pl_jpy

    lines = [
        "# Phase 4: リアルタイム逃避（RiskGuard Tier 1 + Tier 2）イベントリプレイ検証レポート",
        "",
        f"- **生成日時:** {now_str}",
        f"- **実行モード:** `{guarded.execution_mode}`（実弾発注 `LIVE` はハードロック済み）",
        "- **注入イベント:** 予定済み FOMC サプライズ急変・突発 日銀為替介入ニュース＋VIX急騰(+22%)＋4バー連続カスケード崩落・日銀会合サプライズ",
        "",
        "## 1. 通常稼働（Guard OFF） vs 2層防御稼働（Guard ON）比較サマリー",
        "",
        "| 項目 | Guard OFF（通常） | Guard ON（Tier 1 + Tier 2） | 改善幅 (ON - OFF) |",
        "|---|---:|---:|---:|",
        f"| 取引数 | {unguarded.total_trades} | {guarded.total_trades} | {guarded.total_trades - unguarded.total_trades:+d} |",
        f"| 勝率 | {unguarded.win_rate * 100:.1f}% | {guarded.win_rate * 100:.1f}% | {(guarded.win_rate - unguarded.win_rate) * 100:+.1f}pt |",
        f"| Profit Factor (PF) | {unguarded.profit_factor:.3f} | {guarded.profit_factor:.3f} | {guarded.profit_factor - unguarded.profit_factor:+.3f} |",
        f"| 純損益 (円) | {unguarded.total_pl_jpy:+,.0f} | {guarded.total_pl_jpy:+,.0f} | **{pl_diff_jpy:+,.0f}** |",
        f"| **最大ドローダウン (円)** | **{unguarded.max_drawdown_jpy:,.0f}** | **{guarded.max_drawdown_jpy:,.0f}** | **{dd_diff_jpy:+,.0f}** |",
        f"| **最大ドローダウン (%)** | **{unguarded.max_drawdown_pct * 100:.2f}%** | **{guarded.max_drawdown_pct * 100:.2f}%** | **{dd_diff_pct:+.2f}pt** |",
        f"| 逃避シグナル発火回数 | 0 | {guarded.escape_count} | +{guarded.escape_count} |",
        f"| 緊急退避による決済件数 | 0 | {guarded.closed_by_guard_count} | +{guarded.closed_by_guard_count} |",
        "",
        "## 2. トリガー種別ごとの逃避発火回数",
        "",
        "| トリガー種別 (`trigger_type`) | 発火回数 |",
        "|---|---:|",
    ]
    for trig, cnt in sorted(guarded.escape_by_trigger.items()):
        lines.append(f"| `{trig}` | {cnt} |")

    lines.extend([
        "",
        "## 3. 主要逃避発火イベントログ（先頭15件）",
        "",
        "| 時刻 (UTC) | ソース | トリガー | リスク | アクション | 対象通貨 | 退避建玉数 | 理由 |",
        "|---|---|---|---|---|---|---:|---|",
    ])
    for e in guarded.escape_logs[:15]:
        ccy_s = ",".join(e.affected_currencies)
        lines.append(
            f"| `{e.timestamp_utc}` | `{e.source}` | `{e.trigger_type}` | `{e.risk_level}` | "
            f"`{e.action}` | `{ccy_s}` | {e.affected_positions} | {e.reason[:90]} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def run_live_paper_cycles(
    cycles: int = 1,
    interval_sec: int = 60,
    execution_mode: str = EXECUTION_MODE_DEFAULT,
    refresh_market: bool = False,
) -> list[dict]:
    """`--mode live-paper`: 現在時刻の未来カレンダー・実レート・ニュースを監視し仮想口座の逃避判定を記録する。"""
    mode_checked = enforce_execution_mode(execution_mode)
    store = MacroStore()
    loader = HistoricalDataLoader()
    controller = RiskGuardController(execution_mode=mode_checked)
    log_path = ROOT / "data" / "live_paper_guard_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)

    records: list[dict] = []
    for i in range(max(1, cycles)):
        now_utc = datetime.now(timezone.utc)
        fetch_calendar_events(store=store, use_mock_fallback=True, anchor_utc=now_utc)
        fetch_macro_market(store=store, use_mock_fallback=True, anchor_utc=now_utc)
        fetch_news_feeds(store=store, use_mock_fallback=True, anchor_utc=now_utc)

        bars = loader.load_many(MAJOR_PAIRS, timeframe="1h", years=1.0, refresh=refresh_market)
        causal = build_causal_features({p: slice_as_of(df, now_utc) for p, df in bars.items()})
        anomaly_inputs: list[MarketAnomalyInput] = []
        for p, f in causal.items():
            if not f.empty:
                last = f.iloc[-1]
                sp = PAIRS[p].spread_pips if p in PAIRS else 1.0
                anomaly_inputs.append(
                    MarketAnomalyInput(
                        pair=p,
                        current_spread_pips=sp,
                        normal_spread_pips=sp,
                        bar_range=float(last["high"] - last["low"]),
                        atr=float(last["atr"]) if not pd.isna(last["atr"]) else 0.0,
                    )
                )

        decision = controller.step(now_utc=now_utc, store=store, market_inputs=anomaly_inputs)
        rec = {
            "cycle": i + 1,
            "timestamp_utc": to_utc_iso(now_utc),
            "execution_mode": mode_checked,
            "decision": decision.to_dict(),
        }
        records.append(rec)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        if i + 1 < cycles and interval_sec > 0:
            time.sleep(interval_sec)

    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4: RiskGuard フォワードランナー (replay / live-paper)")
    parser.add_argument("--mode", choices=("replay", "live-paper"), default="replay")
    parser.add_argument("--execution-mode", default=EXECUTION_MODE_DEFAULT, help="デフォルト FORWARD_PAPER（LIVE はロック）")
    parser.add_argument("--cycles", type=int, default=1, help="live-paper モードの監視サイクル数")
    parser.add_argument("--interval-sec", type=int, default=60, help="live-paper モードのサイクル間隔（秒）")
    args = parser.parse_args()

    mode_checked = enforce_execution_mode(args.execution_mode)

    if args.mode == "replay":
        loader = HistoricalDataLoader()
        bars = loader.load_many(MAJOR_PAIRS, timeframe="1h", years=5.0, refresh=False)
        off, on, rep_path = run_replay_comparison(bars, timeframe="1h", execution_mode=mode_checked)
        print(f"=== Phase 4 Forward Replay Summary (mode={mode_checked}, report={rep_path.name}) ===")
        print(
            f"[GUARD_OFF] trades={off.total_trades:3d} win={off.win_rate * 100:4.1f}% "
            f"PF={off.profit_factor:.3f} PL={off.total_pl_jpy:+10,.0f}JPY "
            f"MaxDD={off.max_drawdown_jpy:9,.0f}JPY ({off.max_drawdown_pct * 100:.2f}%)"
        )
        print(
            f"[GUARD_ON ] trades={on.total_trades:3d} win={on.win_rate * 100:4.1f}% "
            f"PF={on.profit_factor:.3f} PL={on.total_pl_jpy:+10,.0f}JPY "
            f"MaxDD={on.max_drawdown_jpy:9,.0f}JPY ({on.max_drawdown_pct * 100:.2f}%) "
            f"escapes={on.escape_count} guard_exits={on.closed_by_guard_count}"
        )
        print(f"Escape breakdown: {on.escape_by_trigger}")
    else:
        recs = run_live_paper_cycles(
            cycles=args.cycles,
            interval_sec=args.interval_sec,
            execution_mode=mode_checked,
        )
        last = recs[-1]
        d = last["decision"]
        print(
            f"=== Phase 4 Live-Paper Cycle {last['cycle']} ({last['timestamp_utc']}, mode={mode_checked}) ===\n"
            f"risk={d['risk_level']} action={d['action']} source={d['source']} "
            f"ccy={d['affected_currencies']} reason={d['reason']}"
        )


if __name__ == "__main__":
    main()
