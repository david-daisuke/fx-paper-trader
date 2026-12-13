"""Phase 5: `Tier 1 RiskGuard (SMART_ESCAPE)` 統合 ＆ ヒゲ耐性強化ウォークフォワード検証エンジン。

設計原則:
1. 既存の `research/backtester.py` および `engine/src/` を一切破壊せず、`V0_baseline`（防御なし・現行SL/BE）では
   Phase 1 / Phase 2 の `LGBM_SWING_1H` 結果と完全一致する互換性を維持する。
2. `published_at <= t` と In-Sample Horizon Purge (`target_published_at <= is_end`) を厳守し、
   `RiskGuard` 統合後も未来参照（Look-ahead bias）がビット単位でゼロであることを保証する。
3. デフォルト実行モードは `FORWARD_PAPER` とし、`LIVE` は `enforce_execution_mode()` で強制ロックする。
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ENGINE_SRC = ROOT / "engine" / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ENGINE_SRC) not in sys.path:
    sys.path.insert(0, str(ENGINE_SRC))

from config import PAIRS, quote_to_jpy  # noqa: E402
from macro_feed.store import MacroStore  # noqa: E402
from research.backtester import (  # noqa: E402
    WF_FEATURE_COLS,
    AcceptanceCriteria,
    AcceptanceJudgment,
    CostModel,
    FoldPredictor,
    StrategySpec,
    TradeRecord,
    WFFoldSummary,
    build_causal_features,
    build_is_training_dataset,
    compute_profit_factor,
    evaluate_acceptance,
    generate_walk_forward_folds,
)
from research.data_loader import TIMEFRAME_DELTA, attach_published_at, slice_as_of  # noqa: E402
from research.is_pair_selector import (  # noqa: E402
    ISPairSelectionResult,
    ISPairSelectorConfig,
    select_active_pairs_for_fold,
)
from research.macro_regime_filter import MacroRegimeFilter  # noqa: E402
from risk_guard.controller import RiskGuardController  # noqa: E402
from risk_guard.schemas import (  # noqa: E402
    EXECUTION_MODE_DEFAULT,
    EscapeLogEntry,
    GuardDecision,
    enforce_execution_mode,
    evaluate_smart_escape_position,
)
from risk_guard.tier1_guard import (  # noqa: E402
    MarketAnomalyInput,
    Tier1Config,
    Tier1Guard,
    evaluate_adverse_cb_position,
)
from risk_guard.tier2_llm_judge import Tier2Config, Tier2LLMJudge  # noqa: E402


@dataclass(frozen=True)
class WickProtectionConfig:
    """ストップ狩り（ヒゲノイズ）耐性とトレンド利益伸長を制御する構造オプション。"""

    sl_buffer_mult: float = 1.0               # 初期SL幅の拡張倍率（例: 1.25 → 2.0 ATR を 2.5 ATR へ拡張）
    min_sl_atr: float = 0.0                   # 最小保証SL幅（ATR倍率）
    disable_early_be: bool = False            # True の場合、ヒゲで刈られやすい早期0バッファ建値移動を無効化
    be_trigger_atr_override: float | None = None
    be_lock_offset_atr: float = 0.0           # BE移動時に建値より少し有利側（+offset*ATR）を確保
    trail_atr_override: float | None = None   # None は spec.trail_atr を使用、0.0 は通常トレール無効
    close_confirmed_trail: bool = False       # True の場合、ヒゲではなく確定終値ベースでトレール起動・追従
    trail_activation_atr: float = 1.5         # トレール起動に必要な含み益（ATR倍率）
    tp_atr_override: float | None = None      # トレンド伸長時のTP上限オーバーライド

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class _OOSBarSnap:
    """高速かつ因果的な1バー確定スナップショット。"""

    pair: str
    open: float
    high: float
    low: float
    close: float
    atr: float
    has_valid_features: bool
    p_up: float


def _build_is_dataset_from_causal_feats(
    all_causal_feats: dict[str, pd.DataFrame],
    is_start: pd.Timestamp,
    is_end: pd.Timestamp,
    horizon: int,
) -> pd.DataFrame:
    """事前計算済みの純後方特徴量を `published_at <= is_end` で切断してから教師ラベルを構築する（Horizon Purge）。"""
    frames: list[pd.DataFrame] = []
    for _, f_all in all_causal_feats.items():
        sub = f_all[f_all["published_at"] <= is_end].copy()
        if len(sub) <= horizon:
            continue
        import numpy as np

        lc_arr = np.log(sub["close"].to_numpy(dtype=float))
        sub["fwd_ret"] = pd.Series(lc_arr, index=sub.index).shift(-horizon) - lc_arr
        sub["target_published_at"] = sub["published_at"].shift(-horizon)
        sub = sub[
            (sub["published_at"] >= is_start)
            & (sub["published_at"] <= is_end)
            & (sub["target_published_at"].notna())
            & (sub["target_published_at"] <= is_end)
        ]
        sub = sub.dropna(subset=WF_FEATURE_COLS + ["fwd_ret"])
        sub = sub[sub["fwd_ret"] != 0.0]
        if not sub.empty:
            frames.append(sub)

    if not frames:
        cols = WF_FEATURE_COLS + ["fwd_ret", "published_at", "target_published_at", "pair"]
        return pd.DataFrame(columns=cols)
    dataset = pd.concat(frames).sort_values("published_at")
    assert (dataset["published_at"] <= is_end).all()
    assert (dataset["target_published_at"] <= is_end).all()
    return dataset


@dataclass
class GuardedPosition:
    """`SMART_ESCAPE` とヒゲ耐性パラメータを保持するシミュレーション建玉。"""

    pos_id: int
    fold_id: int
    pair: str
    strategy: str
    side: str
    units: int
    opened_at: pd.Timestamp
    entry_price: float
    sl: float
    tp: float
    sl_state: str
    initial_atr: float
    be_trigger: float
    be_lock_offset: float
    trail_dist: float
    trail_activation: float
    close_confirmed_trail: bool
    disable_early_be: bool
    max_hold_bars: int
    entry_cost_pips: float
    bars_held: int = 0


@dataclass
class GuardedWFResult:
    """防御統合ウォークフォワード検証結果。"""

    variant_name: str
    execution_mode: str
    strategy_name: str
    timeframe: str
    pairs: list[str]
    initial_balance: float
    final_balance: float
    total_trades: int
    win_rate: float
    profit_factor: float
    total_pl_jpy: float
    total_pips: float
    max_drawdown_jpy: float
    max_drawdown_pct: float
    total_cost_pips: float
    be_exit_count: int
    be_neg_slip_count: int
    escape_signal_count: int
    smart_closed_count: int
    smart_tightened_count: int
    escape_by_trigger: dict[str, int]
    escape_logs: list[EscapeLogEntry]
    folds: list[WFFoldSummary]
    trades: list[TradeRecord]
    equity_curve: pd.DataFrame
    judgment: AcceptanceJudgment
    by_pair: dict[str, dict]
    favorable_breakout_held_count: int = 0
    macro_blocked_entries: int = 0
    fold_pair_selections: list[ISPairSelectionResult] = field(default_factory=list)


class GuardedWalkForwardBacktester:
    """`Tier 1 RiskGuard (SMART_ESCAPE)` ＆ ヒゲ耐性オプション統合ウォークフォワードエンジン。"""

    def __init__(
        self,
        cost_model: CostModel | None = None,
        initial_balance: float = 17_000_000.0,
        units: int = 10_000,
        criteria: AcceptanceCriteria = AcceptanceCriteria(),
        execution_mode: str = EXECUTION_MODE_DEFAULT,
    ):
        self.execution_mode = enforce_execution_mode(execution_mode)
        self.cost_model = cost_model or CostModel.from_json()
        self.initial_balance = float(initial_balance)
        self.units = int(units)
        self.criteria = criteria

    @staticmethod
    def _jpy_rate(pair: str, current_mids: dict[str, float]) -> float:
        quote = pair[3:]
        rates = {"USDJPY": 150.0, "EURJPY": 162.0, "GBPJPY": 190.0, "AUDJPY": 98.0, "CADJPY": 108.0}
        rates.update(current_mids)
        return quote_to_jpy(quote, rates)

    def _check_and_update_position(
        self,
        pos: GuardedPosition,
        snap: _OOSBarSnap,
        now_utc: pd.Timestamp,
        current_mids: dict[str, float],
    ) -> TradeRecord | None:
        """確定バー1本に対して既存建玉の SL/TP/TIME 決済および BE/トレーリング更新を行う。"""
        pc = self.cost_model.get(pos.pair)
        half_sp = 0.5 * self.cost_model.effective_spread_price(pos.pair)
        base_slip = self.cost_model.effective_slip_price(pos.pair)

        o_mid = snap.open
        h_mid = snap.high
        l_mid = snap.low
        c_mid = snap.close

        pos.bars_held += 1
        exit_price: float | None = None
        reason: str | None = None
        exit_extra_cost_pips = half_sp / pc.pip_size
        be_slip_pips = 0.0

        if pos.side == "BUY":
            bid_o, bid_h, bid_l, bid_c = o_mid - half_sp, h_mid - half_sp, l_mid - half_sp, c_mid - half_sp
            if bid_l <= pos.sl:
                if pos.sl_state == "BE":
                    be_slip_pips = self.cost_model.sample_be_slip_pips(pos.pair, pos.opened_at)
                    be_slip_px = be_slip_pips * pc.pip_size
                    exit_price = min(pos.sl - be_slip_px, bid_o)
                    reason = "BE"
                    exit_extra_cost_pips += be_slip_pips
                else:
                    exit_price = min(pos.sl, bid_o) - base_slip
                    reason = "TRAIL" if pos.sl_state == "TRAIL" else "SL"
                    exit_extra_cost_pips += base_slip / pc.pip_size
            elif bid_h >= pos.tp:
                exit_price = max(pos.tp, bid_o)
                reason = "TP"
            elif pos.bars_held >= pos.max_hold_bars:
                exit_price = bid_c - base_slip
                reason = "TIME"
                exit_extra_cost_pips += base_slip / pc.pip_size
            else:
                # 次のバー以降に有効となる建値移動・ATRトレーリング更新
                ref_px = bid_c if pos.close_confirmed_trail else bid_h
                if not pos.disable_early_be and pos.be_trigger > 0:
                    if pos.sl_state == "INITIAL" and (ref_px - pos.entry_price) >= pos.be_trigger:
                        target_be = pos.entry_price + pos.be_lock_offset
                        if target_be < bid_c or not pos.close_confirmed_trail:
                            pos.sl = max(pos.sl, target_be)
                            pos.sl_state = "BE"
                if pos.trail_dist > 0 and (ref_px - pos.entry_price) >= pos.trail_activation:
                    min_floor = pos.entry_price + pos.be_lock_offset
                    new_sl = max(min_floor, ref_px - pos.trail_dist)
                    if pos.close_confirmed_trail:
                        new_sl = min(new_sl, bid_c - 0.05 * pos.initial_atr)
                    if new_sl > pos.sl:
                        pos.sl = new_sl
                        pos.sl_state = "TRAIL"
        else:
            ask_o, ask_h, ask_l, ask_c = o_mid + half_sp, h_mid + half_sp, l_mid + half_sp, c_mid + half_sp
            if ask_h >= pos.sl:
                if pos.sl_state == "BE":
                    be_slip_pips = self.cost_model.sample_be_slip_pips(pos.pair, pos.opened_at)
                    be_slip_px = be_slip_pips * pc.pip_size
                    exit_price = max(pos.sl + be_slip_px, ask_o)
                    reason = "BE"
                    exit_extra_cost_pips += be_slip_pips
                else:
                    exit_price = max(pos.sl, ask_o) + base_slip
                    reason = "TRAIL" if pos.sl_state == "TRAIL" else "SL"
                    exit_extra_cost_pips += base_slip / pc.pip_size
            elif ask_l <= pos.tp:
                exit_price = min(pos.tp, ask_o)
                reason = "TP"
            elif pos.bars_held >= pos.max_hold_bars:
                exit_price = ask_c + base_slip
                reason = "TIME"
                exit_extra_cost_pips += base_slip / pc.pip_size
            else:
                ref_px = ask_c if pos.close_confirmed_trail else ask_l
                if not pos.disable_early_be and pos.be_trigger > 0:
                    if pos.sl_state == "INITIAL" and (pos.entry_price - ref_px) >= pos.be_trigger:
                        target_be = pos.entry_price - pos.be_lock_offset
                        if target_be > ask_c or not pos.close_confirmed_trail:
                            pos.sl = min(pos.sl, target_be)
                            pos.sl_state = "BE"
                if pos.trail_dist > 0 and (pos.entry_price - ref_px) >= pos.trail_activation:
                    min_floor = pos.entry_price - pos.be_lock_offset
                    new_sl = min(min_floor, ref_px + pos.trail_dist)
                    if pos.close_confirmed_trail:
                        new_sl = max(new_sl, ask_c + 0.05 * pos.initial_atr)
                    if new_sl < pos.sl:
                        pos.sl = new_sl
                        pos.sl_state = "TRAIL"

        if exit_price is None or reason is None:
            return None

        diff = (exit_price - pos.entry_price) if pos.side == "BUY" else (pos.entry_price - exit_price)
        pips = diff / pc.pip_size
        pl_jpy = diff * pos.units * self._jpy_rate(pos.pair, current_mids)
        return TradeRecord(
            pos_id=pos.pos_id,
            fold_id=pos.fold_id,
            pair=pos.pair,
            strategy=pos.strategy,
            side=pos.side,
            units=pos.units,
            opened_at=pos.opened_at,
            closed_at=now_utc,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            reason=reason,
            bars_held=pos.bars_held,
            pips=float(pips),
            pl_jpy=float(pl_jpy),
            spread_slip_cost_pips=float(pos.entry_cost_pips + exit_extra_cost_pips),
            be_slip_pips=float(be_slip_pips),
        )

    def _market_close_position(
        self,
        pos: GuardedPosition,
        mid: float,
        now_utc: pd.Timestamp,
        current_mids: dict[str, float],
        reason: str,
    ) -> TradeRecord:
        pc = self.cost_model.get(pos.pair)
        half_sp = 0.5 * self.cost_model.effective_spread_price(pos.pair)
        base_slip = self.cost_model.effective_slip_price(pos.pair)
        exit_price = (mid - half_sp - base_slip) if pos.side == "BUY" else (mid + half_sp + base_slip)
        diff = (exit_price - pos.entry_price) if pos.side == "BUY" else (pos.entry_price - exit_price)
        pips = diff / pc.pip_size
        pl_jpy = diff * pos.units * self._jpy_rate(pos.pair, current_mids)
        exit_cost_pips = (half_sp + base_slip) / pc.pip_size
        return TradeRecord(
            pos_id=pos.pos_id,
            fold_id=pos.fold_id,
            pair=pos.pair,
            strategy=pos.strategy,
            side=pos.side,
            units=pos.units,
            opened_at=pos.opened_at,
            closed_at=now_utc,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            reason=reason,
            bars_held=pos.bars_held,
            pips=float(pips),
            pl_jpy=float(pl_jpy),
            spread_slip_cost_pips=float(pos.entry_cost_pips + exit_cost_pips),
            be_slip_pips=0.0,
        )

    def _unrealized_pl_jpy(self, open_positions: list[GuardedPosition], current_mids: dict[str, float]) -> float:
        total = 0.0
        for pos in open_positions:
            mid = current_mids.get(pos.pair)
            if mid is None:
                continue
            half_sp = 0.5 * self.cost_model.effective_spread_price(pos.pair)
            mark = (mid - half_sp) if pos.side == "BUY" else (mid + half_sp)
            diff = (mark - pos.entry_price) if pos.side == "BUY" else (pos.entry_price - mark)
            total += diff * pos.units * self._jpy_rate(pos.pair, current_mids)
        return total

    def run(
        self,
        bars_by_pair: dict[str, pd.DataFrame],
        timeframe: str = "1h",
        spec: StrategySpec = StrategySpec(),
        variant_name: str = "V0_baseline",
        wick_cfg: WickProtectionConfig = WickProtectionConfig(),
        guard_enabled: bool = False,
        tier1_cfg: Tier1Config | None = None,
        macro_store: MacroStore | None = None,
        macro_regime_filter: MacroRegimeFilter | None = None,
        is_pair_selector_cfg: ISPairSelectorConfig | None = None,
        spread_spike_schedule: dict[pd.Timestamp, float] | None = None,
        is_days: int = 180,
        oos_days: int = 60,
        step_days: int | None = None,
        as_of_limit: datetime | pd.Timestamp | None = None,
        close_at_fold_end: bool = True,
    ) -> GuardedWFResult:
        """ローリング・ウォークフォワード検証（`RiskGuard`＋ヒゲ耐性オプション対応）を実行する。"""
        enforce_execution_mode(self.execution_mode)
        if timeframe not in TIMEFRAME_DELTA:
            raise ValueError(f"未対応の timeframe: {timeframe}")

        prepared: dict[str, pd.DataFrame] = {}
        for p, df in bars_by_pair.items():
            if df is None or df.empty:
                continue
            norm = df if "published_at" in df.columns else attach_published_at(df, timeframe)
            if as_of_limit is not None:
                norm = slice_as_of(norm, as_of_limit)
            if not norm.empty:
                prepared[p] = norm

        all_pub = sorted({ts for df in prepared.values() for ts in pd.DatetimeIndex(df["published_at"])})
        pub_index = pd.DatetimeIndex(all_pub, tz="UTC") if all_pub else pd.DatetimeIndex([], tz="UTC")
        folds = generate_walk_forward_folds(pub_index, is_days=is_days, oos_days=oos_days, step_days=step_days)
        all_causal_feats = build_causal_features(prepared)

        t1_resolved = tier1_cfg or Tier1Config(
            pre_event_minutes=45,
            pre_event_policy="SMART_ESCAPE",
            surprise_action="SMART_ESCAPE",
            spread_shock_mult=3.0,
            range_atr_mult=3.2,
            breaker_cooldown_minutes=180,
            breaker_action="SMART_ESCAPE",
            max_daily_loss_jpy=18_000.0,
            max_daily_dd_pct=0.03,
            max_consecutive_losses=5,
            kill_switch_action="SMART_ESCAPE",
            smart_escape_atr_threshold=1.0,
            smart_escape_lock_atr=0.15,
            smart_escape_trail_atr=0.9,
        )

        balance = self.initial_balance
        peak_equity = self.initial_balance
        max_dd_jpy = 0.0
        max_dd_pct = 0.0

        all_trades: list[TradeRecord] = []
        fold_summaries: list[WFFoldSummary] = []
        equity_points: list[dict] = []
        all_escape_logs: list[EscapeLogEntry] = []
        smart_closed_count = 0
        smart_tightened_count = 0
        favorable_breakout_held_count = 0
        macro_blocked_entries = 0
        fold_pair_selections: list[ISPairSelectionResult] = []

        open_positions: list[GuardedPosition] = []
        current_mids: dict[str, float] = {}
        current_atrs: dict[str, float] = {}
        next_pos_id = 1

        # close_at_fold_end=False（連続OOS検証）でも状態が継続するよう必要時に共有可能にする
        shared_controller = (
            RiskGuardController(
                tier1=Tier1Guard(t1_resolved),
                tier2=Tier2LLMJudge(Tier2Config(provider="mock")),
                execution_mode=self.execution_mode,
            )
            if (guard_enabled and not close_at_fold_end)
            else None
        )

        for fold in folds:
            train_df = _build_is_dataset_from_causal_feats(
                all_causal_feats,
                is_start=fold.is_start,
                is_end=fold.is_end,
                horizon=spec.horizon,
            )
            predictor = FoldPredictor(spec)
            predictor.fit(train_df)

            # In-Sample 完結型の動的通貨ペア選別（OOS データ一切不使用）
            active_fold_pairs: set[str] | None = None
            if is_pair_selector_cfg is not None:
                eff_sl_sel = max(spec.sl_atr * wick_cfg.sl_buffer_mult, wick_cfg.min_sl_atr)
                eff_tp_sel = (
                    wick_cfg.tp_atr_override if wick_cfg.tp_atr_override is not None else spec.tp_atr
                )
                sel_res = select_active_pairs_for_fold(
                    bars_or_feats_by_pair=all_causal_feats,
                    is_start=fold.is_start,
                    is_end=fold.is_end,
                    spec=spec,
                    cost_model=self.cost_model,
                    sl_atr_eff=eff_sl_sel,
                    tp_atr_eff=eff_tp_sel,
                    disable_early_be=wick_cfg.disable_early_be,
                    fold_id=fold.fold_id,
                    cfg=is_pair_selector_cfg,
                    units=self.units,
                )
                fold_pair_selections.append(sel_res)
                active_fold_pairs = set(sel_res.active_pairs)

            for p, f in all_causal_feats.items():
                past = f[f["published_at"] <= fold.is_end]
                if not past.empty:
                    current_mids[p] = float(past["close"].iloc[-1])
                    if not pd.isna(past["atr"].iloc[-1]):
                        current_atrs[p] = float(past["atr"].iloc[-1])

            # Fold OOS 区間の各バー特徴量・推論値を一括前処理（行独立・未来参照ゼロ）
            oos_bar_map: dict[pd.Timestamp, dict[str, _OOSBarSnap]] = {}
            for p in sorted(all_causal_feats.keys()):
                f_all = all_causal_feats[p]
                f_oos = f_all[(f_all["published_at"] > fold.oos_start) & (f_all["published_at"] <= fold.oos_end)]
                if f_oos.empty:
                    continue
                valid_mask = ~f_oos[WF_FEATURE_COLS + ["atr"]].isna().any(axis=1)
                p_up_map: dict[int, float] = {}
                if valid_mask.any():
                    valid_df = f_oos.loc[valid_mask]
                    preds = predictor.predict_proba_up(valid_df)
                    for r_idx, prob_val in enumerate(preds):
                        p_up_map[r_idx] = float(prob_val)

                pubs = f_oos["published_at"].tolist()
                opens = f_oos["open"].to_numpy(dtype=float)
                highs = f_oos["high"].to_numpy(dtype=float)
                lows = f_oos["low"].to_numpy(dtype=float)
                closes = f_oos["close"].to_numpy(dtype=float)
                atrs = f_oos["atr"].to_numpy(dtype=float)
                valids = valid_mask.to_numpy(dtype=bool)
                v_cursor = 0
                for i_bar, pub_ts in enumerate(pubs):
                    is_v = bool(valids[i_bar])
                    prob = p_up_map[v_cursor] if is_v else 0.5
                    if is_v:
                        v_cursor += 1
                    atr_v = 0.0 if pd.isna(atrs[i_bar]) else float(atrs[i_bar])
                    oos_bar_map.setdefault(pub_ts, {})[p] = _OOSBarSnap(
                        pair=p,
                        open=float(opens[i_bar]),
                        high=float(highs[i_bar]),
                        low=float(lows[i_bar]),
                        close=float(closes[i_bar]),
                        atr=atr_v,
                        has_valid_features=is_v,
                        p_up=prob,
                    )

            controller = shared_controller
            if guard_enabled and controller is None:
                controller = RiskGuardController(
                    tier1=Tier1Guard(t1_resolved),
                    tier2=Tier2LLMJudge(Tier2Config(provider="mock")),
                    execution_mode=self.execution_mode,
                )

            oos_timestamps = pub_index[(pub_index > fold.oos_start) & (pub_index <= fold.oos_end)]
            fold_trades_start_idx = len(all_trades)
            fold_peak = balance
            fold_max_dd_pct = 0.0
            current_day = ""
            day_start_equity = balance
            consecutive_losses = 0

            for now_utc in oos_timestamps:
                now_dt = now_utc.to_pydatetime()
                dyn_sp_mult = float(spread_spike_schedule.get(now_utc, 1.0)) if spread_spike_schedule else 1.0

                just_closed = oos_bar_map.get(now_utc, {})
                anomaly_inputs: list[MarketAnomalyInput] = []
                range_shocked_pairs: dict[str, _OOSBarSnap] = {}
                for p, snap in just_closed.items():
                    current_mids[p] = snap.close
                    if snap.atr > 0:
                        current_atrs[p] = snap.atr
                        if (snap.high - snap.low) / snap.atr >= t1_resolved.range_atr_mult:
                            range_shocked_pairs[p] = snap
                    base_sp = PAIRS[p].spread_pips if p in PAIRS else self.cost_model.get(p).spread_pips
                    anomaly_inputs.append(
                        MarketAnomalyInput(
                            pair=p,
                            current_spread_pips=base_sp * dyn_sp_mult,
                            normal_spread_pips=base_sp,
                            bar_range=snap.high - snap.low,
                            atr=snap.atr,
                            bar_open=snap.open,
                            bar_close=snap.close,
                        )
                    )

                # A. 確定したバーに対する通常の決済・SL更新判定
                still_open: list[GuardedPosition] = []
                for pos in open_positions:
                    if pos.pair in just_closed and pos.opened_at < now_utc:
                        closed_rec = self._check_and_update_position(
                            pos, just_closed[pos.pair], now_utc, current_mids
                        )
                        if closed_rec is not None:
                            balance += closed_rec.pl_jpy
                            consecutive_losses = (consecutive_losses + 1) if closed_rec.pl_jpy < 0 else 0
                            all_trades.append(closed_rec)
                            continue
                    still_open.append(pos)
                open_positions = still_open

                # 日次トラッキング（日付切替時に連敗カウンタと当日基準エクイティをリセット）
                day_str = now_dt.strftime("%Y-%m-%d")
                eq_before_guard = balance + self._unrealized_pl_jpy(open_positions, current_mids)
                if day_str != current_day:
                    current_day = day_str
                    day_start_equity = eq_before_guard
                    consecutive_losses = 0
                daily_loss = max(0.0, day_start_equity - eq_before_guard)
                daily_dd = daily_loss / max(day_start_equity, 1.0)

                # B. RiskGuard (Tier 1 SMART_ESCAPE / イベント防御) 判定と既存建玉の分岐処置
                decision = GuardDecision()
                if controller is not None:
                    decision = controller.step(
                        now_utc=now_dt,
                        store=macro_store,
                        market_inputs=anomaly_inputs,
                        daily_loss_jpy=daily_loss,
                        daily_dd_pct=daily_dd,
                        consecutive_losses=consecutive_losses,
                    )
                    affected_cnt = 0
                    if (
                        decision.action in ("SMART_ESCAPE", "ESCAPE_ALL", "TIGHTEN_SL")
                        or decision.directional_ban
                    ):
                        next_open: list[GuardedPosition] = []
                        for pos in open_positions:
                            mid = current_mids.get(pos.pair, pos.entry_price)
                            half_sp = 0.5 * self.cost_model.effective_spread_price(pos.pair)
                            mark = (mid - half_sp) if pos.side == "BUY" else (mid + half_sp)
                            atr_ref = current_atrs.get(pos.pair, pos.initial_atr)

                            # 1) ADVERSE_ONLY サーキットブレーカー: 当該ペア自身が急変バーの場合のみ足方向と建玉方向を照合
                            if decision.trigger_type == "adverse_circuit_breaker":
                                if pos.pair in range_shocked_pairs:
                                    s_bar = range_shocked_pairs[pos.pair]
                                    adv_out = evaluate_adverse_cb_position(
                                        side=pos.side,
                                        entry_price=pos.entry_price,
                                        current_sl=pos.sl,
                                        current_sl_state=pos.sl_state,
                                        bar_open=s_bar.open,
                                        bar_close=s_bar.close,
                                        mark_price=mark,
                                        atr=atr_ref,
                                        profit_threshold_atr=t1_resolved.smart_escape_atr_threshold,
                                        lock_offset_atr=t1_resolved.smart_escape_lock_atr,
                                        tighten_trail_atr=t1_resolved.smart_escape_trail_atr,
                                    )
                                    if adv_out.is_favorable_breakout:
                                        # 順行ブレイク: 強制決済せず継続（>= +1.0 ATR のときのみ建値+0.15Aへロック）
                                        favorable_breakout_held_count += 1
                                        if adv_out.disposition == "FAVORABLE_LOCK":
                                            pos.sl = adv_out.new_sl
                                            pos.sl_state = adv_out.new_sl_state
                                            smart_tightened_count += 1
                                        next_open.append(pos)
                                        continue
                                    else:
                                        affected_cnt += 1
                                        if adv_out.disposition == "ESCAPE_ALL":
                                            rec = self._market_close_position(
                                                pos,
                                                mid,
                                                now_utc,
                                                current_mids,
                                                reason="SMART_ESCAPE:adverse_circuit_breaker",
                                            )
                                            balance += rec.pl_jpy
                                            consecutive_losses = (consecutive_losses + 1) if rec.pl_jpy < 0 else 0
                                            all_trades.append(rec)
                                            smart_closed_count += 1
                                            continue
                                        else:
                                            pos.sl = adv_out.new_sl
                                            pos.sl_state = adv_out.new_sl_state
                                            smart_tightened_count += 1
                                            next_open.append(pos)
                                            continue
                                else:
                                    # 他ペアの単一バー急変には巻き込まずそのまま維持
                                    next_open.append(pos)
                                    continue

                            # 2) 方向禁止（イベントサプライズ等）または強制 ESCAPE_ALL の場合は即時決済
                            if decision.is_direction_banned(pos.pair, pos.side) or (
                                decision.action == "ESCAPE_ALL" and decision.affects_pair(pos.pair)
                            ):
                                rec = self._market_close_position(
                                    pos, mid, now_utc, current_mids, reason=f"ESCAPE:{decision.trigger_type}"
                                )
                                balance += rec.pl_jpy
                                consecutive_losses = (consecutive_losses + 1) if rec.pl_jpy < 0 else 0
                                all_trades.append(rec)
                                affected_cnt += 1
                                continue

                            # 3) 無方向 SMART_ESCAPE（キルスイッチ・スプレッド拡大・VIX急騰・従来無方向CB）
                            if decision.action == "SMART_ESCAPE" and decision.affects_pair(pos.pair):
                                outcome = evaluate_smart_escape_position(
                                    side=pos.side,
                                    entry_price=pos.entry_price,
                                    current_sl=pos.sl,
                                    current_sl_state=pos.sl_state,
                                    mark_price=mark,
                                    atr=atr_ref,
                                    profit_threshold_atr=t1_resolved.smart_escape_atr_threshold,
                                    lock_offset_atr=t1_resolved.smart_escape_lock_atr,
                                    tighten_trail_atr=t1_resolved.smart_escape_trail_atr,
                                )
                                affected_cnt += 1
                                if outcome.disposition == "ESCAPE_ALL":
                                    rec = self._market_close_position(
                                        pos,
                                        mid,
                                        now_utc,
                                        current_mids,
                                        reason=f"SMART_ESCAPE:{decision.trigger_type}",
                                    )
                                    balance += rec.pl_jpy
                                    consecutive_losses = (consecutive_losses + 1) if rec.pl_jpy < 0 else 0
                                    all_trades.append(rec)
                                    smart_closed_count += 1
                                    continue
                                else:
                                    pos.sl = outcome.new_sl
                                    pos.sl_state = outcome.new_sl_state
                                    smart_tightened_count += 1

                            elif decision.action == "TIGHTEN_SL" and decision.affects_pair(pos.pair):
                                if pos.side == "BUY":
                                    pos.sl = max(pos.sl, min(pos.entry_price, mark - 0.5 * atr_ref))
                                else:
                                    pos.sl = min(pos.sl, max(pos.entry_price, mark + 0.5 * atr_ref))
                                affected_cnt += 1

                            next_open.append(pos)
                        open_positions = next_open

                    controller.record_escape(now_dt, decision, affected_cnt)

                # C. 新規エントリー判定（RiskGuard 許可ペア・方向のみ）
                held_pairs = {pos.pair for pos in open_positions}
                slots = spec.max_positions - len(open_positions)
                if slots > 0 and just_closed:
                    scored: list[tuple[float, str, str, _OOSBarSnap]] = []
                    for pair in sorted(just_closed.keys()):
                        if pair in held_pairs:
                            continue
                        if active_fold_pairs is not None and pair not in active_fold_pairs:
                            continue
                        snap = just_closed[pair]
                        if not snap.has_valid_features or snap.atr <= 0:
                            continue
                        atr_val = snap.atr
                        eff_sp = self.cost_model.effective_spread_price(pair)
                        eff_slip = self.cost_model.effective_slip_price(pair)
                        sp_atr_ratio = (eff_sp + 2.0 * eff_slip) / atr_val
                        if sp_atr_ratio > spec.max_spread_atr_ratio:
                            continue

                        p_up = snap.p_up
                        side = "BUY" if p_up >= 0.5 else "SELL"
                        win_prob = p_up if side == "BUY" else (1.0 - p_up)
                        if win_prob < spec.score_threshold:
                            continue

                        if controller is not None and not controller.can_open_position(
                            now_dt, pair, side, decision
                        ):
                            continue

                        if macro_regime_filter is not None:
                            m_dec = macro_regime_filter.evaluate_entry(now_utc, pair, side)
                            if not m_dec.allowed:
                                macro_blocked_entries += 1
                                continue

                        # エントリー選別の期待値式は V0〜V3 で同一基準に固定（出口・防御の効果のみを純粋分離）
                        rr = spec.tp_atr / max(spec.sl_atr, 1e-9)
                        ev = win_prob * rr - (1.0 - win_prob) * 1.0 - sp_atr_ratio
                        if ev < spec.min_ev:
                            continue

                        scored.append((ev, pair, side, snap))

                    scored.sort(key=lambda x: x[0], reverse=True)
                    for _, pair, side, snap in scored[:slots]:
                        mid = snap.close
                        atr_val = snap.atr
                        entry_px, entry_cost_pips = self.cost_model.entry_price(pair, side, mid)

                        eff_sl_atr = max(spec.sl_atr * wick_cfg.sl_buffer_mult, wick_cfg.min_sl_atr)
                        eff_tp_atr = (
                            wick_cfg.tp_atr_override
                            if wick_cfg.tp_atr_override is not None
                            else spec.tp_atr
                        )
                        eff_be_atr = (
                            wick_cfg.be_trigger_atr_override
                            if wick_cfg.be_trigger_atr_override is not None
                            else spec.be_trigger_atr
                        )
                        eff_trail_atr = (
                            wick_cfg.trail_atr_override
                            if wick_cfg.trail_atr_override is not None
                            else spec.trail_atr
                        )
                        trail_act_atr = (
                            wick_cfg.trail_activation_atr
                            if wick_cfg.close_confirmed_trail
                            else eff_be_atr
                        )

                        sl_dist = eff_sl_atr * atr_val
                        tp_dist = eff_tp_atr * atr_val
                        sl_px = (entry_px - sl_dist) if side == "BUY" else (entry_px + sl_dist)
                        tp_px = (entry_px + tp_dist) if side == "BUY" else (entry_px - tp_dist)

                        open_positions.append(
                            GuardedPosition(
                                pos_id=next_pos_id,
                                fold_id=fold.fold_id,
                                pair=pair,
                                strategy=spec.name,
                                side=side,
                                units=self.units,
                                opened_at=now_utc,
                                entry_price=entry_px,
                                sl=sl_px,
                                tp=tp_px,
                                sl_state="INITIAL",
                                initial_atr=atr_val,
                                be_trigger=eff_be_atr * atr_val,
                                be_lock_offset=wick_cfg.be_lock_offset_atr * atr_val,
                                trail_dist=eff_trail_atr * atr_val,
                                trail_activation=trail_act_atr * atr_val,
                                close_confirmed_trail=wick_cfg.close_confirmed_trail,
                                disable_early_be=wick_cfg.disable_early_be,
                                max_hold_bars=spec.max_hold_bars,
                                entry_cost_pips=entry_cost_pips,
                            )
                        )
                        next_pos_id += 1

                # D. 時価評価エクイティ＆最大DD更新
                eq = balance + self._unrealized_pl_jpy(open_positions, current_mids)
                peak_equity = max(peak_equity, eq)
                dd_jpy = peak_equity - eq
                dd_pct = dd_jpy / peak_equity if peak_equity > 0 else 0.0
                max_dd_jpy = max(max_dd_jpy, dd_jpy)
                max_dd_pct = max(max_dd_pct, dd_pct)

                fold_peak = max(fold_peak, eq)
                fold_dd_pct = (fold_peak - eq) / fold_peak if fold_peak > 0 else 0.0
                fold_max_dd_pct = max(fold_max_dd_pct, fold_dd_pct)
                equity_points.append(
                    {
                        "published_at": now_utc,
                        "fold_id": fold.fold_id,
                        "balance": balance,
                        "equity": eq,
                        "drawdown_pct": dd_pct,
                        "open_positions": len(open_positions),
                    }
                )

            if close_at_fold_end and open_positions and len(oos_timestamps) > 0:
                end_ts = oos_timestamps[-1]
                for pos in open_positions:
                    mid = current_mids.get(pos.pair, pos.entry_price)
                    rec = self._market_close_position(pos, mid, end_ts, current_mids, reason="FOLD_END")
                    balance += rec.pl_jpy
                    all_trades.append(rec)
                open_positions = []
                peak_equity = max(peak_equity, balance)
                dd_jpy = peak_equity - balance
                dd_pct = dd_jpy / peak_equity if peak_equity > 0 else 0.0
                max_dd_jpy = max(max_dd_jpy, dd_jpy)
                max_dd_pct = max(max_dd_pct, dd_pct)

            if controller is not None and shared_controller is None:
                all_escape_logs.extend(controller.escape_logs)

            fold_trades = all_trades[fold_trades_start_idx:]
            f_pls = [t.pl_jpy for t in fold_trades]
            f_wins = sum(1 for v in f_pls if v > 0)
            fold_summaries.append(
                WFFoldSummary(
                    fold_id=fold.fold_id,
                    is_start=str(fold.is_start),
                    is_end=str(fold.is_end),
                    oos_start=str(fold.oos_start),
                    oos_end=str(fold.oos_end),
                    is_train_samples=predictor.train_samples,
                    model_backend=predictor.backend,
                    oos_trades=len(fold_trades),
                    oos_win_rate=(f_wins / len(fold_trades)) if fold_trades else 0.0,
                    oos_pf=compute_profit_factor(f_pls),
                    oos_pl_jpy=float(sum(f_pls)),
                    oos_max_dd_pct=float(fold_max_dd_pct),
                )
            )

        if shared_controller is not None:
            all_escape_logs.extend(shared_controller.escape_logs)

        pls = [t.pl_jpy for t in all_trades]
        total_trades = len(all_trades)
        wins = sum(1 for v in pls if v > 0)
        win_rate = (wins / total_trades) if total_trades > 0 else 0.0
        pf = compute_profit_factor(pls)
        total_pl_jpy = float(sum(pls))
        total_pips = float(sum(t.pips for t in all_trades))
        total_cost_pips = float(sum(t.spread_slip_cost_pips for t in all_trades))
        be_exits = [t for t in all_trades if t.reason == "BE"]
        be_neg_count = sum(1 for t in be_exits if t.be_slip_pips > 0)

        escape_by_trigger: dict[str, int] = {}
        for entry in all_escape_logs:
            escape_by_trigger[entry.trigger_type] = escape_by_trigger.get(entry.trigger_type, 0) + 1

        by_pair: dict[str, dict] = {}
        for p in sorted(prepared.keys()):
            pt = [t for t in all_trades if t.pair == p]
            p_pls = [t.pl_jpy for t in pt]
            by_pair[p] = {
                "trades": len(pt),
                "win_rate": round((sum(1 for v in p_pls if v > 0) / len(pt)), 4) if pt else 0.0,
                "pf": round(compute_profit_factor(p_pls), 3),
                "pl_jpy": round(float(sum(p_pls)), 1),
                "pips": round(float(sum(t.pips for t in pt)), 2),
                "cost_pips": round(float(sum(t.spread_slip_cost_pips for t in pt)), 2),
            }

        judgment = evaluate_acceptance(pf, max_dd_pct, total_trades, self.criteria)
        return GuardedWFResult(
            variant_name=variant_name,
            execution_mode=self.execution_mode,
            strategy_name=spec.name,
            timeframe=timeframe,
            pairs=sorted(prepared.keys()),
            initial_balance=self.initial_balance,
            final_balance=balance,
            total_trades=total_trades,
            win_rate=win_rate,
            profit_factor=pf,
            total_pl_jpy=total_pl_jpy,
            total_pips=total_pips,
            max_drawdown_jpy=max_dd_jpy,
            max_drawdown_pct=max_dd_pct,
            total_cost_pips=total_cost_pips,
            be_exit_count=len(be_exits),
            be_neg_slip_count=be_neg_count,
            escape_signal_count=len(all_escape_logs),
            smart_closed_count=smart_closed_count,
            smart_tightened_count=smart_tightened_count,
            escape_by_trigger=escape_by_trigger,
            escape_logs=all_escape_logs,
            folds=fold_summaries,
            trades=all_trades,
            equity_curve=pd.DataFrame(equity_points),
            judgment=judgment,
            by_pair=by_pair,
            favorable_breakout_held_count=favorable_breakout_held_count,
            macro_blocked_entries=macro_blocked_entries,
            fold_pair_selections=fold_pair_selections,
        )
