"""Phase 5 結合テスト: SMART_ESCAPE 分岐・防御統合WFの未来参照ゼロ保証・LIVEロック・固定4パターン検証。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from macro_feed.calendar_feed import mock_calendar_events  # noqa: E402
from macro_feed.store import MacroStore, to_utc_iso  # noqa: E402
from research.backtester import CostModel, StrategySpec, WalkForwardBacktester  # noqa: E402
from research.data_loader import MAJOR_PAIRS, synthetic_multiyear_bars  # noqa: E402
from research.guarded_backtester import (  # noqa: E402
    GuardedWalkForwardBacktester,
    WickProtectionConfig,
)
from risk_guard import (  # noqa: E402
    LiveExecutionLockedError,
    MarketAnomalyInput,
    Tier1Config,
    Tier1Guard,
    evaluate_smart_escape_position,
)
from scripts.run_phase5_ablation import (  # noqa: E402
    DEFAULT_SMART_TIER1,
    FIXED_VARIANTS,
    run_ablation_suite,
)


def _tamper_future_bars(
    bars_by_pair: dict[str, pd.DataFrame],
    cutoff_utc: pd.Timestamp,
) -> dict[str, pd.DataFrame]:
    mutated: dict[str, pd.DataFrame] = {}
    for pair, df in bars_by_pair.items():
        copy_df = df.copy()
        future_mask = copy_df["published_at"] > cutoff_utc
        for col in ("open", "high", "low", "close"):
            copy_df.loc[future_mask, col] = copy_df.loc[future_mask, col] * 25.0 + 111.11
        copy_df.loc[future_mask, "high"] = copy_df.loc[future_mask, ["open", "high", "low", "close"]].max(axis=1)
        copy_df.loc[future_mask, "low"] = copy_df.loc[future_mask, ["open", "high", "low", "close"]].min(axis=1)
        mutated[pair] = copy_df
    return mutated


def test_smart_escape_branches_losing_vs_profitable_trend_positions():
    """SMART_ESCAPE が含み損/微益(<+1.0 ATR)を即決済し、トレンド玉(>=+1.0 ATR)を TIGHTEN_SL 継続する。"""
    # 1) BUY 含み損 (-0.5 ATR) -> ESCAPE_ALL
    out_loss = evaluate_smart_escape_position(
        side="BUY", entry_price=150.00, current_sl=149.00, current_sl_state="INITIAL",
        mark_price=149.75, atr=0.50, profit_threshold_atr=1.0,
    )
    assert out_loss.disposition == "ESCAPE_ALL"
    assert out_loss.unrealized_atr == pytest.approx(-0.5)

    # 2) BUY 微益 (+0.8 ATR < +1.0 ATR) -> ESCAPE_ALL
    out_small = evaluate_smart_escape_position(
        side="BUY", entry_price=150.00, current_sl=149.00, current_sl_state="INITIAL",
        mark_price=150.40, atr=0.50, profit_threshold_atr=1.0,
    )
    assert out_small.disposition == "ESCAPE_ALL"

    # 3) BUY 伸長トレンド玉 (+2.2 ATR >= +1.0 ATR) -> TIGHTEN_SL（建値超え利益ロック＋トレール）
    out_trend_buy = evaluate_smart_escape_position(
        side="BUY", entry_price=150.00, current_sl=149.00, current_sl_state="INITIAL",
        mark_price=151.10, atr=0.50, profit_threshold_atr=1.0, lock_offset_atr=0.15, tighten_trail_atr=0.9,
    )
    assert out_trend_buy.disposition == "TIGHTEN_SL"
    assert out_trend_buy.new_sl > 150.00
    assert out_trend_buy.new_sl < 151.10
    assert out_trend_buy.new_sl_state == "TRAIL"

    # 4) SELL 伸長トレンド玉 (+2.0 ATR >= +1.0 ATR) -> TIGHTEN_SL（建値未満へ利益ロック）
    out_trend_sell = evaluate_smart_escape_position(
        side="SELL", entry_price=150.00, current_sl=151.00, current_sl_state="INITIAL",
        mark_price=149.00, atr=0.50, profit_threshold_atr=1.0, lock_offset_atr=0.15, tighten_trail_atr=0.9,
    )
    assert out_trend_sell.disposition == "TIGHTEN_SL"
    assert out_trend_sell.new_sl < 150.00
    assert out_trend_sell.new_sl > 149.00

    # Tier1Guard のサーキットブレーカーが SMART_ESCAPE を返却できること
    g = Tier1Guard(Tier1Config(range_atr_mult=3.0, breaker_action="SMART_ESCAPE"))
    dec = g.evaluate(
        now_utc=pd.Timestamp("2026-10-01T12:00:00Z").to_pydatetime(),
        market_inputs=[MarketAnomalyInput("USDJPY", 0.2, 0.2, bar_range=1.8, atr=0.4)],
    )
    assert dec.action == "SMART_ESCAPE"


def test_guarded_backtester_live_lock_and_v0_exact_compatibility():
    """LIVE ロックが維持され、かつ V0 設定で既存 WalkForwardBacktester と完全一致することを検証する。"""
    with pytest.raises(LiveExecutionLockedError):
        GuardedWalkForwardBacktester(execution_mode="LIVE")

    bars = synthetic_multiyear_bars(pairs=("USDJPY", "EURUSD", "GBPJPY"), timeframe="4h", n_bars=600, seed=17)
    cost = CostModel.from_json()
    spec = StrategySpec(
        name="COMPAT_CHECK",
        model_type="lgbm",
        horizon=4,
        score_threshold=0.53,
        min_ev=-0.10,
        max_spread_atr_ratio=0.80,
        tp_atr=2.5,
        sl_atr=1.5,
        be_trigger_atr=1.0,
        trail_atr=1.2,
        max_hold_bars=12,
        n_estimators=40,
        min_train_samples=80,
    )
    res_orig = WalkForwardBacktester(cost_model=cost).run(bars, "4h", spec=spec, is_days=50, oos_days=25)
    res_v0 = GuardedWalkForwardBacktester(cost_model=cost).run(
        bars, "4h", spec=spec, variant_name="V0_baseline", guard_enabled=False, is_days=50, oos_days=25
    )

    assert res_v0.execution_mode == "FORWARD_PAPER"
    assert res_v0.total_trades == res_orig.total_trades
    assert res_v0.total_pl_jpy == pytest.approx(res_orig.total_pl_jpy)
    pd.testing.assert_frame_equal(res_v0.equity_curve, res_orig.equity_curve, check_exact=True)


def test_guarded_backtester_no_lookahead_bias_with_smart_escape_and_wick_trail(tmp_path: Path):
    """RiskGuard(SMART_ESCAPE)＋ヒゲ耐性＋MacroStore 統合状態で未来バーを25倍改ざんしても過去側が完全不変。"""
    bars_a = synthetic_multiyear_bars(pairs=MAJOR_PAIRS, timeframe="4h", n_bars=850, seed=505)
    cutoff = bars_a["USDJPY"]["published_at"].iloc[560]
    bars_b = _tamper_future_bars(bars_a, cutoff)

    store = MacroStore(db_path=tmp_path / "macro_wf.db")
    store.upsert_events(mock_calendar_events(anchor_utc=cutoff.to_pydatetime()))

    spec = StrategySpec(
        name="PHASE5_CAUSAL",
        model_type="lgbm",
        horizon=4,
        score_threshold=0.52,
        min_ev=-0.20,
        max_spread_atr_ratio=0.90,
        tp_atr=2.4,
        sl_atr=1.5,
        be_trigger_atr=1.0,
        max_hold_bars=12,
        n_estimators=40,
        min_train_samples=100,
    )
    wick_cfg = WickProtectionConfig(
        sl_buffer_mult=1.25,
        min_sl_atr=1.8,
        disable_early_be=True,
        be_lock_offset_atr=0.20,
        trail_atr_override=1.4,
        close_confirmed_trail=True,
        trail_activation_atr=1.2,
    )
    t1_cfg = Tier1Config(
        pre_event_minutes=120,
        pre_event_policy="SMART_ESCAPE",
        surprise_action="SMART_ESCAPE",
        range_atr_mult=2.2,
        breaker_action="SMART_ESCAPE",
        kill_switch_action="SMART_ESCAPE",
    )

    bt = GuardedWalkForwardBacktester(cost_model=CostModel.from_json())
    res_a = bt.run(
        bars_a, "4h", spec=spec, variant_name="V3", wick_cfg=wick_cfg,
        guard_enabled=True, tier1_cfg=t1_cfg, macro_store=store,
        is_days=80, oos_days=30, close_at_fold_end=False,
    )
    res_b = bt.run(
        bars_b, "4h", spec=spec, variant_name="V3", wick_cfg=wick_cfg,
        guard_enabled=True, tier1_cfg=t1_cfg, macro_store=store,
        is_days=80, oos_days=30, close_at_fold_end=False,
    )

    eq_a = res_a.equity_curve[res_a.equity_curve["published_at"] <= cutoff].reset_index(drop=True)
    eq_b = res_b.equity_curve[res_b.equity_curve["published_at"] <= cutoff].reset_index(drop=True)
    assert len(eq_a) > 20
    pd.testing.assert_frame_equal(eq_a, eq_b, check_exact=True)

    closed_a = [t for t in res_a.trades if t.closed_at <= cutoff]
    closed_b = [t for t in res_b.trades if t.closed_at <= cutoff]
    assert closed_a == closed_b

    cutoff_iso = to_utc_iso(cutoff.to_pydatetime())
    esc_a = [e for e in res_a.escape_logs if e.timestamp_utc <= cutoff_iso]
    esc_b = [e for e in res_b.escape_logs if e.timestamp_utc <= cutoff_iso]
    assert esc_a == esc_b


def test_fixed_4_variants_ablation_runner_and_candidate_yaml(tmp_path: Path):
    """グリッドサーチなしの固定4パターン（V0〜V3）のみを実行し、レポートと候補YAMLを生成する。"""
    assert [v.name for v in FIXED_VARIANTS] == [
        "V0_baseline",
        "V1_guard_smart",
        "V2_wick_guard",
        "V3_wick_guard_trail",
    ]
    assert DEFAULT_SMART_TIER1.breaker_action == "SMART_ESCAPE"

    bars = synthetic_multiyear_bars(pairs=("USDJPY", "EURUSD"), timeframe="4h", n_bars=480, seed=88)
    outcomes, best, _, rep_path, cand_path = run_ablation_suite(
        bars_by_pair=bars,
        timeframe="4h",
        is_days=40,
        oos_days=20,
        mc_iterations=100,
        perturbed_root=tmp_path / "perturbed",
        report_path=tmp_path / "phase5_ablation_report.md",
        candidate_yaml_path=tmp_path / "phase5_candidate.yaml",
    )
    assert len(outcomes) == 4
    assert rep_path.exists()
    assert cand_path.exists()

    cfg_loaded = yaml.safe_load(cand_path.read_text(encoding="utf-8"))
    assert cfg_loaded["execution_mode"] == "FORWARD_PAPER"
    assert cfg_loaded["live_execution_locked"] is True
    assert cfg_loaded["selected_variant"] == best.variant.name
