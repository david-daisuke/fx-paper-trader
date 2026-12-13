"""Phase 6 結合・未来参照ゼロ保証テスト: ADVERSE_ONLY CB・マクロレジーム・IS動的ペア選別。"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from macro_feed.market_macro import mock_macro_points  # noqa: E402
from macro_feed.store import MacroMarketPoint, MacroStore, to_utc_iso  # noqa: E402
from research.backtester import CostModel, StrategySpec, TradeRecord  # noqa: E402
from research.data_loader import MAJOR_PAIRS, synthetic_multiyear_bars  # noqa: E402
from research.guarded_backtester import (  # noqa: E402
    GuardedWalkForwardBacktester,
    WickProtectionConfig,
)
from research.is_pair_selector import (  # noqa: E402
    ISPairSelectorConfig,
    select_active_pairs_for_fold,
    select_pairs_from_is_trades,
)
from research.macro_regime_filter import MacroRegimeConfig, MacroRegimeFilter  # noqa: E402
from risk_guard import (  # noqa: E402
    LiveExecutionLockedError,
    MarketAnomalyInput,
    Tier1Config,
    Tier1Guard,
    evaluate_adverse_cb_position,
)
from scripts.run_phase6_ablation import PHASE6_PATTERNS, run_phase6_ablation  # noqa: E402


def _tamper_future_bars(
    bars_by_pair: dict[str, pd.DataFrame],
    cutoff_utc: pd.Timestamp,
) -> dict[str, pd.DataFrame]:
    mutated: dict[str, pd.DataFrame] = {}
    for pair, df in bars_by_pair.items():
        copy_df = df.copy()
        future_mask = copy_df["published_at"] > cutoff_utc
        for col in ("open", "high", "low", "close"):
            copy_df.loc[future_mask, col] = copy_df.loc[future_mask, col] * 30.0 + 222.22
        copy_df.loc[future_mask, "high"] = copy_df.loc[future_mask, ["open", "high", "low", "close"]].max(axis=1)
        copy_df.loc[future_mask, "low"] = copy_df.loc[future_mask, ["open", "high", "low", "close"]].min(axis=1)
        mutated[pair] = copy_df
    return mutated


def test_adverse_only_cb_holds_favorable_breakout_and_escapes_adverse_shock():
    """ADVERSE_ONLY で「逆行大陰線は退避・順行大陽線は継続」となり、スプレッド/VIXは方向不問で発火する。"""
    # 1) LONG 保有中に大陰線 (open=150.20 -> close=148.60): 逆行ショック -> <1.0A は即 ESCAPE_ALL
    adv_bear = evaluate_adverse_cb_position(
        side="BUY",
        entry_price=150.00,
        current_sl=148.75,
        current_sl_state="INITIAL",
        bar_open=150.20,
        bar_close=148.80,
        mark_price=148.80,
        atr=0.50,
    )
    assert not adv_bear.is_favorable_breakout
    assert adv_bear.disposition == "ESCAPE_ALL"

    # 2) LONG 保有中に大陽線・初動微益 (+0.6 ATR < 1.0 ATR): 順行ブレイク -> 強制決済せず FAVORABLE_HOLD（SL維持）
    fav_bull_init = evaluate_adverse_cb_position(
        side="BUY",
        entry_price=150.00,
        current_sl=148.75,
        current_sl_state="INITIAL",
        bar_open=149.80,
        bar_close=150.30,
        mark_price=150.30,
        atr=0.50,
    )
    assert fav_bull_init.is_favorable_breakout
    assert fav_bull_init.disposition == "FAVORABLE_HOLD"
    assert fav_bull_init.new_sl == pytest.approx(148.75)

    # 3) LONG 保有中に大陽線・伸長 (+1.8 ATR >= 1.0 ATR): 順行ブレイク -> 強制決済せず建値+0.15Aへロック
    fav_bull_ext = evaluate_adverse_cb_position(
        side="BUY",
        entry_price=150.00,
        current_sl=148.75,
        current_sl_state="INITIAL",
        bar_open=150.10,
        bar_close=150.90,
        mark_price=150.90,
        atr=0.50,
        lock_offset_atr=0.15,
    )
    assert fav_bull_ext.is_favorable_breakout
    assert fav_bull_ext.disposition == "FAVORABLE_LOCK"
    assert fav_bull_ext.new_sl == pytest.approx(150.00 + 0.15 * 0.50)

    # 4) Tier1Guard: 単一バー値幅のみ発火時は adverse_circuit_breaker、スプレッド異常時は従来通り方向不問 circuit_breaker
    g = Tier1Guard(
        Tier1Config(
            spread_shock_mult=3.0,
            range_atr_mult=3.2,
            breaker_action="SMART_ESCAPE",
            breaker_direction_mode="ADVERSE_ONLY",
        )
    )
    now = datetime(2026, 10, 10, 12, 0, tzinfo=timezone.utc)
    d_range = g.evaluate(
        now_utc=now,
        market_inputs=[
            MarketAnomalyInput(
                "USDJPY", 0.2, 0.2, bar_range=1.80, atr=0.45, bar_open=150.00, bar_close=151.60
            )
        ],
    )
    assert d_range.trigger_type == "adverse_circuit_breaker"
    assert "SHORT_USDJPY" in d_range.directional_ban
    assert not d_range.is_direction_banned("USDJPY", "BUY")

    d_spread = g.evaluate(
        now_utc=now,
        market_inputs=[
            MarketAnomalyInput(
                "USDJPY", 0.9, 0.2, bar_range=1.80, atr=0.45, bar_open=150.00, bar_close=151.60
            )
        ],
    )
    assert d_spread.trigger_type == "circuit_breaker"


def test_macro_regime_filter_causality_and_missing_data_handling(tmp_path: Path):
    """MacroRegimeFilter が published_at <= t を厳守し、VIX欠損時Fail-Closed・金利差欠損時VIX単独稼働する。"""
    t0 = datetime(2026, 6, 1, 0, 0, tzinfo=timezone.utc)

    # 1) VIX 欠損時はフェイルオープンせず安全側で遮断
    empty_flt = MacroRegimeFilter(points_by_symbol={})
    dec_missing = empty_flt.evaluate_entry(t0 + timedelta(days=1), "USDJPY", "BUY")
    assert not dec_missing.allowed
    assert dec_missing.reason == "vix_missing_fail_closed"

    # 2) VIX 正常・金利差欠損時はログ記録のうえ VIX フィルターのみで稼働
    vix_only_pts = {
        "^VIX": [
            MacroMarketPoint(
                ts=to_utc_iso(t0),
                symbol="^VIX",
                close=16.0,
                pct_change_1d=2.0,
                published_at=to_utc_iso(t0 + timedelta(days=1)),
                source="test",
            )
        ]
    }
    vix_flt = MacroRegimeFilter(points_by_symbol=vix_only_pts)
    dec_vix_ok = vix_flt.evaluate_entry(t0 + timedelta(days=1, hours=4), "USDJPY", "BUY")
    assert dec_vix_ok.allowed
    assert dec_vix_ok.reason == "vix_ok_spread_fallback"

    # 3) 金利差5日急落 (-0.35 <= -0.25) 時はクロス円 BUY のみ遮断、SELL や EURUSD は許可
    pts_a: dict[str, list[MacroMarketPoint]] = {"^VIX": [], "US_JP_10Y_SPREAD": []}
    spread_vals = [3.40, 3.38, 3.35, 3.30, 3.25, 3.00]  # 5日変化 = 3.00 - 3.40 = -0.40
    for d, sp_v in enumerate(spread_vals):
        day_dt = t0 + timedelta(days=d)
        pub_dt = day_dt + timedelta(days=1)
        pts_a["^VIX"].append(
            MacroMarketPoint(to_utc_iso(day_dt), "^VIX", 17.5, 1.5, to_utc_iso(pub_dt), "test")
        )
        pts_a["US_JP_10Y_SPREAD"].append(
            MacroMarketPoint(to_utc_iso(day_dt), "US_JP_10Y_SPREAD", sp_v, -2.0, to_utc_iso(pub_dt), "test")
        )

    cutoff = t0 + timedelta(days=6, hours=6)
    # cutoff より未来に VIX=99.0 の大暴騰を注入したデータセット B を作成
    pts_b = {k: list(v) for k, v in pts_a.items()}
    future_pub = to_utc_iso(t0 + timedelta(days=7))
    pts_b["^VIX"].append(
        MacroMarketPoint(to_utc_iso(t0 + timedelta(days=6)), "^VIX", 99.0, 400.0, future_pub, "test")
    )

    flt_a = MacroRegimeFilter(pts_a)
    flt_b = MacroRegimeFilter(pts_b)

    for pair in MAJOR_PAIRS:
        for side in ("BUY", "SELL"):
            da = flt_a.evaluate_entry(cutoff, pair, side)
            db = flt_b.evaluate_entry(cutoff, pair, side)
            assert da == db  # 未来改ざんに対して完全不変

    assert not flt_a.evaluate_entry(cutoff, "USDJPY", "BUY").allowed
    assert flt_a.evaluate_entry(cutoff, "USDJPY", "SELL").allowed
    assert flt_a.evaluate_entry(cutoff, "EURUSD", "BUY").allowed


def test_is_pair_selector_excludes_worst_pairs_without_oos_leakage():
    """IS ペア選別が PF<1.0 & 取引>=15 の最大2ペアを除外し、OOS 改ざんに対してビット単位で不変である。"""
    t_is_end = pd.Timestamp("2026-06-01T00:00:00Z")
    t_trade = pd.Timestamp("2026-05-01T00:00:00Z")

    # CADJPY (20件 PF 0.50), AUDJPY (18件 PF 0.75), GBPJPY (16件 PF 0.90), USDJPY (20件 PF 1.40), EURUSD (10件 PF 0.40 < 15件)
    synth_trades: list[TradeRecord] = []
    tid = 1
    specs = [
        ("CADJPY", 20, 500.0, -1000.0),
        ("AUDJPY", 18, 750.0, -1000.0),
        ("GBPJPY", 16, 900.0, -1000.0),
        ("USDJPY", 20, 1400.0, -1000.0),
        ("EURUSD", 10, 400.0, -1000.0),
    ]
    for pair, n_cnt, win_pl, loss_pl in specs:
        for k in range(n_cnt):
            pl = win_pl if k % 2 == 0 else loss_pl
            synth_trades.append(
                TradeRecord(tid, 1, pair, "S", "BUY", 10000, t_trade, t_trade, 100.0, 100.0, "TP", 2, 1.0, pl, 0.1, 0.0)
            )
            tid += 1

    res = select_pairs_from_is_trades(list(MAJOR_PAIRS), synth_trades, is_end=t_is_end)
    # 取引>=15 かつ PF<1.0 の3ペア (CADJPY 0.50, AUDJPY 0.75, GBPJPY 0.90) のうちワースト2ペアのみ除外、EURUSDは取引10<15のため除外しない
    assert res.excluded_pairs == ["CADJPY", "AUDJPY"]
    assert set(res.active_pairs) == {"USDJPY", "EURUSD", "GBPJPY"}

    # OOS データ混入トレードを渡すと即 AssertionError で検知すること
    bad_trade = TradeRecord(
        999, 1, "USDJPY", "S", "BUY", 10000, t_trade, t_is_end + pd.Timedelta(hours=1),
        100.0, 100.0, "TP", 2, 1.0, -5000.0, 0.1, 0.0
    )
    with pytest.raises(AssertionError):
        select_pairs_from_is_trades(list(MAJOR_PAIRS), [bad_trade], is_end=t_is_end)

    # 実バーからの select_active_pairs_for_fold で is_end 以降の OOS を30倍に改ざんしても結果が完全一致すること
    bars_a = synthetic_multiyear_bars(pairs=MAJOR_PAIRS, timeframe="4h", n_bars=500, seed=606)
    is_start = bars_a["USDJPY"]["published_at"].iloc[0]
    is_end = bars_a["USDJPY"]["published_at"].iloc[320]
    bars_b = _tamper_future_bars(bars_a, is_end)

    spec = StrategySpec(name="SEL_CAUSAL", model_type="lgbm", horizon=4, score_threshold=0.51, min_ev=-0.30, n_estimators=30, min_train_samples=60)
    cost = CostModel.from_json()
    sel_a = select_active_pairs_for_fold(bars_a, is_start, is_end, spec, cost)
    sel_b = select_active_pairs_for_fold(bars_b, is_start, is_end, spec, cost)
    assert sel_a == sel_b


def test_phase6_full_pipeline_no_lookahead_and_runner_outputs(tmp_path: Path):
    """P6_D（ADVERSE_ONLY CB＋マクロ＋ISペア選別）全体の未来改ざん不変性とアブレーション出力を検証する。"""
    with pytest.raises(LiveExecutionLockedError):
        GuardedWalkForwardBacktester(execution_mode="LIVE")

    bars_a = synthetic_multiyear_bars(pairs=MAJOR_PAIRS, timeframe="4h", n_bars=820, seed=707)
    cutoff = bars_a["USDJPY"]["published_at"].iloc[550]
    bars_b = _tamper_future_bars(bars_a, cutoff)

    store_a = MacroStore(db_path=tmp_path / "m_a.db")
    store_b = MacroStore(db_path=tmp_path / "m_b.db")
    base_pts = mock_macro_points(days=200, anchor_utc=cutoff.to_pydatetime())
    store_a.upsert_market_points(base_pts)
    future_shock = MacroMarketPoint(
        ts=to_utc_iso(cutoff.to_pydatetime() + timedelta(days=2)),
        symbol="^VIX",
        close=85.0,
        pct_change_1d=300.0,
        published_at=to_utc_iso(cutoff.to_pydatetime() + timedelta(days=3)),
        source="tamper",
    )
    store_b.upsert_market_points(base_pts + [future_shock])

    spec = StrategySpec(
        name="P6_FULL_CAUSAL",
        model_type="lgbm",
        horizon=4,
        score_threshold=0.52,
        min_ev=-0.20,
        max_spread_atr_ratio=0.90,
        tp_atr=2.5,
        sl_atr=1.5,
        max_hold_bars=12,
        n_estimators=35,
        min_train_samples=80,
    )
    t1 = Tier1Config(range_atr_mult=2.4, breaker_action="SMART_ESCAPE", breaker_direction_mode="ADVERSE_ONLY")
    wick = WickProtectionConfig(sl_buffer_mult=1.25, min_sl_atr=1.8, disable_early_be=True, trail_atr_override=0.0)
    sel_cfg = ISPairSelectorConfig(min_is_pf=1.0, min_is_trades=5, max_excluded_pairs=2)

    bt = GuardedWalkForwardBacktester(cost_model=CostModel.from_json())
    res_a = bt.run(
        bars_a, "4h", spec=spec, variant_name="P6_D", wick_cfg=wick,
        guard_enabled=True, tier1_cfg=t1,
        macro_regime_filter=MacroRegimeFilter.from_store(store_a, MacroRegimeConfig()),
        is_pair_selector_cfg=sel_cfg,
        is_days=80, oos_days=30, close_at_fold_end=False,
    )
    res_b = bt.run(
        bars_b, "4h", spec=spec, variant_name="P6_D", wick_cfg=wick,
        guard_enabled=True, tier1_cfg=t1,
        macro_regime_filter=MacroRegimeFilter.from_store(store_b, MacroRegimeConfig()),
        is_pair_selector_cfg=sel_cfg,
        is_days=80, oos_days=30, close_at_fold_end=False,
    )

    eq_a = res_a.equity_curve[res_a.equity_curve["published_at"] <= cutoff].reset_index(drop=True)
    eq_b = res_b.equity_curve[res_b.equity_curve["published_at"] <= cutoff].reset_index(drop=True)
    pd.testing.assert_frame_equal(eq_a, eq_b, check_exact=True)
    assert [t for t in res_a.trades if t.closed_at <= cutoff] == [t for t in res_b.trades if t.closed_at <= cutoff]

    # アブレーションランナーの固定パターン定義とファイル生成確認
    assert [p.name for p in PHASE6_PATTERNS] == [
        "V0_baseline",
        "P6_A_wick_only",
        "P6_B_wick_adverse_cb",
        "P6_C_macro_regime",
        "P6_D_is_pair_filter",
    ]
    short_bars = {p: df.iloc[:360].copy() for p, df in bars_a.items()}
    outcomes, best, _, rep_md, cand_yml = run_phase6_ablation(
        bars_by_pair=short_bars,
        macro_store=store_a,
        timeframe="4h",
        is_days=35,
        oos_days=20,
        mc_iterations=50,
        perturbed_root=tmp_path / "perturbed",
        report_path=tmp_path / "phase6_ablation_report.md",
        candidate_yaml_path=tmp_path / "phase6_candidate.yaml",
    )
    assert len(outcomes) == 5
    assert rep_md.exists()
    cfg = yaml.safe_load(cand_yml.read_text(encoding="utf-8"))
    assert cfg["execution_mode"] == "FORWARD_PAPER"
    assert cfg["live_execution_locked"] is True
    assert cfg["selected_pattern"] == best.pattern.name
