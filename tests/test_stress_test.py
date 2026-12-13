"""Phase 2 単体テスト: 6種改ざんモードの異常注入・元データ不変性・レポート出力検証。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.backtester import CostModel, StrategySpec, TradeRecord  # noqa: E402
from research.data_loader import synthetic_multiyear_bars  # noqa: E402
from stress_test.perturber import (  # noqa: E402
    PerturbConfig,
    apply_bar_perturbations,
    apply_drop_top_wins,
    apply_flash_crash_gap,
    apply_latency_delay,
    apply_price_noise,
    apply_slippage_shock,
    run_monte_carlo_bootstrap,
)
from stress_test.runner import run_stress_suite  # noqa: E402


def test_slippage_shock_amplifies_costs_without_mutating_base():
    base = CostModel.from_json()
    orig_spread = base.spread_multiplier
    orig_rate = base.get("USDJPY").be_negative_slip_rate

    shocked = apply_slippage_shock(
        base,
        spread_multiplier=3.0,
        slippage_multiplier=4.0,
        be_neg_slip_rate_override=0.90,
        be_neg_slip_pips_override=2.0,
    )
    assert base.spread_multiplier == orig_spread
    assert base.get("USDJPY").be_negative_slip_rate == orig_rate

    assert shocked.spread_multiplier == pytest.approx(orig_spread * 3.0)
    assert shocked.slippage_multiplier == pytest.approx(4.0)
    assert shocked.get("USDJPY").be_negative_slip_rate == pytest.approx(0.90)
    assert shocked.effective_spread_price("USDJPY") > base.effective_spread_price("USDJPY")


def test_drop_top_wins_removes_top_5_and_10_percent():
    ts = pd.Timestamp("2025-01-01", tz="UTC")
    trades = [
        TradeRecord(i + 1, 1, "USDJPY", "SWING", "BUY", 10000, ts, ts, 150.0, 150.1, "TP", 3, 10.0, pl, 0.3, 0.0)
        for i, pl in enumerate([1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 50000, -3000, -2000])
    ]
    kept10, summary10 = apply_drop_top_wins(trades, drop_top_pct=0.10)
    assert summary10["dropped_count"] == 1
    assert all(t.pl_jpy < 50000 for t in kept10)
    assert summary10["total_pl_jpy"] < sum(t.pl_jpy for t in trades)

    kept5, summary5 = apply_drop_top_wins(trades, drop_top_pct=0.05)
    assert summary5["dropped_count"] == 1
    assert len(kept5) == len(trades) - 1


def test_monte_carlo_bootstrap_1000_iterations_percentiles():
    rng = np.random.default_rng(123)
    pls = rng.normal(loc=150.0, scale=2500.0, size=120)
    mc = run_monte_carlo_bootstrap(pls, initial_balance=1_000_000.0, iterations=1000, block_size=5, seed=42)
    assert mc.iterations == 1000
    assert mc.trade_count == 120
    assert 0.0 <= mc.max_dd_p50_pct <= mc.max_dd_p95_pct <= mc.max_dd_p99_pct
    assert 0.0 <= mc.ruin_prob_pct <= 100.0


def test_bar_perturbations_do_not_mutate_original_and_inject_anomalies():
    orig = synthetic_multiyear_bars(pairs=("USDJPY", "EURUSD"), timeframe="1h", n_bars=120, seed=7)
    orig_usdjpy_snapshot = orig["USDJPY"].copy()

    crashed = apply_flash_crash_gap(
        orig, timeframe="1h", pips_min=150.0, pips_max=500.0, crash_index=60, seed=11
    )
    # 元データは完全に不変
    pd.testing.assert_frame_equal(orig["USDJPY"], orig_usdjpy_snapshot)
    # 注入地点で 150 pips (1.50円) 以上のギャップが発生していること
    jump = abs(float(crashed["USDJPY"]["open"].iloc[60]) - float(crashed["USDJPY"]["close"].iloc[59]))
    assert jump >= 1.40

    noised = apply_price_noise(orig, timeframe="1h", atr_k=0.6, seed=11)
    assert (noised["USDJPY"]["high"] >= orig["USDJPY"]["high"]).all()
    assert (noised["USDJPY"]["low"] <= orig["USDJPY"]["low"]).all()

    delayed = apply_latency_delay(orig, timeframe="1h", delay_bars=2)
    assert len(delayed["USDJPY"]) == len(orig["USDJPY"]) - 2
    assert delayed["USDJPY"]["close"].iloc[0] == pytest.approx(orig["USDJPY"]["close"].iloc[2])


def test_stress_runner_outputs_perturbed_parquet_and_markdown_report(tmp_path: Path):
    bars = synthetic_multiyear_bars(pairs=("USDJPY", "EURUSD"), timeframe="4h", n_bars=400, seed=99)
    spec = StrategySpec(name="STRESS_DEMO", model_type="rule", score_threshold=0.52, min_ev=-0.20)
    scenarios = [
        PerturbConfig(name="slippage_shock", modes=("slippage_shock",)),
        PerturbConfig(name="drop_top_wins_10pct", modes=("drop_top_wins",), drop_top_pct=0.10),
        PerturbConfig(
            name="combined_bar_shock",
            modes=("flash_crash_gap", "price_noise", "latency_delay"),
            crash_count_per_pair=1,
            latency_bars=1,
        ),
    ]
    rows, mc, report_path = run_stress_suite(
        bars_by_pair=bars,
        timeframe="4h",
        spec=spec,
        scenarios=scenarios,
        is_days=25,
        oos_days=15,
        mc_iterations=200,
        perturbed_root=tmp_path / "perturbed",
        report_path=tmp_path / "stress_test_report.md",
    )
    assert len(rows) == 4
    assert (tmp_path / "perturbed" / "combined_bar_shock" / "USDJPY_4h.parquet").exists()
    text = report_path.read_text(encoding="utf-8")
    assert "Phase 2: 市場データ・約定履歴 改ざんストレステストレポート" in text
    assert "<svg" in text
    assert "最大DD 95%タイル" in text
