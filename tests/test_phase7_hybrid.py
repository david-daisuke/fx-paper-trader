"""Phase 7 ハイブリッド戦略（ルール＋トリプルバリア・メタラベリング＋Zスコア選定）の未来参照ゼロ・動作検証テスト。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.backtester import CostModel  # noqa: E402
from research.data_loader import attach_published_at  # noqa: E402
from research.phase7_hybrid import (  # noqa: E402
    HybridStrategyConfig,
    HybridWalkForwardBacktester,
    build_hybrid_causal_features,
    build_triple_barrier_meta_dataset,
)


def _make_synthetic_1h(n: int = 1200, seed: int = 7) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="1h", tz="UTC")
    out: dict[str, pd.DataFrame] = {}
    for p_idx, pair in enumerate(("USDJPY", "EURUSD", "GBPJPY")):
        base = 150.0 if pair.endswith("JPY") else 1.10
        step = 0.08 if pair.endswith("JPY") else 0.0008
        drift = np.sin(np.linspace(0, 12 + p_idx, n)) * step * 0.4
        close = base + np.cumsum(rng.normal(0.0, step, size=n) + drift)
        open_ = np.roll(close, 1)
        open_[0] = base
        high = np.maximum(open_, close) + np.abs(rng.normal(0.0, step * 0.6, size=n))
        low = np.minimum(open_, close) - np.abs(rng.normal(0.0, step * 0.6, size=n))
        df = pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": 100.0}, index=idx)
        out[pair] = attach_published_at(df, "1h")
    return out


@pytest.mark.parametrize("mode", ["legacy_1h", "trend_carry_4h", "mean_reversion_1h", "session_flow_1h", "yz_portfolio_1h"])
def test_phase7_zero_lookahead_features_and_triple_barrier_purge(mode: str):
    """未来バー（cutoff より先）を極端に改ざんしても、全モードの過去特徴量とISトリプルバリア学習データがビット単位で一致すること。"""
    bars = _make_synthetic_1h(n=900, seed=11)
    cfg = HybridStrategyConfig(primary_mode=mode, use_meta_labeling=True, min_meta_samples=20)
    cost = CostModel.from_json(None)

    cutoff = bars["USDJPY"]["published_at"].iloc[600]
    is_start = bars["USDJPY"]["published_at"].iloc[100]

    # 改ざん版: cutoff より後の価格を10倍に破壊
    bars_mut = {}
    for p, df in bars.items():
        m = df.copy()
        fut = m["published_at"] > cutoff
        m.loc[fut, ["open", "high", "low", "close"]] *= 10.0
        bars_mut[p] = m

    feats_orig = build_hybrid_causal_features(bars, cfg)
    feats_mut = build_hybrid_causal_features(bars_mut, cfg)

    for p in bars:
        a = feats_orig[p][feats_orig[p]["published_at"] <= cutoff]
        b = feats_mut[p][feats_mut[p]["published_at"] <= cutoff]
        pd.testing.assert_frame_equal(a, b)

    meta_orig = build_triple_barrier_meta_dataset(feats_orig, is_start, cutoff, cfg, cost)
    meta_mut = build_triple_barrier_meta_dataset(feats_mut, is_start, cutoff, cfg, cost)
    if not meta_orig.empty:
        assert (meta_orig["exit_published_at"] <= cutoff).all()
    pd.testing.assert_frame_equal(meta_orig, meta_mut)


def test_phase7_live_mode_locked_and_wf_runs():
    """`LIVE` モードが即座に拒否され、`FORWARD_PAPER` でハイブリッドWFが完走すること。"""
    bars = _make_synthetic_1h(n=1400, seed=19)
    cfg = HybridStrategyConfig(use_meta_labeling=True, min_meta_samples=15, use_is_pair_selector=True, is_min_trades=3)
    cost = CostModel.from_json(None)

    with pytest.raises(PermissionError):
        HybridWalkForwardBacktester(cfg=cfg, cost_model=cost, execution_mode="LIVE")

    bt = HybridWalkForwardBacktester(cfg=cfg, cost_model=cost, execution_mode="FORWARD_PAPER")
    res = bt.run(bars, timeframe="1h", train_days=25, test_days=10, step_days=10)
    assert res.execution_mode == "FORWARD_PAPER"
    assert len(res.folds) >= 2
    assert res.total_trades >= 1
