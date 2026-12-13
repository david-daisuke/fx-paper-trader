"""約定履歴・市場データの「改ざん（ストレステスト）」純粋関数群（Phase 2）。

実装する6種の改ざんモード（単独・複合実行対応、シード固定で再現可能）:
1. `slippage_shock`: スプレッド・スリッページを N 倍化し、建値決済(BE)に確率的マイナス滑りを注入。
2. `drop_top_wins`: 上位 5% / 10% の大勝ちトレードを強制除外してエッジの頑健性を確認。
3. `monte_carlo`: 約定履歴の損益系列を 1,000 回リサンプリング（ブロック・ブートストラップ）し、
   最大DDの 95%・99% タイルと破産確率を算出。
4. `flash_crash_gap`: OHLCV の指定またはランダム地点に 150〜500 pips の急騰落・窓開けを注入。
5. `price_noise`: 高値・安値に ±ATR×k のストップ狩りヒゲノイズを付加。
6. `latency_delay`: エントリー・決済判定を 1〜N バー遅延させる。
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ENGINE_SRC = ROOT / "engine" / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ENGINE_SRC) not in sys.path:
    sys.path.insert(0, str(ENGINE_SRC))

from config import PAIRS  # noqa: E402
from features import atr  # noqa: E402
from research.backtester import CostModel, PairCost, TradeRecord, compute_profit_factor  # noqa: E402
from research.data_loader import TIMEFRAME_DELTA, attach_published_at  # noqa: E402


@dataclass
class PerturbConfig:
    """単一または複合改ざんシナリオの設定。"""

    name: str = "baseline"
    modes: tuple[str, ...] = ()
    seed: int = 42
    # 1. slippage_shock
    spread_multiplier: float = 2.5
    slippage_multiplier: float = 3.0
    be_neg_slip_rate_override: float | None = 0.75
    be_neg_slip_pips_override: float | None = 1.5
    # 2. drop_top_wins
    drop_top_pct: float = 0.10  # 0.05 (5%) or 0.10 (10%)
    # 3. monte_carlo
    mc_iterations: int = 1000
    mc_block_size: int = 5
    mc_ruin_drawdown_pct: float = 0.15
    # 4. flash_crash_gap
    crash_pips_min: float = 150.0
    crash_pips_max: float = 500.0
    crash_count_per_pair: int = 2
    crash_index: int | None = None
    # 5. price_noise
    noise_atr_k: float = 0.5
    # 6. latency_delay
    latency_bars: int = 2


@dataclass(frozen=True)
class MonteCarloSummary:
    """ブロック・ブートストラップによるモンテカルロ検証結果。"""

    iterations: int
    block_size: int
    trade_count: int
    mean_pl_jpy: float
    p05_pl_jpy: float
    p50_pl_jpy: float
    max_dd_p50_pct: float
    max_dd_p95_pct: float
    max_dd_p99_pct: float
    ruin_prob_pct: float


def _pip_size(pair: str) -> float:
    if pair in PAIRS:
        return PAIRS[pair].pip_size
    return 0.01 if pair.endswith("JPY") else 0.0001


# ------------------------------------------------------------------------------
# 1. slippage_shock
# ------------------------------------------------------------------------------
def apply_slippage_shock(
    base_cost: CostModel,
    spread_multiplier: float = 2.5,
    slippage_multiplier: float = 3.0,
    be_neg_slip_rate_override: float | None = 0.75,
    be_neg_slip_pips_override: float | None = 1.5,
    seed: int = 42,
) -> CostModel:
    """スプレッド・滑りを N 倍化し、BE マイナス滑り確率・幅を悪化させた CostModel を返す。"""
    new_pair_costs: dict[str, PairCost] = {}
    for pair, pc in base_cost.pair_costs.items():
        new_rate = (
            min(max(float(be_neg_slip_rate_override), 0.0), 1.0)
            if be_neg_slip_rate_override is not None
            else pc.be_negative_slip_rate
        )
        new_neg_pips = (
            max(float(be_neg_slip_pips_override), 0.0)
            if be_neg_slip_pips_override is not None
            else pc.be_avg_neg_slip_pips
        )
        new_pair_costs[pair] = PairCost(
            pair=pc.pair,
            pip_size=pc.pip_size,
            spread_pips=pc.spread_pips,
            base_slippage_pips=pc.base_slippage_pips,
            be_negative_slip_rate=new_rate,
            be_avg_slip_pips=max(pc.be_avg_slip_pips, new_rate * new_neg_pips),
            be_avg_neg_slip_pips=new_neg_pips,
        )
    return CostModel(
        pair_costs=new_pair_costs,
        spread_multiplier=base_cost.spread_multiplier * float(spread_multiplier),
        slippage_multiplier=base_cost.slippage_multiplier * float(slippage_multiplier),
        be_slip_mode=base_cost.be_slip_mode,
        seed=seed,
    )


# ------------------------------------------------------------------------------
# 2. drop_top_wins
# ------------------------------------------------------------------------------
def apply_drop_top_wins(
    trades: list[TradeRecord],
    drop_top_pct: float = 0.10,
) -> tuple[list[TradeRecord], dict[str, float]]:
    """勝ちトレードの上位 `drop_top_pct`（例: 0.05 / 0.10）を強制除外した系列と要約を返す。"""
    if not trades or drop_top_pct <= 0.0:
        pls = [t.pl_jpy for t in trades]
        return list(trades), {
            "dropped_count": 0,
            "remaining_count": len(trades),
            "pf": compute_profit_factor(pls),
            "total_pl_jpy": float(sum(pls)),
        }

    winning_indices = [i for i, t in enumerate(trades) if t.pl_jpy > 0]
    if not winning_indices:
        pls = [t.pl_jpy for t in trades]
        return list(trades), {
            "dropped_count": 0,
            "remaining_count": len(trades),
            "pf": compute_profit_factor(pls),
            "total_pl_jpy": float(sum(pls)),
        }

    n_drop = max(1, int(np.ceil(len(winning_indices) * min(drop_top_pct, 1.0))))
    ranked_wins = sorted(winning_indices, key=lambda idx: trades[idx].pl_jpy, reverse=True)
    drop_set = set(ranked_wins[:n_drop])
    kept = [t for i, t in enumerate(trades) if i not in drop_set]
    kept_pls = [t.pl_jpy for t in kept]
    return kept, {
        "dropped_count": len(drop_set),
        "remaining_count": len(kept),
        "pf": compute_profit_factor(kept_pls),
        "total_pl_jpy": float(sum(kept_pls)),
    }


# ------------------------------------------------------------------------------
# 3. monte_carlo (Block Bootstrap)
# ------------------------------------------------------------------------------
def run_monte_carlo_bootstrap(
    pls_jpy: list[float] | np.ndarray,
    initial_balance: float = 17_000_000.0,
    iterations: int = 1000,
    block_size: int = 5,
    ruin_drawdown_pct: float = 0.15,
    seed: int = 42,
) -> MonteCarloSummary:
    """損益系列をブロック・ブートストラップで `iterations` 回リサンプリングし、DD分布と破産確率を算出。"""
    arr = np.asarray(pls_jpy, dtype=float)
    n = len(arr)
    if n == 0 or iterations <= 0:
        return MonteCarloSummary(
            iterations=iterations,
            block_size=block_size,
            trade_count=n,
            mean_pl_jpy=0.0,
            p05_pl_jpy=0.0,
            p50_pl_jpy=0.0,
            max_dd_p50_pct=0.0,
            max_dd_p95_pct=0.0,
            max_dd_p99_pct=0.0,
            ruin_prob_pct=0.0,
        )

    rng = np.random.default_rng(seed)
    blk = max(1, min(int(block_size), n))
    n_blocks = int(np.ceil(n / blk))

    final_pls = np.empty(iterations, dtype=float)
    max_dds = np.empty(iterations, dtype=float)

    for it in range(iterations):
        starts = rng.integers(0, n, size=n_blocks)
        sampled_parts = [np.take(arr, np.arange(s, s + blk), mode="wrap") for s in starts]
        seq = np.concatenate(sampled_parts)[:n]
        eq = initial_balance + np.cumsum(seq)
        eq_with_start = np.r_[initial_balance, eq]
        peaks = np.maximum.accumulate(eq_with_start)
        dds = (peaks - eq_with_start) / np.maximum(peaks, 1.0)
        final_pls[it] = float(seq.sum())
        max_dds[it] = float(dds.max())

    ruin_prob = float(np.mean(max_dds >= ruin_drawdown_pct) * 100.0)
    return MonteCarloSummary(
        iterations=iterations,
        block_size=blk,
        trade_count=n,
        mean_pl_jpy=float(np.mean(final_pls)),
        p05_pl_jpy=float(np.percentile(final_pls, 5)),
        p50_pl_jpy=float(np.percentile(final_pls, 50)),
        max_dd_p50_pct=float(np.percentile(max_dds, 50) * 100.0),
        max_dd_p95_pct=float(np.percentile(max_dds, 95) * 100.0),
        max_dd_p99_pct=float(np.percentile(max_dds, 99) * 100.0),
        ruin_prob_pct=ruin_prob,
    )


# ------------------------------------------------------------------------------
# 4. flash_crash_gap
# ------------------------------------------------------------------------------
def apply_flash_crash_gap(
    bars_by_pair: dict[str, pd.DataFrame],
    timeframe: str = "1h",
    pips_min: float = 150.0,
    pips_max: float = 500.0,
    count_per_pair: int = 2,
    crash_index: int | None = None,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """指定またはランダム地点に 150〜500 pips の急騰落・窓開けを注入する（元データは不変）。"""
    rng = np.random.default_rng(seed)
    out: dict[str, pd.DataFrame] = {}

    for pair, df in bars_by_pair.items():
        if df is None or df.empty:
            out[pair] = df.copy()
            continue
        mod = df.copy()
        n = len(mod)
        if n < 10:
            out[pair] = attach_published_at(mod, timeframe)
            continue

        pip = _pip_size(pair)
        if crash_index is not None:
            indices = [int(np.clip(crash_index, 1, n - 1))]
        else:
            low_i = max(1, int(n * 0.2))
            high_i = max(low_i + 1, n - 2)
            k = min(count_per_pair, high_i - low_i)
            indices = sorted(rng.choice(np.arange(low_i, high_i), size=k, replace=False).tolist())

        for idx_pos in indices:
            mag = float(rng.uniform(pips_min, pips_max)) * pip
            sign = -1.0 if rng.random() < 0.5 else 1.0
            gap = sign * mag
            # 窓開け＋ヒゲ急変を注入し、以降のバーの価格水準も整合的にシフト
            prev_close = float(mod["close"].iloc[idx_pos - 1])
            min_floor = pip * 10.0
            if prev_close + gap <= min_floor:
                gap = abs(gap)
            for col in ("open", "high", "low", "close"):
                mod.iloc[idx_pos:, mod.columns.get_loc(col)] = np.maximum(
                    mod.iloc[idx_pos:, mod.columns.get_loc(col)] + gap,
                    min_floor,
                )
            # 急変バー自体にヒゲのオーバーシュートを追加
            spike = abs(gap) * 0.35
            if gap < 0:
                mod.iloc[idx_pos, mod.columns.get_loc("low")] = max(
                    min_floor, float(mod["low"].iloc[idx_pos]) - spike
                )
            else:
                mod.iloc[idx_pos, mod.columns.get_loc("high")] = float(mod["high"].iloc[idx_pos]) + spike

        out[pair] = attach_published_at(mod, timeframe)
    return out


# ------------------------------------------------------------------------------
# 5. price_noise
# ------------------------------------------------------------------------------
def apply_price_noise(
    bars_by_pair: dict[str, pd.DataFrame],
    timeframe: str = "1h",
    atr_k: float = 0.5,
    seed: int = 42,
) -> dict[str, pd.DataFrame]:
    """高値・安値に ±ATR×k のストップ狩りヒゲノイズを付加する（元データは不変）。"""
    rng = np.random.default_rng(seed)
    out: dict[str, pd.DataFrame] = {}

    for pair, df in bars_by_pair.items():
        if df is None or df.empty:
            out[pair] = df.copy()
            continue
        mod = df.copy()
        a = atr(mod, n=14).bfill().fillna(0.0).to_numpy(dtype=float)
        hi_noise = np.abs(rng.normal(0.0, 1.0, size=len(mod))) * atr_k * a
        lo_noise = np.abs(rng.normal(0.0, 1.0, size=len(mod))) * atr_k * a
        pip = _pip_size(pair)
        mod["high"] = mod["high"].to_numpy(dtype=float) + hi_noise
        mod["low"] = np.maximum(pip * 5.0, mod["low"].to_numpy(dtype=float) - lo_noise)
        out[pair] = attach_published_at(mod, timeframe)
    return out


# ------------------------------------------------------------------------------
# 6. latency_delay
# ------------------------------------------------------------------------------
def apply_latency_delay(
    bars_by_pair: dict[str, pd.DataFrame],
    timeframe: str = "1h",
    delay_bars: int = 2,
) -> dict[str, pd.DataFrame]:
    """エントリー・決済判定を `delay_bars` 本遅延させたOHLCV系列を生成する（元データは不変）。

    特徴量・シグナルは元の確定時刻 `t` で計算される一方、実際の約定・SL/TP判定は
    `delay_bars` 本後の価格帯で評価される状況を再現するため、価格列を後方シフトする。
    """
    if delay_bars <= 0:
        return {p: df.copy() for p, df in bars_by_pair.items()}

    out: dict[str, pd.DataFrame] = {}
    for pair, df in bars_by_pair.items():
        if df is None or df.empty or len(df) <= delay_bars:
            out[pair] = df.copy()
            continue
        mod = df.copy()
        for col in ("open", "high", "low", "close"):
            mod[col] = mod[col].shift(-delay_bars)
        mod = mod.dropna(subset=["open", "high", "low", "close"])
        out[pair] = attach_published_at(mod, timeframe)
    return out


def apply_bar_perturbations(
    bars_by_pair: dict[str, pd.DataFrame],
    cfg: PerturbConfig,
    timeframe: str = "1h",
) -> dict[str, pd.DataFrame]:
    """`PerturbConfig.modes` に指定された市場データ系改ざんを順番に複合適用する。"""
    current = {p: df.copy() for p, df in bars_by_pair.items()}
    for mode in cfg.modes:
        if mode == "flash_crash_gap":
            current = apply_flash_crash_gap(
                current,
                timeframe=timeframe,
                pips_min=cfg.crash_pips_min,
                pips_max=cfg.crash_pips_max,
                count_per_pair=cfg.crash_count_per_pair,
                crash_index=cfg.crash_index,
                seed=cfg.seed,
            )
        elif mode == "price_noise":
            current = apply_price_noise(
                current,
                timeframe=timeframe,
                atr_k=cfg.noise_atr_k,
                seed=cfg.seed + 10,
            )
        elif mode == "latency_delay":
            current = apply_latency_delay(
                current,
                timeframe=timeframe,
                delay_bars=cfg.latency_bars,
            )
    return current
