"""Phase 2: 市場データ・約定履歴の改ざん（ストレステスト）パッケージ。"""
from stress_test.perturber import (
    MonteCarloSummary,
    PerturbConfig,
    apply_bar_perturbations,
    apply_drop_top_wins,
    apply_flash_crash_gap,
    apply_latency_delay,
    apply_price_noise,
    apply_slippage_shock,
    run_monte_carlo_bootstrap,
)

__all__ = [
    "MonteCarloSummary",
    "PerturbConfig",
    "apply_bar_perturbations",
    "apply_drop_top_wins",
    "apply_flash_crash_gap",
    "apply_latency_delay",
    "apply_price_noise",
    "apply_slippage_shock",
    "run_monte_carlo_bootstrap",
]
