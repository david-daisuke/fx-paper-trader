"""Phase 7: 1と2の折衷案（15通貨ペア × ルールベース ＋ トリプルバリア・メタラベリング ＋ Zスコア選定）
厳格ウォークフォワード ＆ 4種ストレステスト比較ランナー。

厳守事項:
- 既存のライブ稼働コード（`engine/src/`, `dashboard/`）および元データ（`data/raw/`, `約定履歴.csv`）は変更しない。
- グリッドサーチ・総当たり最適化は一切行わず、固定4パターンのみを同一条件で比較する。
- デフォルトは `EXECUTION_MODE="FORWARD_PAPER"` を維持し、`LIVE` ロックは絶対に解除しない。
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.backtester import (  # noqa: E402
    AcceptanceCriteria,
    CostModel,
    StrategySpec,
)
from research.data_loader import MAJOR_PAIRS, attach_published_at  # noqa: E402
from research.guarded_backtester import GuardedWalkForwardBacktester, WickProtectionConfig  # noqa: E402
from research.is_pair_selector import ISPairSelectorConfig  # noqa: E402
from research.macro_regime_filter import (  # noqa: E402
    MacroRegimeConfig,
    MacroRegimeFilter,
    ensure_macro_history_cached,
)
from research.phase7_hybrid import (  # noqa: E402
    ALL_15_PAIRS,
    HybridStrategyConfig,
    HybridWalkForwardBacktester,
)
from risk_guard.schemas import EXECUTION_MODE_DEFAULT, enforce_execution_mode  # noqa: E402
from risk_guard.tier1_guard import Tier1Config  # noqa: E402
from stress_test.perturber import (  # noqa: E402
    PerturbConfig,
    apply_bar_perturbations,
    apply_drop_top_wins,
    apply_slippage_shock,
    run_monte_carlo_bootstrap,
)

INITIAL_BALANCE = 17_000_000.0

ADVERSE_TIER1 = Tier1Config(
    pre_event_minutes=45,
    pre_event_policy="SMART_ESCAPE",
    surprise_action="SMART_ESCAPE",
    spread_shock_mult=3.0,
    range_atr_mult=3.2,
    breaker_cooldown_minutes=180,
    breaker_action="SMART_ESCAPE",
    breaker_direction_mode="ADVERSE_ONLY",
    max_daily_loss_jpy=18_000.0,
    max_daily_dd_pct=0.03,
    max_consecutive_losses=5,
    kill_switch_action="SMART_ESCAPE",
    smart_escape_atr_threshold=1.0,
    smart_escape_lock_atr=0.15,
    smart_escape_trail_atr=0.9,
)

MACRO_CFG = MacroRegimeConfig(
    vix_max_close=25.0,
    vix_max_pct_change_1d=15.0,
    yield_spread_lookback_days=5,
    yield_spread_plunge_threshold=-0.25,
    fail_closed_on_missing_vix=True,
)

HYBRID_PATTERNS: tuple[HybridStrategyConfig, ...] = (
    HybridStrategyConfig(
        name="P7_A_15pair_rules",
        use_meta_labeling=False,
        use_is_pair_selector=False,
    ),
    HybridStrategyConfig(
        name="P7_B_hybrid_meta_z",
        use_meta_labeling=True,
        z_score_threshold=0.0,
        use_is_pair_selector=False,
    ),
    HybridStrategyConfig(
        name="P7_C_hybrid_meta_is",
        use_meta_labeling=True,
        z_score_threshold=0.0,
        use_is_pair_selector=True,
        is_min_pf=1.00,
        is_min_trades=10,
        is_max_excluded=4,
        is_min_active=5,
    ),
)


def load_common_1h_bars(pairs: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    """`data/raw/` から 1H バーを読み込み、全ペアの共通重なり期間に揃える。"""
    raw: dict[str, pd.DataFrame] = {}
    for p in pairs:
        fp = ROOT / "data" / "raw" / f"{p}_1h.parquet"
        if fp.exists():
            raw[p] = attach_published_at(pd.read_parquet(fp), "1h")
    if not raw:
        raise FileNotFoundError("data/raw/ に 1h parquet が見つかりません。")
    common_start = max(df.index.min() for df in raw.values())
    common_end = min(df.index.max() for df in raw.values())
    return {p: df[(df.index >= common_start) & (df.index <= common_end)].copy() for p, df in raw.items()}


def eval_p6_baseline(
    bars_5: dict[str, pd.DataFrame],
    noise_bars_5: dict[str, pd.DataFrame],
    combo_bars_5: dict[str, pd.DataFrame],
    base_cost: CostModel,
    cost_slip: CostModel,
    cost_comb: CostModel,
    macro_filter: MacroRegimeFilter,
    criteria: AcceptanceCriteria,
) -> dict:
    """比較対照用の現行 `P6_D_is_pair_filter`（方針B: 0.56 / min_ev 0.15 / min_is_trades 12）。"""
    spec = StrategySpec(
        name="LGBM_SWING_1H",
        model_type="lgbm",
        horizon=6,
        score_threshold=0.56,
        min_ev=0.15,
        max_spread_atr_ratio=0.18,
        tp_atr=3.5,
        sl_atr=2.0,
        be_trigger_atr=1.5,
        trail_atr=1.8,
        max_hold_bars=36,
        max_positions=5,
    )
    wick = WickProtectionConfig(sl_buffer_mult=1.25, min_sl_atr=2.5, disable_early_be=True, trail_atr_override=0.0)
    sel_cfg = ISPairSelectorConfig(min_is_pf=1.00, min_is_trades=12, max_excluded_pairs=2, min_active_pairs=1)

    def _run(b_map, cost_m, vname):
        bt = GuardedWalkForwardBacktester(
            cost_model=cost_m,
            criteria=criteria,
            initial_balance=INITIAL_BALANCE,
            execution_mode=EXECUTION_MODE_DEFAULT,
        )
        return bt.run(
            b_map,
            timeframe="1h",
            spec=spec,
            variant_name=vname,
            wick_cfg=wick,
            guard_enabled=True,
            tier1_cfg=ADVERSE_TIER1,
            macro_regime_filter=macro_filter,
            is_pair_selector_cfg=sel_cfg,
            is_days=180,
            oos_days=30,
        )

    res_norm = _run(bars_5, base_cost, "P6_D_norm")
    res_noise = _run(noise_bars_5, base_cost, "P6_D_noise")
    res_slip = _run(bars_5, cost_slip, "P6_D_slip")
    res_combo = _run(combo_bars_5, cost_comb, "P6_D_comb")

    _, top5_summary = apply_drop_top_wins(res_norm.trades, drop_top_pct=0.05)
    mc = run_monte_carlo_bootstrap(
        [t.pl_jpy for t in res_norm.trades],
        initial_balance=INITIAL_BALANCE,
        iterations=1000,
        block_size=5,
        ruin_drawdown_pct=0.15,
        seed=42,
    )

    zero_folds = sum(1 for f in res_norm.folds if f.oos_trades == 0)
    span_weeks = max(
        (pd.Timestamp(res_norm.folds[-1].oos_end) - pd.Timestamp(res_norm.folds[0].oos_start)).total_seconds() / (7.0 * 86400.0),
        1.0,
    ) if res_norm.folds else 1.0
    buy_pct = (sum(1 for t in res_norm.trades if t.side == "BUY") / max(res_norm.total_trades, 1)) * 100.0

    return {
        "name": "P6_D_baseline_5pair",
        "pairs": len(bars_5),
        "trades": res_norm.total_trades,
        "weekly_trades": round(res_norm.total_trades / span_weeks, 2),
        "zero_folds": zero_folds,
        "total_folds": len(res_norm.folds),
        "buy_pct": round(buy_pct, 1),
        "win_rate": res_norm.win_rate,
        "pf": res_norm.profit_factor,
        "pl_jpy": res_norm.total_pl_jpy,
        "max_dd_pct": round(res_norm.max_drawdown_pct * 100.0, 3),
        "noise_pf": res_noise.profit_factor,
        "slip_pf": res_slip.profit_factor,
        "drop5_pf": round(float(top5_summary["pf"]), 4),
        "combo_pf": res_combo.profit_factor,
        "mc_dd95": round(mc.max_dd_p95_pct, 3),
        "mc_ruin": round(mc.ruin_prob_pct, 2),
        "passed": (
            res_norm.profit_factor >= 1.15
            and res_norm.max_drawdown_pct <= 0.15
            and res_norm.total_trades >= 100
            and res_noise.profit_factor >= 1.00
            and res_combo.profit_factor >= 1.00
        ),
    }


def eval_hybrid_pattern(
    cfg: HybridStrategyConfig,
    bars_15: dict[str, pd.DataFrame],
    noise_bars_15: dict[str, pd.DataFrame],
    combo_bars_15: dict[str, pd.DataFrame],
    base_cost: CostModel,
    cost_slip: CostModel,
    cost_comb: CostModel,
    macro_store,
    macro_filter: MacroRegimeFilter,
    criteria: AcceptanceCriteria,
) -> dict:
    def _run(b_map, cost_m, lat=0):
        bt = HybridWalkForwardBacktester(
            cfg=cfg,
            cost_model=cost_m,
            tier1_config=ADVERSE_TIER1,
            macro_store=macro_store,
            macro_regime_filter=macro_filter,
            criteria=criteria,
            initial_balance=INITIAL_BALANCE,
            execution_mode=EXECUTION_MODE_DEFAULT,
        )
        return bt.run(b_map, timeframe="1h", train_days=180, test_days=30, step_days=30, latency_bars=lat)

    res_norm = _run(bars_15, base_cost, 0)
    res_noise = _run(noise_bars_15, base_cost, 0)
    res_slip = _run(bars_15, cost_slip, 0)
    res_combo = _run(combo_bars_15, cost_comb, 1)

    _, top5_summary = apply_drop_top_wins(res_norm.trades, drop_top_pct=0.05)
    mc = run_monte_carlo_bootstrap(
        [t.pl_jpy for t in res_norm.trades],
        initial_balance=INITIAL_BALANCE,
        iterations=1000,
        block_size=5,
        ruin_drawdown_pct=0.15,
        seed=42,
    )

    return {
        "name": cfg.name,
        "pairs": len(bars_15),
        "trades": res_norm.total_trades,
        "weekly_trades": res_norm.avg_weekly_trades,
        "zero_folds": res_norm.zero_trade_folds,
        "total_folds": len(res_norm.folds),
        "buy_pct": res_norm.buy_ratio_pct,
        "win_rate": res_norm.win_rate,
        "pf": res_norm.profit_factor,
        "pl_jpy": res_norm.total_pl_jpy,
        "max_dd_pct": res_norm.max_drawdown_pct,
        "noise_pf": res_noise.profit_factor,
        "slip_pf": res_slip.profit_factor,
        "drop5_pf": round(float(top5_summary["pf"]), 4),
        "combo_pf": res_combo.profit_factor,
        "mc_dd95": round(mc.max_dd_p95_pct, 3),
        "mc_ruin": round(mc.ruin_prob_pct, 2),
        "passed": (
            res_norm.profit_factor >= 1.15
            and res_norm.max_drawdown_pct <= 15.0
            and res_norm.total_trades >= 100
            and res_noise.profit_factor >= 1.00
            and res_combo.profit_factor >= 1.00
        ),
    }


def write_report(rows: list[dict], out_path: Path) -> None:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Phase 7: 1と2の折衷案（15ペア × ルール＋トリプルバリア・メタラベリング＋Zスコア選定）検証レポート",
        "",
        f"- **生成日時:** {now_str}",
        "- **実行モード:** `FORWARD_PAPER`（`LIVE` ロック維持）",
        "- **検証条件:** 過去2年超・ローリングウォークフォワード（180日IS / 30日OOS / Horizon＆Triple-Barrier Purge厳守・実測コスト適用）＋ Phase 6 同一条件の 4種ストレステスト ＋ モンテカルロ1,000回",
        "",
        "## 1. 通常 OOS ＆ 稼働安定性 比較表",
        "",
        "| パターン | ペア数 | OOS取引数 | 週平均取引 | 0回Fold | BUY比率 | 勝率 | OOS PF | 純損益 (円) | 最大DD | 判定 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        verdict = "**PASSED**" if r["passed"] else "REJECTED"
        lines.append(
            f"| `{r['name']}` | {r['pairs']} | {r['trades']} | {r['weekly_trades']:.1f}/週 "
            f"| {r['zero_folds']}/{r['total_folds']} | {r['buy_pct']:.1f}% | {r['win_rate']*100:.1f}% "
            f"| **{r['pf']:.3f}** | {r['pl_jpy']:+,.0f} | {r['max_dd_pct']:.2f}% | {verdict} |"
        )

    lines.extend([
        "",
        "## 2. 4種ストレステスト ＆ モンテカルロ（1,000回）耐性比較",
        "",
        "| パターン | 通常 PF | `price_noise` PF | `slippage_shock` PF | `drop_top_5%` PF | `combined_worst` PF | MC 95% DD | 破産確率 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in rows:
        lines.append(
            f"| `{r['name']}` | {r['pf']:.3f} | {r['noise_pf']:.3f} | {r['slip_pf']:.3f} "
            f"| {r['drop5_pf']:.3f} | **{r['combo_pf']:.3f}** | {r['mc_dd95']:.2f}% | {r['mc_ruin']:.1f}% |"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    enforce_execution_mode(EXECUTION_MODE_DEFAULT)
    bars_15 = load_common_1h_bars(ALL_15_PAIRS)
    bars_5 = {p: bars_15[p] for p in MAJOR_PAIRS if p in bars_15}
    criteria = AcceptanceCriteria(min_pf=1.15, max_dd_pct=0.15, min_trades=100)

    macro_store = ensure_macro_history_cached(db_path=ROOT / "data" / "macro_backtest.db", period="5y")
    macro_filter = MacroRegimeFilter.from_store(macro_store, config=MACRO_CFG)

    base_cost = CostModel.from_json(ROOT / "data" / "derived" / "cost_profile.json")
    cost_slip = apply_slippage_shock(
        base_cost,
        spread_multiplier=2.5,
        slippage_multiplier=3.0,
        be_neg_slip_rate_override=0.75,
        be_neg_slip_pips_override=1.5,
        seed=42,
    )

    cfg_noise = PerturbConfig(
        name="phase7_price_noise",
        modes=("price_noise",),
        seed=42,
        noise_atr_k=0.4,
    )
    cfg_comb = PerturbConfig(
        name="phase7_combined_worst_case",
        modes=("slippage_shock", "flash_crash_gap", "price_noise", "latency_delay"),
        seed=42,
        spread_multiplier=2.0,
        slippage_multiplier=2.5,
        crash_pips_min=150.0,
        crash_pips_max=350.0,
        crash_count_per_pair=1,
        noise_atr_k=0.4,
        latency_bars=1,
    )
    noise_bars_15 = apply_bar_perturbations(bars_15, cfg_noise, timeframe="1h")
    combo_bars_15 = apply_bar_perturbations(bars_15, cfg_comb, timeframe="1h")
    cost_comb = apply_slippage_shock(
        base_cost,
        spread_multiplier=cfg_comb.spread_multiplier,
        slippage_multiplier=cfg_comb.slippage_multiplier,
        be_neg_slip_rate_override=0.75,
        be_neg_slip_pips_override=1.5,
        seed=42,
    )

    noise_bars_5 = {p: noise_bars_15[p] for p in bars_5}
    combo_bars_5 = {p: combo_bars_15[p] for p in bars_5}

    rows: list[dict] = []
    print("Evaluating P6_D_baseline_5pair ...", flush=True)
    r0 = eval_p6_baseline(bars_5, noise_bars_5, combo_bars_5, base_cost, cost_slip, cost_comb, macro_filter, criteria)
    rows.append(r0)
    print(f"  -> done: tr={r0['trades']} PF={r0['pf']:.3f} combo={r0['combo_pf']:.3f}", flush=True)

    for cfg in HYBRID_PATTERNS:
        print(f"Evaluating {cfg.name} ...", flush=True)
        rx = eval_hybrid_pattern(
            cfg, bars_15, noise_bars_15, combo_bars_15, base_cost, cost_slip, cost_comb, macro_store, macro_filter, criteria
        )
        rows.append(rx)
        print(f"  -> done: tr={rx['trades']} PF={rx['pf']:.3f} combo={rx['combo_pf']:.3f}", flush=True)

    out_md = ROOT / "reports" / "phase7_hybrid_report.md"
    write_report(rows, out_md)

    print("\n=== PHASE 7 HYBRID SUMMARY ===")
    for r in rows:
        status = "PASSED" if r["passed"] else "REJECTED"
        print(
            f"{r['name']:22s} | tr={r['trades']:4d} ({r['weekly_trades']:4.1f}/w, 0F={r['zero_folds']:2d}/{r['total_folds']}, BUY={r['buy_pct']:4.1f}%) "
            f"| PF={r['pf']:.3f} PL={r['pl_jpy']:+10,.0f} DD={r['max_dd_pct']:.2f}% "
            f"| noise={r['noise_pf']:.3f} slip={r['slip_pf']:.3f} drop5={r['drop5_pf']:.3f} combo={r['combo_pf']:.3f} | {status}"
        )
    print(f"Report saved: {out_md}")


if __name__ == "__main__":
    main()
