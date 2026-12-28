"""Phase 7.6: Z2 セッション別分解 ＋ 改良 Y2（平均回帰）＋ Y2/Z2 複合ポートフォリオ検証ランナー。

厳守事項:
- グリッドサーチ・総当たり最適化は一切禁止。固定の少数候補のみ比較する。
- 実行モードは `FORWARD_PAPER` 固定（`LIVE` ロック維持）。
- 既存ライブ稼働コードおよび元データ（`data/raw/`）は変更しない。
"""
from __future__ import annotations

import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "engine" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from research.backtester import AcceptanceCriteria, CostModel  # noqa: E402
from research.data_loader import attach_published_at  # noqa: E402
from research.macro_regime_filter import (  # noqa: E402
    MacroRegimeConfig,
    MacroRegimeFilter,
    ensure_macro_history_cached,
)
from research.phase7_hybrid import (  # noqa: E402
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
LOW_SPREAD_PAIRS: tuple[str, ...] = (
    "USDJPY", "EURUSD", "EURJPY", "AUDUSD", "AUDJPY",
    "GBPUSD", "EURGBP", "GBPJPY", "NZDJPY", "NZDUSD",
)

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


def load_common_1h_bars(pairs: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    raw: dict[str, pd.DataFrame] = {}
    for p in pairs:
        fp = ROOT / "data" / "raw" / f"{p}_1h.parquet"
        if fp.exists():
            raw[p] = attach_published_at(pd.read_parquet(fp), "1h")
    common_start = max(df.index.min() for df in raw.values())
    common_end = min(df.index.max() for df in raw.values())
    return {p: df[(df.index >= common_start) & (df.index <= common_end)].copy() for p, df in raw.items()}


def eval_cfg(
    cfg: HybridStrategyConfig,
    bars: dict[str, pd.DataFrame],
    noise_bars: dict[str, pd.DataFrame],
    combo_bars: dict[str, pd.DataFrame],
    base_cost: CostModel,
    cost_slip: CostModel,
    cost_comb: CostModel,
    macro_store,
    macro_filter: MacroRegimeFilter,
    criteria: AcceptanceCriteria,
    run_stress: bool = True,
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

    res_norm = _run(bars, base_cost, 0)
    _, top5_summary = apply_drop_top_wins(res_norm.trades, drop_top_pct=0.05)
    mc = run_monte_carlo_bootstrap(
        [t.pl_jpy for t in res_norm.trades],
        initial_balance=INITIAL_BALANCE,
        iterations=1000,
        block_size=5,
        ruin_drawdown_pct=0.15,
        seed=42,
    )

    if run_stress:
        res_noise = _run(noise_bars, base_cost, 0)
        res_slip = _run(bars, cost_slip, 0)
        res_combo = _run(combo_bars, cost_comb, 1)
        noise_pf = res_noise.profit_factor
        slip_pf = res_slip.profit_factor
        combo_pf = res_combo.profit_factor
    else:
        noise_pf = slip_pf = combo_pf = 0.0

    passed = (
        res_norm.profit_factor >= 1.15
        and res_norm.max_drawdown_pct <= 15.0
        and res_norm.total_trades >= 100
        and (noise_pf >= 1.00 if run_stress else True)
        and (combo_pf >= 1.00 if run_stress else True)
    )
    return {
        "cfg": cfg,
        "name": cfg.name,
        "pairs": len(bars),
        "trades": res_norm.total_trades,
        "weekly_trades": res_norm.avg_weekly_trades,
        "zero_folds": res_norm.zero_trade_folds,
        "total_folds": len(res_norm.folds),
        "buy_pct": res_norm.buy_ratio_pct,
        "win_rate": res_norm.win_rate,
        "pf": res_norm.profit_factor,
        "pl_jpy": res_norm.total_pl_jpy,
        "max_dd_pct": res_norm.max_drawdown_pct,
        "noise_pf": noise_pf,
        "slip_pf": slip_pf,
        "drop5_pf": round(float(top5_summary["pf"]), 4),
        "combo_pf": combo_pf,
        "mc_dd95": round(mc.max_dd_p95_pct, 3),
        "mc_ruin": round(mc.ruin_prob_pct, 2),
        "passed": passed,
    }


def main() -> None:
    enforce_execution_mode(EXECUTION_MODE_DEFAULT)
    bars = load_common_1h_bars(LOW_SPREAD_PAIRS)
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
    cfg_noise = PerturbConfig(name="p76_noise", modes=("price_noise",), seed=42, noise_atr_k=0.4)
    cfg_comb = PerturbConfig(
        name="p76_combo",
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
    cost_comb = apply_slippage_shock(
        base_cost,
        spread_multiplier=cfg_comb.spread_multiplier,
        slippage_multiplier=cfg_comb.slippage_multiplier,
        be_neg_slip_rate_override=0.75,
        be_neg_slip_pips_override=1.5,
        seed=42,
    )
    noise_bars = apply_bar_perturbations(bars, cfg_noise, timeframe="1h")
    combo_bars = apply_bar_perturbations(bars, cfg_comb, timeframe="1h")

    # 1) Z2 の 3 セッション窓個別分解（OOS スクリーニング）
    print("=== STEP A: Z2 SESSION WINDOW BREAKDOWN ===", flush=True)
    session_results: list[dict] = []
    for win_name in ("tokyo", "london", "ny"):
        cfg = HybridStrategyConfig(
            name=f"Z_{win_name}_meta_is",
            primary_mode="session_flow_1h",
            session_windows=(win_name,),
            sl_atr=2.5, tp_atr=3.5, max_hold_bars=18, max_positions=6, max_spread_atr_ratio=0.18,
            use_meta_labeling=True, z_score_threshold=0.0, min_meta_samples=60,
            use_is_pair_selector=True, is_min_pf=1.00, is_min_trades=8, is_max_excluded=3, is_min_active=4,
        )
        r = eval_cfg(cfg, bars, noise_bars, combo_bars, base_cost, cost_slip, cost_comb, macro_store, macro_filter, criteria, run_stress=False)
        session_results.append(r)
        print(
            f"  {r['name']:22s} | tr={r['trades']:4d} ({r['weekly_trades']:4.1f}/w, 0F={r['zero_folds']:2d}/{r['total_folds']}, BUY={r['buy_pct']:4.1f}%) "
            f"| PF={r['pf']:.3f} PL={r['pl_jpy']:+10,.0f} DD={r['max_dd_pct']:.2f}%",
            flush=True,
        )

    winning_windows = tuple(r["cfg"].session_windows[0] for r in session_results if r["pf"] >= 1.00)
    if not winning_windows:
        best_win = max(session_results, key=lambda x: x["pf"])
        winning_windows = best_win["cfg"].session_windows
    print(f"  -> Selected session windows (PF>=1.0 or best): {winning_windows}", flush=True)

    # 2) 本命 3 パターンのフル検証（通常 OOS + 4種ストレス + MC1,000回）
    print("\n=== STEP B & C: IMPROVED Y2, WINNING Z2, AND Y2+Z2 PORTFOLIO ===", flush=True)
    main_cfgs = [
        HybridStrategyConfig(
            name="Y2_tuned_mr_meta_is",
            primary_mode="mean_reversion_1h",
            mr_bb_z=1.8, mr_rsi_low=35.0, mr_rsi_high=65.0, mr_adx_max=32.0,
            sl_atr=2.6, tp_atr=2.8, max_hold_bars=28, max_positions=6, max_spread_atr_ratio=0.18,
            use_meta_labeling=True, z_score_threshold=0.0, min_meta_samples=60,
            use_is_pair_selector=True, is_min_pf=1.00, is_min_trades=8, is_max_excluded=3, is_min_active=4,
        ),
        HybridStrategyConfig(
            name="Z2_win_session_meta_is",
            primary_mode="session_flow_1h",
            session_windows=winning_windows,
            sl_atr=2.5, tp_atr=3.5, max_hold_bars=18, max_positions=6, max_spread_atr_ratio=0.18,
            use_meta_labeling=True, z_score_threshold=0.0, min_meta_samples=60,
            use_is_pair_selector=True, is_min_pf=1.00, is_min_trades=8, is_max_excluded=3, is_min_active=4,
        ),
        HybridStrategyConfig(
            name="YZ_portfolio_meta_is",
            primary_mode="yz_portfolio_1h",
            mr_bb_z=1.8, mr_rsi_low=35.0, mr_rsi_high=65.0, mr_adx_max=32.0,
            session_windows=winning_windows,
            sl_atr=2.6, tp_atr=3.2, max_hold_bars=24, max_positions=6, max_spread_atr_ratio=0.18,
            use_meta_labeling=True, z_score_threshold=0.0, min_meta_samples=60,
            use_is_pair_selector=True, is_min_pf=1.00, is_min_trades=8, is_max_excluded=3, is_min_active=4,
        ),
    ]

    main_results: list[dict] = []
    for cfg in main_cfgs:
        print(f"Evaluating {cfg.name} (full stress) ...", flush=True)
        r = eval_cfg(cfg, bars, noise_bars, combo_bars, base_cost, cost_slip, cost_comb, macro_store, macro_filter, criteria, run_stress=True)
        main_results.append(r)
        st = "PASSED" if r["passed"] else "REJECTED"
        print(
            f"  -> tr={r['trades']:4d} ({r['weekly_trades']:4.1f}/w, 0F={r['zero_folds']:2d}/{r['total_folds']}, BUY={r['buy_pct']:4.1f}%) "
            f"| PF={r['pf']:.3f} PL={r['pl_jpy']:+10,.0f} DD={r['max_dd_pct']:.2f}% "
            f"| noise={r['noise_pf']:.3f} slip={r['slip_pf']:.3f} drop5={r['drop5_pf']:.3f} combo={r['combo_pf']:.3f} | {st}",
            flush=True,
        )

    # レポート保存
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Phase 7.6: Z2 セッション別分解 ＆ 改良 Y2 ＆ Y2+Z2 複合ポートフォリオ検証レポート",
        "",
        f"- **生成日時:** {now_str}",
        "- **実行モード:** `FORWARD_PAPER`（`LIVE` ロック維持）",
        f"- **採用セッション窓（Step A 分解結果）:** `{list(winning_windows)}`",
        "",
        "## 1. Step A: Z2 セッション窓別 OOS 分解（低スプレッド10ペア・28 Fold）",
        "",
        "| 窓 | OOS取引数 | 週平均 | 0回Fold | BUY比率 | 勝率 | OOS PF | 純損益 (円) | 最大DD |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in session_results:
        lines.append(
            f"| `{r['name']}` | {r['trades']} | {r['weekly_trades']:.1f}/週 | {r['zero_folds']}/{r['total_folds']} "
            f"| {r['buy_pct']:.1f}% | {r['win_rate']*100:.1f}% | **{r['pf']:.3f}** | {r['pl_jpy']:+,.0f} | {r['max_dd_pct']:.2f}% |"
        )

    lines.extend([
        "",
        "## 2. Step B & C: 本命 3 パターン フル検証（通常 OOS ＋ 4種ストレス ＋ MC1,000回）",
        "",
        "| パターン | OOS取引数 | 週平均 | 0回Fold | BUY比率 | OOS PF | 純損益 (円) | 最大DD | `noise` | `slip` | `drop5%` | `combo` | MC95 DD | 判定 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for r in main_results:
        st = "**PASSED**" if r["passed"] else "REJECTED"
        lines.append(
            f"| `{r['name']}` | {r['trades']} | {r['weekly_trades']:.1f}/週 | {r['zero_folds']}/{r['total_folds']} "
            f"| {r['buy_pct']:.1f}% | **{r['pf']:.3f}** | {r['pl_jpy']:+,.0f} | {r['max_dd_pct']:.2f}% "
            f"| {r['noise_pf']:.3f} | {r['slip_pf']:.3f} | {r['drop5_pf']:.3f} | **{r['combo_pf']:.3f}** | {r['mc_dd95']:.2f}% | {st} |"
        )

    out_md = ROOT / "reports" / "phase7_yz_portfolio_report.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 最良候補を configs/phase7_candidate.yaml へ保存
    best = max(main_results, key=lambda x: (1 if x["passed"] else 0, x["pf"], x["combo_pf"]))
    cand_dict = {
        "generated_at_utc": now_str,
        "execution_mode": "FORWARD_PAPER",
        "live_execution_locked": True,
        "selection_status": "PASSED_CANDIDATE" if best["passed"] else "BEST_NON_PASSED_CANDIDATE",
        "selected_pattern": best["name"],
        "timeframe": "1h",
        "pairs": list(LOW_SPREAD_PAIRS),
        "oos_and_stress_metrics": {
            "normal_trades": best["trades"],
            "weekly_trades": best["weekly_trades"],
            "zero_folds": best["zero_folds"],
            "total_folds": best["total_folds"],
            "buy_pct": best["buy_pct"],
            "normal_win_rate": best["win_rate"],
            "normal_pf": best["pf"],
            "normal_pl_jpy": best["pl_jpy"],
            "normal_max_dd_pct": best["max_dd_pct"],
            "price_noise_pf": best["noise_pf"],
            "slippage_shock_pf": best["slip_pf"],
            "drop_top5_pf": best["drop5_pf"],
            "combined_worst_case_pf": best["combo_pf"],
            "mc_dd_p95_pct": best["mc_dd95"],
            "mc_ruin_prob_pct": best["mc_ruin"],
        },
        "hybrid_config": {
            **asdict(best["cfg"]),
            "session_windows": list(best["cfg"].session_windows),
        },
        "risk_guard": {
            "enabled": True,
            "tier1": asdict(ADVERSE_TIER1),
        },
        "macro_regime_filter": {
            "enabled": True,
            "config": asdict(MACRO_CFG),
        },
    }
    cand_path = ROOT / "configs" / "phase7_candidate.yaml"
    cand_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cand_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cand_dict, fh, allow_unicode=True, sort_keys=False)

    print(f"\nReport saved: {out_md}", flush=True)
    print(f"Best candidate ({best['name']}, passed={best['passed']}) saved: {cand_path}", flush=True)


if __name__ == "__main__":
    main()
