"""Phase 7.5: 候補 X（4Hトレンド＋キャリー）・候補 Y（1H平均回帰逆張り）・候補 Z（1Hセッション実需特化）
一斉比較バックテスト ＆ 4種ストレステスト＋モンテカルロ検証ランナー。

厳守事項:
- 既存のライブ稼働コード（`engine/src/`, `dashboard/`）および元データ（`data/raw/`, `約定履歴.csv`）は変更しない。
- グリッドサーチは行わず、固定3候補（各候補の「素のルール単体」と「メタML＋Zスコア＋IS選別付き」の計6通り）を比較する。
- デフォルトは `EXECUTION_MODE="FORWARD_PAPER"` を維持し、`LIVE` ロックは維持する。
"""
from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "engine" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from config import PAIRS  # noqa: E402
from research.backtester import AcceptanceCriteria, CostModel  # noqa: E402
from research.data_loader import attach_published_at, resample_ohlcv  # noqa: E402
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
# スプレッド <= 1.0 pips かつ全決済通貨の円換算レート（USDJPY/GBPJPY）が自己完結する 10 ペア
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


def eval_candidate(
    cfg: HybridStrategyConfig,
    timeframe: str,
    bars: dict[str, pd.DataFrame],
    noise_bars: dict[str, pd.DataFrame],
    combo_bars: dict[str, pd.DataFrame],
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
        return bt.run(b_map, timeframe=timeframe, train_days=180, test_days=30, step_days=30, latency_bars=lat)

    res_norm = _run(bars, base_cost, 0)
    res_noise = _run(noise_bars, base_cost, 0)
    res_slip = _run(bars, cost_slip, 0)
    res_combo = _run(combo_bars, cost_comb, 1)

    _, top5_summary = apply_drop_top_wins(res_norm.trades, drop_top_pct=0.05)
    mc = run_monte_carlo_bootstrap(
        [t.pl_jpy for t in res_norm.trades],
        initial_balance=INITIAL_BALANCE,
        iterations=1000,
        block_size=5,
        ruin_drawdown_pct=0.15,
        seed=42,
    )

    passed = (
        res_norm.profit_factor >= 1.15
        and res_norm.max_drawdown_pct <= 15.0
        and res_norm.total_trades >= 100
        and res_noise.profit_factor >= 1.00
        and res_combo.profit_factor >= 1.00
    )

    return {
        "name": cfg.name,
        "tf": timeframe,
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
        "noise_pf": res_noise.profit_factor,
        "slip_pf": res_slip.profit_factor,
        "drop5_pf": round(float(top5_summary["pf"]), 4),
        "combo_pf": res_combo.profit_factor,
        "mc_dd95": round(mc.max_dd_p95_pct, 3),
        "mc_ruin": round(mc.ruin_prob_pct, 2),
        "passed": passed,
    }


def write_report(rows: list[dict], out_path: Path) -> None:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Phase 7.5: 候補 X（4Hトレンド＋キャリー）・Y（1H平均回帰）・Z（1Hセッション特化）一斉比較レポート",
        "",
        f"- **生成日時:** {now_str}",
        "- **実行モード:** `FORWARD_PAPER`（`LIVE` ロック維持）",
        "- **検証条件:** 過去2年超（28 Fold）・ローリングウォークフォワード（180日IS / 30日OOS / Triple-Barrier Purge厳守・実測コスト適用）＋ 4種ストレステスト ＋ モンテカルロ1,000回",
        "",
        "## 1. 通常 OOS ＆ 稼働安定性 比較表",
        "",
        "| 候補パターン | 足種 | ペア数 | OOS取引数 | 週平均 | 0回Fold | BUY比率 | 勝率 | OOS PF | 純損益 (円) | 最大DD | 判定 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        verdict = "**PASSED**" if r["passed"] else "REJECTED"
        lines.append(
            f"| `{r['name']}` | {r['tf']} | {r['pairs']} | {r['trades']} | {r['weekly_trades']:.1f}/週 "
            f"| {r['zero_folds']}/{r['total_folds']} | {r['buy_pct']:.1f}% | {r['win_rate']*100:.1f}% "
            f"| **{r['pf']:.3f}** | {r['pl_jpy']:+,.0f} | {r['max_dd_pct']:.2f}% | {verdict} |"
        )

    lines.extend([
        "",
        "## 2. 4種ストレステスト ＆ モンテカルロ（1,000回）耐性比較",
        "",
        "| 候補パターン | 通常 PF | `price_noise` PF | `slippage_shock` PF | `drop_top_5%` PF | `combined_worst` PF | MC 95% DD | 破産確率 |",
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
    bars_1h_15 = load_common_1h_bars(ALL_15_PAIRS)
    bars_1h_low = {p: bars_1h_15[p] for p in LOW_SPREAD_PAIRS if p in bars_1h_15}
    bars_4h_15 = {p: resample_ohlcv(df, "4h") for p, df in bars_1h_15.items()}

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
    cfg_noise = PerturbConfig(name="p75_noise", modes=("price_noise",), seed=42, noise_atr_k=0.4)
    cfg_comb = PerturbConfig(
        name="p75_combo",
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

    # 1H / 4H 改ざんバー準備
    noise_1h_low = apply_bar_perturbations(bars_1h_low, cfg_noise, timeframe="1h")
    combo_1h_low = apply_bar_perturbations(bars_1h_low, cfg_comb, timeframe="1h")
    noise_4h_15 = apply_bar_perturbations(bars_4h_15, cfg_noise, timeframe="4h")
    combo_4h_15 = apply_bar_perturbations(bars_4h_15, cfg_comb, timeframe="4h")

    specs = [
        # 候補 X: 4H トレンド＋キャリー（15ペア）
        (
            HybridStrategyConfig(
                name="X1_4H_trend_carry_raw",
                primary_mode="trend_carry_4h",
                sl_atr=2.5, tp_atr=4.5, max_hold_bars=42, max_positions=6, max_spread_atr_ratio=0.15,
                use_meta_labeling=False, use_is_pair_selector=False,
            ),
            "4h", bars_4h_15, noise_4h_15, combo_4h_15,
        ),
        (
            HybridStrategyConfig(
                name="X2_4H_trend_carry_meta_is",
                primary_mode="trend_carry_4h",
                sl_atr=2.5, tp_atr=4.5, max_hold_bars=42, max_positions=6, max_spread_atr_ratio=0.15,
                use_meta_labeling=True, z_score_threshold=0.0, min_meta_samples=60,
                use_is_pair_selector=True, is_min_pf=1.00, is_min_trades=8, is_max_excluded=4, is_min_active=5,
            ),
            "4h", bars_4h_15, noise_4h_15, combo_4h_15,
        ),
        # 候補 Y: 1H 平均回帰逆張り（低スプレッド11ペア）
        (
            HybridStrategyConfig(
                name="Y1_1H_mean_rev_raw",
                primary_mode="mean_reversion_1h",
                sl_atr=2.2, tp_atr=2.4, max_hold_bars=24, max_positions=6, max_spread_atr_ratio=0.18,
                use_meta_labeling=False, use_is_pair_selector=False,
            ),
            "1h", bars_1h_low, noise_1h_low, combo_1h_low,
        ),
        (
            HybridStrategyConfig(
                name="Y2_1H_mean_rev_meta_is",
                primary_mode="mean_reversion_1h",
                sl_atr=2.2, tp_atr=2.4, max_hold_bars=24, max_positions=6, max_spread_atr_ratio=0.18,
                use_meta_labeling=True, z_score_threshold=0.0, min_meta_samples=60,
                use_is_pair_selector=True, is_min_pf=1.00, is_min_trades=8, is_max_excluded=3, is_min_active=4,
            ),
            "1h", bars_1h_low, noise_1h_low, combo_1h_low,
        ),
        # 候補 Z: 1H セッション実需特化（低スプレッド11ペア）
        (
            HybridStrategyConfig(
                name="Z1_1H_session_flow_raw",
                primary_mode="session_flow_1h",
                sl_atr=2.5, tp_atr=3.5, max_hold_bars=18, max_positions=6, max_spread_atr_ratio=0.18,
                use_meta_labeling=False, use_is_pair_selector=False,
            ),
            "1h", bars_1h_low, noise_1h_low, combo_1h_low,
        ),
        (
            HybridStrategyConfig(
                name="Z2_1H_session_flow_meta_is",
                primary_mode="session_flow_1h",
                sl_atr=2.5, tp_atr=3.5, max_hold_bars=18, max_positions=6, max_spread_atr_ratio=0.18,
                use_meta_labeling=True, z_score_threshold=0.0, min_meta_samples=60,
                use_is_pair_selector=True, is_min_pf=1.00, is_min_trades=8, is_max_excluded=3, is_min_active=4,
            ),
            "1h", bars_1h_low, noise_1h_low, combo_1h_low,
        ),
    ]

    rows: list[dict] = []
    for cfg, tf, b_norm, b_noise, b_combo in specs:
        print(f"Evaluating {cfg.name} ({tf}, {len(b_norm)} pairs) ...", flush=True)
        r = eval_candidate(
            cfg, tf, b_norm, b_noise, b_combo, base_cost, cost_slip, cost_comb, macro_store, macro_filter, criteria
        )
        rows.append(r)
        st = "PASSED" if r["passed"] else "REJECTED"
        print(
            f"  -> tr={r['trades']:4d} ({r['weekly_trades']:4.1f}/w, 0F={r['zero_folds']:2d}/{r['total_folds']}, BUY={r['buy_pct']:4.1f}%) "
            f"| PF={r['pf']:.3f} PL={r['pl_jpy']:+10,.0f} DD={r['max_dd_pct']:.2f}% "
            f"| noise={r['noise_pf']:.3f} slip={r['slip_pf']:.3f} drop5={r['drop5_pf']:.3f} combo={r['combo_pf']:.3f} | {st}",
            flush=True,
        )

    out_md = ROOT / "reports" / "phase7_xyz_report.md"
    write_report(rows, out_md)
    print(f"\nReport saved: {out_md}", flush=True)


if __name__ == "__main__":
    main()
