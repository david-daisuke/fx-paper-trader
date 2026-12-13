"""Phase 6: 方向考慮CB (`ADVERSE_ONLY`) × マクロレジーム連動 × IS内動的ペア選別 アブレーション検証ランナー。

厳守事項:
- グリッドサーチ・総当たり最適化・事後的な通貨ペア固定除外は一切禁止。
- `V0_baseline`（Phase 5基準値）を対照軸とし、固定 4 パターン（`P6_A`〜`P6_D`）のみを同一条件で比較する。
- デフォルトは `EXECUTION_MODE="FORWARD_PAPER"` を維持し、`LIVE` ロックは維持する。
- 元データ（`data/raw/`, `約定履歴.csv`）および既存本番コード（`engine/src/`）は一切変更しない。
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from macro_feed.store import MacroStore  # noqa: E402
from research.backtester import AcceptanceCriteria, CostModel, StrategySpec  # noqa: E402
from research.data_loader import MAJOR_PAIRS, HistoricalDataLoader  # noqa: E402
from research.guarded_backtester import (  # noqa: E402
    GuardedWalkForwardBacktester,
    GuardedWFResult,
    WickProtectionConfig,
)
from research.is_pair_selector import ISPairSelectorConfig  # noqa: E402
from research.macro_regime_filter import (  # noqa: E402
    MacroRegimeConfig,
    MacroRegimeFilter,
    ensure_macro_history_cached,
)
from risk_guard.schemas import EXECUTION_MODE_DEFAULT, enforce_execution_mode  # noqa: E402
from risk_guard.tier1_guard import Tier1Config  # noqa: E402
from stress_test.perturber import (  # noqa: E402
    MonteCarloSummary,
    PerturbConfig,
    apply_bar_perturbations,
    apply_drop_top_wins,
    apply_slippage_shock,
    run_monte_carlo_bootstrap,
)
from stress_test.runner import save_perturbed_bars  # noqa: E402

# Phase 5 `V2_wick_guard`（無方向CB）における <+1.0 ATR 強制決済件数（誤爆削減の比較基準）
PHASE5_V2_OMNI_FORCED_CLOSES = 198

BASE_SWING_1H_SPEC = StrategySpec(
    name="LGBM_SWING_1H",
    model_type="lgbm",
    horizon=6,
    score_threshold=0.57,
    min_ev=0.18,
    max_spread_atr_ratio=0.18,
    tp_atr=3.5,
    sl_atr=2.0,
    be_trigger_atr=1.5,
    trail_atr=1.8,
    max_hold_bars=36,
    max_positions=5,
)

WICK_CFG_P6 = WickProtectionConfig(
    sl_buffer_mult=1.25,
    min_sl_atr=2.5,
    disable_early_be=True,
    trail_atr_override=0.0,
)

ADVERSE_SMART_TIER1 = Tier1Config(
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

FIXED_MACRO_CFG = MacroRegimeConfig(
    vix_max_close=25.0,
    vix_max_pct_change_1d=15.0,
    yield_spread_lookback_days=5,
    yield_spread_plunge_threshold=-0.25,
    fail_closed_on_missing_vix=True,
)

FIXED_IS_SELECTOR_CFG = ISPairSelectorConfig(
    min_is_pf=1.00,
    min_is_trades=15,
    max_excluded_pairs=2,
    min_active_pairs=1,
)


@dataclass(frozen=True)
class Phase6PatternDef:
    """Phase 6 比較パターン定義（V0 基準 ＋ P6_A〜P6_D の固定4パターン）。"""

    name: str
    description: str
    wick_cfg: WickProtectionConfig
    guard_enabled: bool
    use_macro_regime: bool
    use_is_pair_selector: bool


PHASE6_PATTERNS: tuple[Phase6PatternDef, ...] = (
    Phase6PatternDef(
        name="V0_baseline",
        description="Phase 5 基準: 現行 LGBM_SWING_1H（防御なし・現行 SL 2.0A / 早期BE 1.5A）",
        wick_cfg=WickProtectionConfig(),
        guard_enabled=False,
        use_macro_regime=False,
        use_is_pair_selector=False,
    ),
    Phase6PatternDef(
        name="P6_A_wick_only",
        description="ヒゲ耐性単体（SL 2.5A ＋ 早期0バッファBE無効化、CBなし対照群）",
        wick_cfg=WICK_CFG_P6,
        guard_enabled=False,
        use_macro_regime=False,
        use_is_pair_selector=False,
    ),
    Phase6PatternDef(
        name="P6_B_wick_adverse_cb",
        description="P6_A ＋ 方向考慮 Tier 1 防御（ADVERSE_ONLY CB ＋ SMART_ESCAPE）",
        wick_cfg=WICK_CFG_P6,
        guard_enabled=True,
        use_macro_regime=False,
        use_is_pair_selector=False,
    ),
    Phase6PatternDef(
        name="P6_C_macro_regime",
        description="P6_B ＋ マクロレジームフィルター（VIX>=25/+15%遮断・日米金利差5日急落ロング抑制）",
        wick_cfg=WICK_CFG_P6,
        guard_enabled=True,
        use_macro_regime=True,
        use_is_pair_selector=False,
    ),
    Phase6PatternDef(
        name="P6_D_is_pair_filter",
        description="P6_C ＋ Fold別 In-Sample 動的通貨ペア選別（IS PF<1.0 & 取引>=15 を最大2ペア除外）",
        wick_cfg=WICK_CFG_P6,
        guard_enabled=True,
        use_macro_regime=True,
        use_is_pair_selector=True,
    ),
)


@dataclass
class Phase6Outcome:
    """単一パターンの通常OOS・4種ストレス・モンテカルロ・厳格合否判定。"""

    pattern: Phase6PatternDef
    normal: GuardedWFResult
    price_noise_pf: float
    price_noise_pl_jpy: float
    slippage_shock_pf: float
    slippage_shock_pl_jpy: float
    drop_top5_pf: float
    drop_top5_pl_jpy: float
    combined_worst_pf: float
    combined_worst_pl_jpy: float
    combined_worst_dd_pct: float
    mc: MonteCarloSummary
    status: str  # "PASSED" | "REJECTED"
    reasons: list[str]


def _display_path(path: Path) -> str:
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def _build_phase6_svg(outcomes: list[Phase6Outcome]) -> str:
    """V0〜P6_D の通常OOS PF・`price_noise` PF・`combined_worst_case` PF 比較 SVG グラフ。"""
    width = 760
    row_h = 64
    left_pad = 190
    right_pad = 115
    top_pad = 46
    height = top_pad + len(outcomes) * row_h + 26
    max_pf = max(
        [max(o.normal.profit_factor, o.price_noise_pf, o.combined_worst_pf, 1.30) for o in outcomes]
        + [1.30]
    )
    bar_max_w = width - left_pad - right_pad

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="8"/>',
        '<text x="16" y="24" fill="#e2e8f0" font-size="13" font-family="sans-serif" font-weight="bold">'
        'Phase 6 Ablation (V0 vs P6_A-P6_D): Normal OOS PF / Price-Noise PF / Combined-Worst PF</text>',
    ]
    ref_115 = left_pad + (1.15 / max_pf) * bar_max_w
    ref_100 = left_pad + (1.00 / max_pf) * bar_max_w
    svg.append(
        f'<line x1="{ref_100:.1f}" y1="{top_pad - 10}" x2="{ref_100:.1f}" y2="{height - 14}" '
        'stroke="#64748b" stroke-dasharray="3,3" stroke-width="1"/>'
    )
    svg.append(
        f'<line x1="{ref_115:.1f}" y1="{top_pad - 10}" x2="{ref_115:.1f}" y2="{height - 14}" '
        'stroke="#22c55e" stroke-dasharray="4,3" stroke-width="1.3"/>'
    )
    svg.append(
        f'<text x="{ref_115 - 22:.1f}" y="{top_pad - 12}" fill="#4ade80" font-size="10" font-family="monospace">1.15</text>'
    )
    for idx, o in enumerate(outcomes):
        y = top_pad + idx * row_h
        w_n = max(2.0, (max(o.normal.profit_factor, 0.0) / max_pf) * bar_max_w)
        w_p = max(2.0, (max(o.price_noise_pf, 0.0) / max_pf) * bar_max_w)
        w_c = max(2.0, (max(o.combined_worst_pf, 0.0) / max_pf) * bar_max_w)
        c_norm = "#22c55e" if o.status == "PASSED" else "#38bdf8"
        svg.append(
            f'<text x="14" y="{y + 26}" fill="#f1f5f9" font-size="11" font-family="monospace">{o.pattern.name}</text>'
        )
        svg.append(f'<rect x="{left_pad}" y="{y + 3}" width="{w_n:.1f}" height="13" fill="{c_norm}" rx="2"/>')
        svg.append(
            f'<text x="{left_pad + w_n + 6:.1f}" y="{y + 13}" fill="#e2e8f0" font-size="10" font-family="monospace">'
            f'OOS {o.normal.profit_factor:.3f}</text>'
        )
        svg.append(f'<rect x="{left_pad}" y="{y + 19}" width="{w_p:.1f}" height="13" fill="#f59e0b" rx="2"/>')
        svg.append(
            f'<text x="{left_pad + w_p + 6:.1f}" y="{y + 29}" fill="#fde68a" font-size="10" font-family="monospace">'
            f'Noise {o.price_noise_pf:.3f}</text>'
        )
        svg.append(f'<rect x="{left_pad}" y="{y + 35}" width="{w_c:.1f}" height="13" fill="#a78bfa" rx="2"/>')
        svg.append(
            f'<text x="{left_pad + w_c + 6:.1f}" y="{y + 45}" fill="#ddd6fe" font-size="10" font-family="monospace">'
            f'Comb {o.combined_worst_pf:.3f}</text>'
        )
    svg.append("</svg>")
    return "\n".join(svg)


def select_best_phase6_candidate(
    outcomes: list[Phase6Outcome],
) -> tuple[Phase6Outcome, bool]:
    """`P6_A`〜`P6_D` の中から厳格基準 `PASSED` 最良（なければ総合PF最良）を選出する。"""
    p6_only = [o for o in outcomes if o.pattern.name.startswith("P6_")] or outcomes
    passed = [o for o in p6_only if o.status == "PASSED"]
    if passed:
        best = max(
            passed,
            key=lambda o: (o.normal.profit_factor, o.combined_worst_pf, o.price_noise_pf, -o.normal.max_drawdown_pct),
        )
        return best, True
    fallback = max(
        p6_only,
        key=lambda o: (
            o.normal.profit_factor + 0.5 * (o.price_noise_pf + o.combined_worst_pf),
            -o.normal.max_drawdown_pct,
        ),
    )
    return fallback, False


def write_phase6_candidate_yaml(
    best: Phase6Outcome,
    has_passed: bool,
    execution_mode: str = EXECUTION_MODE_DEFAULT,
    output_path: str | Path | None = None,
) -> Path:
    """最良パターン設定を `configs/phase6_candidate.yaml` に出力する（`FORWARD_PAPER` 固定・`LIVE` ロック維持）。"""
    mode_checked = enforce_execution_mode(execution_mode)
    out_path = Path(output_path) if output_path else (ROOT / "configs" / "phase6_candidate.yaml")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "execution_mode": mode_checked,
        "live_execution_locked": True,
        "selection_status": "PASSED_CANDIDATE" if has_passed else "NO_PATTERN_PASSED_STRICT_GATE",
        "selected_pattern": best.pattern.name,
        "pattern_description": best.pattern.description,
        "timeframe": "1h",
        "pairs": list(MAJOR_PAIRS),
        "oos_and_stress_metrics": {
            "normal_trades": best.normal.total_trades,
            "normal_win_rate": round(best.normal.win_rate, 4),
            "normal_pf": round(best.normal.profit_factor, 4),
            "normal_pl_jpy": round(best.normal.total_pl_jpy, 1),
            "normal_max_dd_pct": round(best.normal.max_drawdown_pct * 100.0, 3),
            "price_noise_pf": round(best.price_noise_pf, 4),
            "slippage_shock_pf": round(best.slippage_shock_pf, 4),
            "drop_top5_pf": round(best.drop_top5_pf, 4),
            "combined_worst_case_pf": round(best.combined_worst_pf, 4),
            "mc_dd_p95_pct": round(best.mc.max_dd_p95_pct, 3),
            "mc_ruin_prob_pct": round(best.mc.ruin_prob_pct, 3),
        },
        "strategy_spec": asdict(BASE_SWING_1H_SPEC),
        "wick_protection": best.pattern.wick_cfg.to_dict(),
        "risk_guard": {
            "enabled": best.pattern.guard_enabled,
            "tier1": asdict(ADVERSE_SMART_TIER1),
        },
        "macro_regime_filter": {
            "enabled": best.pattern.use_macro_regime,
            "config": FIXED_MACRO_CFG.to_dict(),
        },
        "is_pair_selector": {
            "enabled": best.pattern.use_is_pair_selector,
            "config": FIXED_IS_SELECTOR_CFG.to_dict(),
        },
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, allow_unicode=True, sort_keys=False)
    return out_path


def write_phase6_report(
    outcomes: list[Phase6Outcome],
    best: Phase6Outcome,
    has_passed: bool,
    candidate_yaml_path: Path,
    criteria: AcceptanceCriteria,
    output_path: str | Path | None = None,
) -> Path:
    """`reports/phase6_ablation_report.md` に比較表・誤爆削減件数・Fold別除外ペア推移を出力する。"""
    out_path = Path(output_path) if output_path else (ROOT / "reports" / "phase6_ablation_report.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines: list[str] = [
        "# Phase 6: 方向考慮サーキットブレーカー改修 × マクロレジーム連動 × IS内動的ペア選別 検証レポート",
        "",
        f"- **生成日時:** {now_str}",
        f"- **実行モード:** `{EXECUTION_MODE_DEFAULT}`（実弾発注 `LIVE` はハードロック維持）",
        "- **過学習防止方針:** グリッドサーチ・事後ペア固定除外は一切行わず、事前固定した 4 パターン（`P6_A`〜`P6_D`）を `V0_baseline` と同一 14 Fold ウォークフォワード（IS 180日 / OOS 60日）＋実測コストで比較。",
        f"- **厳格合格基準:** 通常 OOS `PF >= {criteria.min_pf:.2f}` / `最大DD <= {criteria.max_dd_pct * 100:.1f}%` / `取引数 >= {criteria.min_trades}` **かつ** `price_noise PF >= 1.00` **かつ** `combined_worst_case PF >= 1.00`。",
        "",
        "## 1. 全パターン（V0 〜 P6_D）通常 OOS ＆ ストレス耐性 一括比較表",
        "",
        "| パターン | 取引数 | 勝率 | 通常OOS PF | 通常純損益(円) | 最大DD | `price_noise` PF | `slippage_shock` PF | `drop_top_5%` PF | `combined_worst` PF (損益) | MC DD95% / 破産率 | 判定 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for o in outcomes:
        badge = "**PASSED**" if o.status == "PASSED" else "**REJECTED**"
        lines.append(
            f"| `{o.pattern.name}` | {o.normal.total_trades} | {o.normal.win_rate * 100:.1f}% | "
            f"**{o.normal.profit_factor:.3f}** | {o.normal.total_pl_jpy:+,.0f} | "
            f"{o.normal.max_drawdown_pct * 100:.2f}% | "
            f"**{o.price_noise_pf:.3f}** | {o.slippage_shock_pf:.3f} | {o.drop_top5_pf:.3f} | "
            f"**{o.combined_worst_pf:.3f}** ({o.combined_worst_pl_jpy:+,.0f}円) | "
            f"{o.mc.max_dd_p95_pct:.2f}% / {o.mc.ruin_prob_pct:.1f}% | {badge} |"
        )

    lines.extend([
        "",
        "## 2. 通常 OOS PF / `price_noise` PF / `combined_worst_case` PF 比較グラフ",
        "",
        _build_phase6_svg(outcomes),
        "",
        "## 3. 順行ブレイク誤爆決済の削減効果（Phase 5 無方向CB `198件` との比較）",
        "",
        "| パターン | 逃避シグナル発火 | SMART強制決済(<1A) | Phase 5 (`198件`) からの削減数 | 順行ブレイク保護継続 (`HOLD`) | 利益ロック(`>=1A`) | マクロ遮断エントリー数 | 判定理由 |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
        f"| `(参考) Phase5 V2_wick_guard` | 244 | 198 | 基準 (0) | 0 | 29 | 0 | 無方向 3.2x ATR CB により順行初動も強制決済 |",
    ])

    for o in outcomes:
        reduction = PHASE5_V2_OMNI_FORCED_CLOSES - o.normal.smart_closed_count
        red_str = f"**-{reduction}件 ({o.normal.smart_closed_count}件)**" if o.pattern.guard_enabled else "-"
        reason_s = "全基準クリア" if not o.reasons else " / ".join(o.reasons)
        lines.append(
            f"| `{o.pattern.name}` | {o.normal.escape_signal_count} | {o.normal.smart_closed_count} | "
            f"{red_str} | {o.normal.favorable_breakout_held_count} | "
            f"{o.normal.smart_tightened_count} | {o.normal.macro_blocked_entries} | {reason_s} |"
        )

    # P6_D の Fold 別除外ペア推移テーブル
    p6d = next((o for o in outcomes if o.pattern.use_is_pair_selector), None)
    if p6d is not None and p6d.normal.fold_pair_selections:
        lines.extend([
            "",
            "## 4. Fold別 In-Sample 動的通貨ペア選別の推移（`P6_D_is_pair_filter`、OOS情報ゼロ）",
            "",
            "| Fold | IS 評価期間 (UTC) | IS 内訳 (`pair: PF / 取引数`) | 自動除外ペア (`PF<1.0, n>=15`) | OOS 稼働ペア |",
            "|---:|---|---|---|---|",
        ])
        for sel in p6d.normal.fold_pair_selections:
            stats_s = ", ".join(
                f"{p}:{st['pf']:.2f}({st['trades']})" for p, st in sorted(sel.pair_is_stats.items())
            )
            excl_s = ", ".join(f"`{p}`" for p in sel.excluded_pairs) if sel.excluded_pairs else "なし"
            act_s = ", ".join(f"`{p}`" for p in sel.active_pairs)
            lines.append(
                f"| {sel.fold_id} | {sel.is_start[:10]}〜{sel.is_end[:10]} | {stats_s} | {excl_s} | {act_s} |"
            )

    lines.extend([
        "",
        "## 5. 最終採用判定と候補設定ファイル",
        "",
    ])
    if has_passed:
        lines.extend([
            f"- **採用候補:** **`{best.pattern.name}`（`PASSED`）**",
            f"  - 通常 OOS `PF = {best.normal.profit_factor:.3f}`（`>= 1.15`）、純損益 `{best.normal.total_pl_jpy:+,.0f} 円`、最大DD `{best.normal.max_drawdown_pct * 100:.2f}%`（取引数 `{best.normal.total_trades}` 件）。",
            f"  - ストレス耐性も `price_noise PF = {best.price_noise_pf:.3f}`（`>= 1.00`）、`combined_worst_case PF = {best.combined_worst_pf:.3f}`（`>= 1.00`）をすべてクリアしました。",
            f"- **候補設定出力先:** `{_display_path(candidate_yaml_path)}`（`execution_mode: FORWARD_PAPER`, `live_execution_locked: true`）",
        ])
    else:
        lines.extend([
            f"- **厳格基準判定:** 全パターン `REJECTED`（最良候補: `{best.pattern.name}` — 通常 OOS `PF = {best.normal.profit_factor:.3f}`, `price_noise PF = {best.price_noise_pf:.3f}`, `combined_worst PF = {best.combined_worst_pf:.3f}`）",
            f"  - 未達理由: {' / '.join(best.reasons)}",
            f"- **次ステップ検証用設定出力先:** `{_display_path(candidate_yaml_path)}`（`selection_status: NO_PATTERN_PASSED_STRICT_GATE`, `execution_mode: FORWARD_PAPER`, `live_execution_locked: true`）",
        ])

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def run_phase6_ablation(
    bars_by_pair: dict[str, pd.DataFrame],
    macro_store: MacroStore,
    timeframe: str = "1h",
    is_days: int = 180,
    oos_days: int = 60,
    mc_iterations: int = 1000,
    execution_mode: str = EXECUTION_MODE_DEFAULT,
    perturbed_root: str | Path | None = None,
    report_path: str | Path | None = None,
    candidate_yaml_path: str | Path | None = None,
) -> tuple[list[Phase6Outcome], Phase6Outcome, bool, Path, Path]:
    """V0 ＋ 固定4パターン（P6_A〜P6_D）の通常OOS＆4種ストレスアブレーションを一括実行する。"""
    mode_checked = enforce_execution_mode(execution_mode)
    base_cost = CostModel.from_json()
    criteria = AcceptanceCriteria(min_pf=1.15, max_dd_pct=0.15, min_trades=100)
    macro_filter = MacroRegimeFilter.from_store(macro_store, config=FIXED_MACRO_CFG)

    # Phase 2 / Phase 5 と完全同一条件の改ざんデータを生成（data/perturbed/ に保存）
    cfg_noise = PerturbConfig(name="phase6_price_noise", modes=("price_noise",), seed=42, noise_atr_k=0.5)
    bars_noise = apply_bar_perturbations(bars_by_pair, cfg_noise, timeframe=timeframe)
    save_perturbed_bars(bars_noise, cfg_noise.name, timeframe, perturbed_root=perturbed_root)

    cost_slip = apply_slippage_shock(
        base_cost,
        spread_multiplier=2.5,
        slippage_multiplier=3.0,
        be_neg_slip_rate_override=0.75,
        be_neg_slip_pips_override=1.5,
        seed=42,
    )

    cfg_comb = PerturbConfig(
        name="phase6_combined_worst_case",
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
    bars_comb = apply_bar_perturbations(bars_by_pair, cfg_comb, timeframe=timeframe)
    save_perturbed_bars(bars_comb, cfg_comb.name, timeframe, perturbed_root=perturbed_root)
    cost_comb = apply_slippage_shock(
        base_cost,
        spread_multiplier=cfg_comb.spread_multiplier,
        slippage_multiplier=cfg_comb.slippage_multiplier,
        be_neg_slip_rate_override=0.75,
        be_neg_slip_pips_override=1.5,
        seed=42,
    )

    outcomes: list[Phase6Outcome] = []
    for pat in PHASE6_PATTERNS:
        m_flt = macro_filter if pat.use_macro_regime else None
        sel_cfg = FIXED_IS_SELECTOR_CFG if pat.use_is_pair_selector else None

        bt_norm = GuardedWalkForwardBacktester(
            cost_model=base_cost, criteria=criteria, execution_mode=mode_checked
        )
        res_norm = bt_norm.run(
            bars_by_pair,
            timeframe=timeframe,
            spec=BASE_SWING_1H_SPEC,
            variant_name=pat.name,
            wick_cfg=pat.wick_cfg,
            guard_enabled=pat.guard_enabled,
            tier1_cfg=ADVERSE_SMART_TIER1,
            macro_regime_filter=m_flt,
            is_pair_selector_cfg=sel_cfg,
            is_days=is_days,
            oos_days=oos_days,
        )

        res_noise = GuardedWalkForwardBacktester(
            cost_model=base_cost, criteria=criteria, execution_mode=mode_checked
        ).run(
            bars_noise,
            timeframe=timeframe,
            spec=BASE_SWING_1H_SPEC,
            variant_name=f"{pat.name}_noise",
            wick_cfg=pat.wick_cfg,
            guard_enabled=pat.guard_enabled,
            tier1_cfg=ADVERSE_SMART_TIER1,
            macro_regime_filter=m_flt,
            is_pair_selector_cfg=sel_cfg,
            is_days=is_days,
            oos_days=oos_days,
        )

        res_slip = GuardedWalkForwardBacktester(
            cost_model=cost_slip, criteria=criteria, execution_mode=mode_checked
        ).run(
            bars_by_pair,
            timeframe=timeframe,
            spec=BASE_SWING_1H_SPEC,
            variant_name=f"{pat.name}_slip",
            wick_cfg=pat.wick_cfg,
            guard_enabled=pat.guard_enabled,
            tier1_cfg=ADVERSE_SMART_TIER1,
            macro_regime_filter=m_flt,
            is_pair_selector_cfg=sel_cfg,
            is_days=is_days,
            oos_days=oos_days,
        )

        _, top5_summary = apply_drop_top_wins(res_norm.trades, drop_top_pct=0.05)

        res_comb = GuardedWalkForwardBacktester(
            cost_model=cost_comb, criteria=criteria, execution_mode=mode_checked
        ).run(
            bars_comb,
            timeframe=timeframe,
            spec=BASE_SWING_1H_SPEC,
            variant_name=f"{pat.name}_comb",
            wick_cfg=pat.wick_cfg,
            guard_enabled=pat.guard_enabled,
            tier1_cfg=ADVERSE_SMART_TIER1,
            macro_regime_filter=m_flt,
            is_pair_selector_cfg=sel_cfg,
            is_days=is_days,
            oos_days=oos_days,
        )

        mc_res = run_monte_carlo_bootstrap(
            [t.pl_jpy for t in res_norm.trades],
            initial_balance=bt_norm.initial_balance,
            iterations=mc_iterations,
            block_size=5,
            ruin_drawdown_pct=0.15,
            seed=42,
        )

        reasons = list(res_norm.judgment.reasons)
        if res_noise.profit_factor < 1.00:
            reasons.append(f"price_noise PF {res_noise.profit_factor:.3f} < 1.00")
        if res_comb.profit_factor < 1.00:
            reasons.append(f"combined_worst PF {res_comb.profit_factor:.3f} < 1.00")

        status = "PASSED" if len(reasons) == 0 else "REJECTED"
        outcomes.append(
            Phase6Outcome(
                pattern=pat,
                normal=res_norm,
                price_noise_pf=res_noise.profit_factor,
                price_noise_pl_jpy=res_noise.total_pl_jpy,
                slippage_shock_pf=res_slip.profit_factor,
                slippage_shock_pl_jpy=res_slip.total_pl_jpy,
                drop_top5_pf=top5_summary["pf"],
                drop_top5_pl_jpy=top5_summary["total_pl_jpy"],
                combined_worst_pf=res_comb.profit_factor,
                combined_worst_pl_jpy=res_comb.total_pl_jpy,
                combined_worst_dd_pct=res_comb.max_drawdown_pct,
                mc=mc_res,
                status=status,
                reasons=reasons,
            )
        )

    best, has_passed = select_best_phase6_candidate(outcomes)
    cand_path = write_phase6_candidate_yaml(
        best,
        has_passed=has_passed,
        execution_mode=mode_checked,
        output_path=candidate_yaml_path,
    )
    rep_path = write_phase6_report(
        outcomes,
        best=best,
        has_passed=has_passed,
        candidate_yaml_path=cand_path,
        criteria=criteria,
        output_path=report_path,
    )
    return outcomes, best, has_passed, rep_path, cand_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 6: 固定4パターン(P6_A〜P6_D) アブレーション検証")
    parser.add_argument("--execution-mode", default=EXECUTION_MODE_DEFAULT)
    parser.add_argument("--refresh-macro", action="store_true", help="^VIX/^TNX 履歴キャッシュを再取得する")
    args = parser.parse_args()

    mode_checked = enforce_execution_mode(args.execution_mode)
    loader = HistoricalDataLoader()
    bars = loader.load_many(MAJOR_PAIRS, timeframe="1h", years=5.0, refresh=False)
    macro_store = ensure_macro_history_cached(period="5y", refresh=args.refresh_macro)

    outcomes, best, has_passed, rep_path, cand_path = run_phase6_ablation(
        bars_by_pair=bars,
        macro_store=macro_store,
        timeframe="1h",
        is_days=180,
        oos_days=60,
        mc_iterations=1000,
        execution_mode=mode_checked,
    )

    print(f"=== Phase 6 Ablation Summary (mode={mode_checked}, report={rep_path.name}) ===")
    for o in outcomes:
        red = PHASE5_V2_OMNI_FORCED_CLOSES - o.normal.smart_closed_count
        print(
            f"[{o.status:8s}] {o.pattern.name:21s}: trades={o.normal.total_trades:4d} "
            f"OOS_PF={o.normal.profit_factor:.3f} PL={o.normal.total_pl_jpy:+10,.0f}JPY "
            f"DD={o.normal.max_drawdown_pct * 100:.2f}% | "
            f"Noise={o.price_noise_pf:.3f} Slip={o.slippage_shock_pf:.3f} "
            f"Top5={o.drop_top5_pf:.3f} Comb={o.combined_worst_pf:.3f} | "
            f"smart_close={o.normal.smart_closed_count:3d} (vs198:{-red:+4d}) "
            f"fav_hold={o.normal.favorable_breakout_held_count:3d} macro_blk={o.normal.macro_blocked_entries:4d}"
        )
    print(f"Selected: {best.pattern.name} (passed={has_passed}) -> {_display_path(cand_path)}")


if __name__ == "__main__":
    main()
