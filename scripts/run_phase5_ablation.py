"""Phase 5: `LGBM_SWING_1H` 固定 4 パターン（V0〜V3）アブレーション検証 ＆ ストレス再検証ランナー。

厳守事項:
- グリッドサーチ・総当たり最適化は一切行わず、事前定義された固定 4 パターン（V0〜V3）のみを同一条件で比較する。
- デフォルトは `EXECUTION_MODE="FORWARD_PAPER"` を維持し、`LIVE` ロックは維持する。
- 元データ（`data/raw/`, `約定履歴.csv`）および本番稼働コード（`engine/src/`）は一切変更しない。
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

from research.backtester import AcceptanceCriteria, CostModel, StrategySpec  # noqa: E402
from research.data_loader import MAJOR_PAIRS, HistoricalDataLoader  # noqa: E402
from research.guarded_backtester import (  # noqa: E402
    GuardedWalkForwardBacktester,
    GuardedWFResult,
    WickProtectionConfig,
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


# Phase 1 / Phase 2 から一切変更しない共通ベース戦略仕様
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

# V1〜V3 共通の Tier 1 SMART_ESCAPE 設定
DEFAULT_SMART_TIER1 = Tier1Config(
    pre_event_minutes=45,
    pre_event_policy="SMART_ESCAPE",
    surprise_action="SMART_ESCAPE",
    spread_shock_mult=3.0,
    range_atr_mult=3.2,
    breaker_cooldown_minutes=180,
    breaker_action="SMART_ESCAPE",
    max_daily_loss_jpy=18_000.0,
    max_daily_dd_pct=0.03,
    max_consecutive_losses=5,
    kill_switch_action="SMART_ESCAPE",
    smart_escape_atr_threshold=1.0,
    smart_escape_lock_atr=0.15,
    smart_escape_trail_atr=0.9,
)


@dataclass(frozen=True)
class AblationVariantDef:
    """固定アブレーションバリアント定義（V0〜V3 の4種のみ）。"""

    name: str
    description: str
    guard_enabled: bool
    wick_cfg: WickProtectionConfig


FIXED_VARIANTS: tuple[AblationVariantDef, ...] = (
    AblationVariantDef(
        name="V0_baseline",
        description="現行 LGBM_SWING_1H（防御なし・現行 SL 2.0A / 早期BE 1.5A / Trail 1.8A）",
        guard_enabled=False,
        wick_cfg=WickProtectionConfig(),
    ),
    AblationVariantDef(
        name="V1_guard_smart",
        description="現行 SL/BE ＋ Tier 1 防御（SMART_ESCAPE: <1.0A即決済 / >=1.0A利益ロック継続）",
        guard_enabled=True,
        wick_cfg=WickProtectionConfig(),
    ),
    AblationVariantDef(
        name="V2_wick_guard",
        description="SLバッファ1.25倍(2.5A) ＋ 早期0バッファBE無効化 ＋ Tier 1 SMART_ESCAPE",
        guard_enabled=True,
        wick_cfg=WickProtectionConfig(
            sl_buffer_mult=1.25,
            min_sl_atr=2.5,
            disable_early_be=True,
            trail_atr_override=0.0,
        ),
    ),
    AblationVariantDef(
        name="V3_wick_guard_trail",
        description="V2_wick_guard ＋ 確定終値ベース含み益ATRトレーリング強化（+0.25Aロック / 1.6A追従 / TP 4.2A）",
        guard_enabled=True,
        wick_cfg=WickProtectionConfig(
            sl_buffer_mult=1.25,
            min_sl_atr=2.5,
            disable_early_be=True,
            be_lock_offset_atr=0.25,
            trail_atr_override=1.6,
            close_confirmed_trail=True,
            trail_activation_atr=1.5,
            tp_atr_override=4.2,
        ),
    ),
)


@dataclass
class VariantAblationOutcome:
    """1バリアントの通常OOS＋4種ストレス＋モンテカルロ＋最終合否判定。"""

    variant: AblationVariantDef
    normal: GuardedWFResult
    price_noise_pf: float
    price_noise_pl_jpy: float
    price_noise_pf_drop: float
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


def _build_ablation_svg(outcomes: list[VariantAblationOutcome]) -> str:
    """V0〜V3 の通常OOS PF vs `price_noise` PF を比較するインライン SVG チャート。"""
    width = 740
    row_h = 52
    left_pad = 175
    right_pad = 110
    top_pad = 44
    height = top_pad + len(outcomes) * row_h + 26
    max_pf = max([max(o.normal.profit_factor, o.price_noise_pf, 1.25) for o in outcomes] + [1.25])
    bar_max_w = width - left_pad - right_pad

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="8"/>',
        '<text x="16" y="24" fill="#e2e8f0" font-size="13" font-family="sans-serif" font-weight="bold">'
        'Phase 5 Ablation (V0-V3): Normal OOS PF (Blue/Green) vs Price-Noise Stress PF (Amber)</text>',
    ]
    ref_115 = left_pad + (1.15 / max_pf) * bar_max_w
    svg.append(
        f'<line x1="{ref_115:.1f}" y1="{top_pad - 10}" x2="{ref_115:.1f}" y2="{height - 14}" '
        'stroke="#22c55e" stroke-dasharray="4,3" stroke-width="1.2"/>'
    )
    svg.append(
        f'<text x="{ref_115 - 24:.1f}" y="{top_pad - 12}" fill="#4ade80" font-size="10" font-family="monospace">PF 1.15</text>'
    )
    for idx, o in enumerate(outcomes):
        y = top_pad + idx * row_h
        w_norm = max(2.0, (max(o.normal.profit_factor, 0.0) / max_pf) * bar_max_w)
        w_noise = max(2.0, (max(o.price_noise_pf, 0.0) / max_pf) * bar_max_w)
        c_norm = "#22c55e" if o.status == "PASSED" else "#38bdf8"
        svg.append(
            f'<text x="16" y="{y + 20}" fill="#f1f5f9" font-size="11" font-family="monospace">{o.variant.name}</text>'
        )
        svg.append(
            f'<rect x="{left_pad}" y="{y + 4}" width="{w_norm:.1f}" height="15" fill="{c_norm}" rx="3"/>'
        )
        svg.append(
            f'<text x="{left_pad + w_norm + 6:.1f}" y="{y + 16}" fill="#e2e8f0" font-size="10" font-family="monospace">'
            f'OOS {o.normal.profit_factor:.3f}</text>'
        )
        svg.append(
            f'<rect x="{left_pad}" y="{y + 23}" width="{w_noise:.1f}" height="15" fill="#f59e0b" rx="3"/>'
        )
        svg.append(
            f'<text x="{left_pad + w_noise + 6:.1f}" y="{y + 35}" fill="#fde68a" font-size="10" font-family="monospace">'
            f'Noise {o.price_noise_pf:.3f}</text>'
        )
    svg.append("</svg>")
    return "\n".join(svg)


def select_best_candidate(
    outcomes: list[VariantAblationOutcome],
) -> tuple[VariantAblationOutcome, bool]:
    """`PASSED` の中で最良（通常 OOS PF 最大、同率なら `price_noise` PF 最大）のバリアントを選出する。"""
    passed = [o for o in outcomes if o.status == "PASSED"]
    if passed:
        best = max(passed, key=lambda o: (o.normal.profit_factor, o.price_noise_pf, -o.normal.max_drawdown_pct))
        return best, True
    # 合格バリアントが 0 件の場合は参考候補として OOS PF と price_noise PF の総合最良を返しつつ passed=False を明示
    fallback = max(outcomes, key=lambda o: (o.normal.profit_factor + o.price_noise_pf, -o.normal.max_drawdown_pct))
    return fallback, False


def write_candidate_yaml(
    best: VariantAblationOutcome,
    has_passed: bool,
    spec: StrategySpec,
    tier1_cfg: Tier1Config,
    execution_mode: str = EXECUTION_MODE_DEFAULT,
    output_path: str | Path | None = None,
) -> Path:
    """次ステップの `live-paper` 稼働用設定案を `configs/phase5_candidate.yaml` に出力する。"""
    mode_checked = enforce_execution_mode(execution_mode)
    out_path = Path(output_path) if output_path else (ROOT / "configs" / "phase5_candidate.yaml")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "execution_mode": mode_checked,
        "live_execution_locked": True,
        "selection_status": "PASSED_CANDIDATE" if has_passed else "NO_VARIANT_PASSED_STRICT_GATE",
        "selected_variant": best.variant.name,
        "variant_description": best.variant.description,
        "timeframe": "1h",
        "pairs": list(MAJOR_PAIRS),
        "oos_metrics": {
            "trades": best.normal.total_trades,
            "win_rate": round(best.normal.win_rate, 4),
            "profit_factor": round(best.normal.profit_factor, 4),
            "total_pl_jpy": round(best.normal.total_pl_jpy, 1),
            "max_drawdown_pct": round(best.normal.max_drawdown_pct * 100.0, 3),
            "price_noise_pf": round(best.price_noise_pf, 4),
            "combined_worst_case_pf": round(best.combined_worst_pf, 4),
            "mc_dd_p95_pct": round(best.mc.max_dd_p95_pct, 3),
            "mc_dd_p99_pct": round(best.mc.max_dd_p99_pct, 3),
        },
        "strategy_spec": asdict(spec),
        "wick_protection": best.variant.wick_cfg.to_dict(),
        "risk_guard": {
            "enabled": best.variant.guard_enabled,
            "tier1": asdict(tier1_cfg),
            "tier2": {
                "provider": "ollama_or_mock",
                "timeout_sec": 10.0,
                "fail_closed_action": "PAUSE_NEW",
            },
        },
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(payload, fh, allow_unicode=True, sort_keys=False)
    return out_path


def _display_path(path: Path) -> str:
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def write_phase5_report(
    outcomes: list[VariantAblationOutcome],
    best: VariantAblationOutcome,
    has_passed: bool,
    candidate_yaml_path: Path,
    criteria: AcceptanceCriteria,
    output_path: str | Path | None = None,
) -> Path:
    """`reports/phase5_ablation_report.md` に V0〜V3 の通常 OOS ＆ 4種ストレス比較レポートを出力する。"""
    out_path = Path(output_path) if output_path else (ROOT / "reports" / "phase5_ablation_report.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    v0_drop = outcomes[0].price_noise_pf_drop if outcomes else 0.0

    lines: list[str] = [
        "# Phase 5: `LGBM_SWING_1H` 強化（`SMART_ESCAPE` 防御統合＋ヒゲ耐性改善）＆ ストレス再検証レポート",
        "",
        f"- **生成日時:** {now_str}",
        f"- **実行モード:** `{EXECUTION_MODE_DEFAULT}`（実弾発注 `LIVE` はハードロック維持）",
        "- **過学習防止方針:** グリッドサーチ・パラメータ探索は一切実施せず、事前固定した 4 パターン（`V0`〜`V3`）のみを同一 14 Fold ウォークフォワード（IS 180日 / OOS 60日）＋実測コストで比較。",
        f"- **厳格合格基準:** 通常 OOS `PF >= {criteria.min_pf:.2f}` / `最大DD <= {criteria.max_dd_pct * 100:.1f}%` / `取引数 >= {criteria.min_trades}` **かつ** `price_noise` での PF 劣化幅が `V0_baseline`（劣化 `{v0_drop:+.3f}`）より改善していること。",
        "",
        "## 1. 固定 4 パターン（V0〜V3）通常 OOS ＆ ストレス耐性 一括比較表",
        "",
        "| バリアント | 取引数 | 勝率 | 通常OOS PF | 通常純損益(円) | 最大DD | `price_noise` PF (劣化幅) | `slippage_shock` PF | `drop_top_5%` PF | `combined_worst` PF (損益) | MC DD95% / 破産率 | 最終判定 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for o in outcomes:
        badge = "**PASSED**" if o.status == "PASSED" else "**REJECTED**"
        lines.append(
            f"| `{o.variant.name}` | {o.normal.total_trades} | {o.normal.win_rate * 100:.1f}% | "
            f"**{o.normal.profit_factor:.3f}** | {o.normal.total_pl_jpy:+,.0f} | "
            f"{o.normal.max_drawdown_pct * 100:.2f}% | "
            f"**{o.price_noise_pf:.3f}** (`{-o.price_noise_pf_drop:+.3f}`) | "
            f"{o.slippage_shock_pf:.3f} | {o.drop_top5_pf:.3f} | "
            f"{o.combined_worst_pf:.3f} ({o.combined_worst_pl_jpy:+,.0f}円) | "
            f"{o.mc.max_dd_p95_pct:.2f}% / {o.mc.ruin_prob_pct:.1f}% | {badge} |"
        )

    lines.extend([
        "",
        "## 2. 通常 OOS PF vs ヒゲノイズ（`price_noise`）PF 比較グラフ",
        "",
        _build_ablation_svg(outcomes),
        "",
        "## 3. 各バリアントの仕様・`SMART_ESCAPE` 内訳・合否理由",
        "",
        "| バリアント | 構成概要 | BE決済数(負滑り数) | 逃避発火数 | SMART即決済(<1A) | SMART利益保護(>=1A) | 判定理由 |",
        "|---|---|---:|---:|---:|---:|---|",
    ])
    for o in outcomes:
        reason_s = "全基準クリア（OOS基準＋ヒゲ耐性改善達成）" if not o.reasons else " / ".join(o.reasons)
        lines.append(
            f"| `{o.variant.name}` | {o.variant.description} | "
            f"{o.normal.be_exit_count} ({o.normal.be_neg_slip_count}) | "
            f"{o.normal.escape_signal_count} | {o.normal.smart_closed_count} | "
            f"{o.normal.smart_tightened_count} | {reason_s} |"
        )

    lines.extend([
        "",
        "## 4. 最終採用判定と次ステップ（`live-paper` 候補設定）",
        "",
    ])
    if has_passed:
        lines.extend([
            f"- **採用候補バリアント:** **`{best.variant.name}`（`PASSED`）**",
            f"  - 通常 2年 OOS で `PF = {best.normal.profit_factor:.3f}`（基準 `>= 1.15` 達成）、純損益 `{best.normal.total_pl_jpy:+,.0f} 円`、最大DD `{best.normal.max_drawdown_pct * 100:.2f}%`（取引数 `{best.normal.total_trades}` 件）。",
            f"  - ヒゲノイズ耐性（`price_noise`）でも `PF = {best.price_noise_pf:.3f}`（劣化幅 `{-best.price_noise_pf_drop:+.3f}` vs V0 `{-v0_drop:+.3f}`）へ大幅改善し、複合最悪ケース（`combined_worst_case`）でも `PF = {best.combined_worst_pf:.3f}`（`{best.combined_worst_pl_jpy:+,.0f} 円`）を維持しました。",
            f"- **設定出力先:** `{_display_path(candidate_yaml_path)}`（`execution_mode: FORWARD_PAPER`, `live_execution_locked: true`）",
        ])
    else:
        lines.extend([
            "- **採用候補バリアント:** **該当なし（全バリアント `REJECTED`）**",
            f"  - 4 パターン中で最良だった `{best.variant.name}` は通常 OOS `PF = {best.normal.profit_factor:.3f}`、`price_noise` `PF = {best.price_noise_pf:.3f}` でしたが、厳格基準（`PF >= 1.15` かつ `price_noise` 劣化幅改善）を完全には満たさなかったため自動棄却としました。",
            f"  - 参考用の次点検証設定を `{_display_path(candidate_yaml_path)}`（`selection_status: NO_VARIANT_PASSED_STRICT_GATE`, `execution_mode: FORWARD_PAPER`）に出力しています。",
        ])

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def run_ablation_suite(
    bars_by_pair: dict[str, pd.DataFrame],
    timeframe: str = "1h",
    is_days: int = 180,
    oos_days: int = 60,
    mc_iterations: int = 1000,
    execution_mode: str = EXECUTION_MODE_DEFAULT,
    perturbed_root: str | Path | None = None,
    report_path: str | Path | None = None,
    candidate_yaml_path: str | Path | None = None,
) -> tuple[list[VariantAblationOutcome], VariantAblationOutcome, bool, Path, Path]:
    """固定 4 パターン（V0〜V3）の通常 OOS ＆ 4種ストレス比較を一括実行する。"""
    mode_checked = enforce_execution_mode(execution_mode)
    base_cost = CostModel.from_json()
    criteria = AcceptanceCriteria(min_pf=1.15, max_dd_pct=0.15, min_trades=100)

    # Phase 2 と同一シード・同一パラメータの改ざんデータセットを事前生成（data/perturbed/ に保存）
    cfg_noise = PerturbConfig(name="phase5_price_noise", modes=("price_noise",), seed=42, noise_atr_k=0.5)
    bars_noise = apply_bar_perturbations(bars_by_pair, cfg_noise, timeframe=timeframe)
    save_perturbed_bars(bars_noise, cfg_noise.name, timeframe, perturbed_root=perturbed_root)

    cost_slip_shock = apply_slippage_shock(
        base_cost,
        spread_multiplier=2.5,
        slippage_multiplier=3.0,
        be_neg_slip_rate_override=0.75,
        be_neg_slip_pips_override=1.5,
        seed=42,
    )

    cfg_comb = PerturbConfig(
        name="phase5_combined_worst_case",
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

    outcomes: list[VariantAblationOutcome] = []
    v0_noise_drop: float | None = None

    for vdef in FIXED_VARIANTS:
        bt_norm = GuardedWalkForwardBacktester(
            cost_model=base_cost, criteria=criteria, execution_mode=mode_checked
        )
        res_norm = bt_norm.run(
            bars_by_pair,
            timeframe=timeframe,
            spec=BASE_SWING_1H_SPEC,
            variant_name=vdef.name,
            wick_cfg=vdef.wick_cfg,
            guard_enabled=vdef.guard_enabled,
            tier1_cfg=DEFAULT_SMART_TIER1,
            is_days=is_days,
            oos_days=oos_days,
        )

        # Stress 1: price_noise
        res_noise = GuardedWalkForwardBacktester(
            cost_model=base_cost, criteria=criteria, execution_mode=mode_checked
        ).run(
            bars_noise,
            timeframe=timeframe,
            spec=BASE_SWING_1H_SPEC,
            variant_name=f"{vdef.name}_noise",
            wick_cfg=vdef.wick_cfg,
            guard_enabled=vdef.guard_enabled,
            tier1_cfg=DEFAULT_SMART_TIER1,
            is_days=is_days,
            oos_days=oos_days,
        )

        # Stress 2: slippage_shock
        res_slip = GuardedWalkForwardBacktester(
            cost_model=cost_slip_shock, criteria=criteria, execution_mode=mode_checked
        ).run(
            bars_by_pair,
            timeframe=timeframe,
            spec=BASE_SWING_1H_SPEC,
            variant_name=f"{vdef.name}_slip",
            wick_cfg=vdef.wick_cfg,
            guard_enabled=vdef.guard_enabled,
            tier1_cfg=DEFAULT_SMART_TIER1,
            is_days=is_days,
            oos_days=oos_days,
        )

        # Stress 3: drop_top_wins_5pct
        _, top5_summary = apply_drop_top_wins(res_norm.trades, drop_top_pct=0.05)

        # Stress 4: combined_worst_case
        res_comb = GuardedWalkForwardBacktester(
            cost_model=cost_comb, criteria=criteria, execution_mode=mode_checked
        ).run(
            bars_comb,
            timeframe=timeframe,
            spec=BASE_SWING_1H_SPEC,
            variant_name=f"{vdef.name}_comb",
            wick_cfg=vdef.wick_cfg,
            guard_enabled=vdef.guard_enabled,
            tier1_cfg=DEFAULT_SMART_TIER1,
            is_days=is_days,
            oos_days=oos_days,
        )

        # Monte Carlo (1,000x block bootstrap)
        mc_res = run_monte_carlo_bootstrap(
            [t.pl_jpy for t in res_norm.trades],
            initial_balance=bt_norm.initial_balance,
            iterations=mc_iterations,
            block_size=5,
            ruin_drawdown_pct=0.15,
            seed=42,
        )

        noise_drop = res_norm.profit_factor - res_noise.profit_factor
        if v0_noise_drop is None:
            v0_noise_drop = noise_drop

        reasons = list(res_norm.judgment.reasons)
        if vdef.name == "V0_baseline":
            reasons.append("ベースライン比較基準（ヒゲ耐性改善対象）")
        elif noise_drop >= v0_noise_drop:
            reasons.append(
                f"price_noise PF劣化幅 ({noise_drop:+.3f}) が V0 ({v0_noise_drop:+.3f}) より未改善"
            )

        status = "PASSED" if len(reasons) == 0 else "REJECTED"
        outcomes.append(
            VariantAblationOutcome(
                variant=vdef,
                normal=res_norm,
                price_noise_pf=res_noise.profit_factor,
                price_noise_pl_jpy=res_noise.total_pl_jpy,
                price_noise_pf_drop=noise_drop,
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

    best, has_passed = select_best_candidate(outcomes)
    cand_path = write_candidate_yaml(
        best,
        has_passed=has_passed,
        spec=BASE_SWING_1H_SPEC,
        tier1_cfg=DEFAULT_SMART_TIER1,
        execution_mode=mode_checked,
        output_path=candidate_yaml_path,
    )
    rep_path = write_phase5_report(
        outcomes,
        best=best,
        has_passed=has_passed,
        candidate_yaml_path=cand_path,
        criteria=criteria,
        output_path=report_path,
    )
    return outcomes, best, has_passed, rep_path, cand_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5: LGBM_SWING_1H 固定4パターン(V0-V3) アブレーション検証")
    parser.add_argument("--execution-mode", default=EXECUTION_MODE_DEFAULT)
    args = parser.parse_args()

    mode_checked = enforce_execution_mode(args.execution_mode)
    loader = HistoricalDataLoader()
    bars = loader.load_many(MAJOR_PAIRS, timeframe="1h", years=5.0, refresh=False)

    outcomes, best, has_passed, rep_path, cand_path = run_ablation_suite(
        bars_by_pair=bars,
        timeframe="1h",
        is_days=180,
        oos_days=60,
        mc_iterations=1000,
        execution_mode=mode_checked,
    )

    print(f"=== Phase 5 Ablation Summary (mode={mode_checked}, report={rep_path.name}) ===")
    for o in outcomes:
        print(
            f"[{o.status:8s}] {o.variant.name:19s}: trades={o.normal.total_trades:4d} "
            f"OOS_PF={o.normal.profit_factor:.3f} PL={o.normal.total_pl_jpy:+10,.0f}JPY "
            f"DD={o.normal.max_drawdown_pct * 100:.2f}% | "
            f"Noise_PF={o.price_noise_pf:.3f} (drop={o.price_noise_pf_drop:+.3f}) "
            f"Slip_PF={o.slippage_shock_pf:.3f} Top5_PF={o.drop_top5_pf:.3f} "
            f"Comb_PF={o.combined_worst_pf:.3f}"
        )
    print(
        f"Selected: {best.variant.name} (passed={has_passed}) -> {cand_path.relative_to(ROOT).as_posix()}"
    )


if __name__ == "__main__":
    main()
