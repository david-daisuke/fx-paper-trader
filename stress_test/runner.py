"""Phase 2 ストレステスト一括実行ランナー ＆ `reports/stress_test_report.md` 生成器。

- 元データ（`data/raw/`・`約定履歴.csv`）は読み取り専用とし、改ざんデータは必ず `data/perturbed/` へ出力する。
- CLI引数（`--modes`）または YAML 設定（`--config`）から単独・複合シナリオを実行可能。
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.backtester import (  # noqa: E402
    AcceptanceCriteria,
    CostModel,
    StrategySpec,
    WalkForwardBacktester,
    WFBacktestResult,
)
from research.data_loader import MAJOR_PAIRS, HistoricalDataLoader  # noqa: E402
from stress_test.perturber import (  # noqa: E402
    MonteCarloSummary,
    PerturbConfig,
    apply_bar_perturbations,
    apply_drop_top_wins,
    apply_slippage_shock,
    run_monte_carlo_bootstrap,
)


@dataclass
class ScenarioResult:
    """1つの改ざんシナリオの検証結果。"""

    name: str
    modes: tuple[str, ...]
    trades: int
    win_rate: float
    pf: float
    total_pl_jpy: float
    max_dd_pct: float
    pf_delta: float
    pl_delta_jpy: float


def save_perturbed_bars(
    bars_by_pair: dict[str, pd.DataFrame],
    scenario_name: str,
    timeframe: str,
    perturbed_root: str | Path | None = None,
) -> Path:
    """改ざん後OHLCVを `data/perturbed/{scenario_name}/` に保存する（`data/raw/` には絶対に書かない）。"""
    base_dir = Path(perturbed_root) if perturbed_root else (ROOT / "data" / "perturbed")
    out_dir = base_dir / scenario_name
    out_dir.mkdir(parents=True, exist_ok=True)
    for pair, df in bars_by_pair.items():
        if df is not None and not df.empty:
            df.to_parquet(out_dir / f"{pair}_{timeframe}.parquet", index=True)
    return out_dir


def _build_svg_bar_chart(rows: list[ScenarioResult]) -> str:
    """通常データ vs 各改ざんデータの PF 劣化を比較するインライン SVG チャートを生成する。"""
    width = 720
    row_h = 34
    left_pad = 195
    right_pad = 90
    top_pad = 36
    height = top_pad + len(rows) * row_h + 24
    max_pf = max([r.pf for r in rows] + [1.25])
    bar_max_w = width - left_pad - right_pad

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="8"/>',
        '<text x="16" y="22" fill="#e2e8f0" font-size="13" font-family="sans-serif" font-weight="bold">'
        'Profit Factor (PF) Comparison: Baseline vs Perturbed Scenarios</text>',
    ]
    ref_x = left_pad + (1.0 / max_pf) * bar_max_w
    svg.append(
        f'<line x1="{ref_x:.1f}" y1="{top_pad - 6}" x2="{ref_x:.1f}" y2="{height - 14}" '
        'stroke="#64748b" stroke-dasharray="4,3" stroke-width="1"/>'
    )
    for idx, r in enumerate(rows):
        y = top_pad + idx * row_h
        w = max(2.0, (max(r.pf, 0.0) / max_pf) * bar_max_w)
        color = "#38bdf8" if r.name == "baseline" else ("#22c55e" if r.pf >= 1.0 else "#ef4444")
        svg.append(
            f'<text x="16" y="{y + 18}" fill="#cbd5e1" font-size="11" font-family="monospace">{r.name[:24]}</text>'
        )
        svg.append(
            f'<rect x="{left_pad}" y="{y + 5}" width="{w:.1f}" height="18" fill="{color}" rx="3"/>'
        )
        svg.append(
            f'<text x="{left_pad + w + 8:.1f}" y="{y + 18}" fill="#f8fafc" font-size="11" font-family="monospace">'
            f'PF {r.pf:.3f}</text>'
        )
    svg.append("</svg>")
    return "\n".join(svg)


def write_stress_report(
    scenario_rows: list[ScenarioResult],
    mc_summary: MonteCarloSummary,
    strategy_name: str,
    timeframe: str,
    output_path: str | Path | None = None,
) -> Path:
    """通常データ vs 各改ざんデータの劣化比較表・SVGグラフ・モンテカルロ結果を Markdown に出力する。"""
    out_path = Path(output_path) if output_path else (ROOT / "reports" / "stress_test_report.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    svg_chart = _build_svg_bar_chart(scenario_rows)
    lines: list[str] = [
        "# Phase 2: 市場データ・約定履歴 改ざんストレステストレポート",
        "",
        f"- **生成日時:** {generated_at}",
        f"- **対象戦略 / 時間足:** `{strategy_name}` / `{timeframe}`",
        "- **改ざんデータ保存先:** `data/perturbed/`（元データ `data/raw/`・`約定履歴.csv` は一切不変）",
        "",
        "## 1. 通常データ vs 改ざんデータ 成績劣化比較表",
        "",
        "| シナリオ | 適用モード | 取引数 | 勝率 | PF | PF変化 | 純損益 (円) | 損益劣化 (円) | 最大DD (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for r in scenario_rows:
        modes_str = ", ".join(r.modes) if r.modes else "none (baseline)"
        lines.append(
            f"| `{r.name}` | `{modes_str}` | {r.trades} | {r.win_rate * 100:.1f}% | "
            f"{r.pf:.3f} | {r.pf_delta:+.3f} | {r.total_pl_jpy:+,.0f} | "
            f"{r.pl_delta_jpy:+,.0f} | {r.max_dd_pct * 100:.2f}% |"
        )

    lines.extend([
        "",
        "## 2. PF 劣化比較グラフ",
        "",
        svg_chart,
        "",
        "## 3. モンテカルロ・ブロックブートストラップ検証（1,000回リサンプリング）",
        "",
        "| 指標 | 値 |",
        "|---|---:|",
        f"| リサンプリング回数 / ブロック長 | {mc_summary.iterations:,} 回 / {mc_summary.block_size} トレード |",
        f"| 対象トレード数 | {mc_summary.trade_count:,} 件 |",
        f"| 平均最終損益 | {mc_summary.mean_pl_jpy:+,.0f} 円 |",
        f"| 下位 5% タイル損益 (p05) | {mc_summary.p05_pl_jpy:+,.0f} 円 |",
        f"| 中央値損益 (p50) | {mc_summary.p50_pl_jpy:+,.0f} 円 |",
        f"| 最大DD 中央値 (50%タイル) | {mc_summary.max_dd_p50_pct:.2f}% |",
        f"| **最大DD 95%タイル** | **{mc_summary.max_dd_p95_pct:.2f}%** |",
        f"| **最大DD 99%タイル** | **{mc_summary.max_dd_p99_pct:.2f}%** |",
        f"| **破産確率（DD >= 15%到達率）** | **{mc_summary.ruin_prob_pct:.2f}%** |",
        "",
    ])

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def run_stress_suite(
    bars_by_pair: dict[str, pd.DataFrame],
    timeframe: str,
    spec: StrategySpec,
    scenarios: list[PerturbConfig],
    is_days: int = 180,
    oos_days: int = 60,
    mc_iterations: int = 1000,
    mc_block_size: int = 5,
    perturbed_root: str | Path | None = None,
    report_path: str | Path | None = None,
) -> tuple[list[ScenarioResult], MonteCarloSummary, Path]:
    """ベースライン＋全改ざんシナリオを実行し、レポートを出力する。"""
    base_cost = CostModel.from_json()
    criteria = AcceptanceCriteria()
    bt_base = WalkForwardBacktester(cost_model=base_cost, criteria=criteria)
    base_res: WFBacktestResult = bt_base.run(
        bars_by_pair, timeframe=timeframe, spec=spec, is_days=is_days, oos_days=oos_days
    )

    rows: list[ScenarioResult] = [
        ScenarioResult(
            name="baseline",
            modes=(),
            trades=base_res.total_trades,
            win_rate=base_res.win_rate,
            pf=base_res.profit_factor,
            total_pl_jpy=base_res.total_pl_jpy,
            max_dd_pct=base_res.max_drawdown_pct,
            pf_delta=0.0,
            pl_delta_jpy=0.0,
        )
    ]

    for sc in scenarios:
        modes = tuple(sc.modes)
        # 約定履歴ベースの除外モードのみの場合
        if modes == ("drop_top_wins",):
            kept, summary = apply_drop_top_wins(base_res.trades, drop_top_pct=sc.drop_top_pct)
            wins = sum(1 for t in kept if t.pl_jpy > 0)
            wr = (wins / len(kept)) if kept else 0.0
            rows.append(
                ScenarioResult(
                    name=sc.name,
                    modes=modes,
                    trades=len(kept),
                    win_rate=wr,
                    pf=summary["pf"],
                    total_pl_jpy=summary["total_pl_jpy"],
                    max_dd_pct=base_res.max_drawdown_pct,
                    pf_delta=summary["pf"] - base_res.profit_factor,
                    pl_delta_jpy=summary["total_pl_jpy"] - base_res.total_pl_jpy,
                )
            )
            continue

        cost_model = base_cost
        if "slippage_shock" in modes:
            cost_model = apply_slippage_shock(
                base_cost,
                spread_multiplier=sc.spread_multiplier,
                slippage_multiplier=sc.slippage_multiplier,
                be_neg_slip_rate_override=sc.be_neg_slip_rate_override,
                be_neg_slip_pips_override=sc.be_neg_slip_pips_override,
                seed=sc.seed,
            )

        perturbed_bars = apply_bar_perturbations(bars_by_pair, sc, timeframe=timeframe)
        if any(m in modes for m in ("flash_crash_gap", "price_noise", "latency_delay")):
            save_perturbed_bars(perturbed_bars, sc.name, timeframe, perturbed_root=perturbed_root)

        bt_sc = WalkForwardBacktester(cost_model=cost_model, criteria=criteria)
        res_sc = bt_sc.run(
            perturbed_bars, timeframe=timeframe, spec=spec, is_days=is_days, oos_days=oos_days
        )

        trades_sc = res_sc.trades
        pf_sc = res_sc.profit_factor
        pl_sc = res_sc.total_pl_jpy
        wr_sc = res_sc.win_rate
        if "drop_top_wins" in modes:
            trades_sc, summary = apply_drop_top_wins(trades_sc, drop_top_pct=sc.drop_top_pct)
            pf_sc = summary["pf"]
            pl_sc = summary["total_pl_jpy"]
            wins = sum(1 for t in trades_sc if t.pl_jpy > 0)
            wr_sc = (wins / len(trades_sc)) if trades_sc else 0.0

        rows.append(
            ScenarioResult(
                name=sc.name,
                modes=modes,
                trades=len(trades_sc),
                win_rate=wr_sc,
                pf=pf_sc,
                total_pl_jpy=pl_sc,
                max_dd_pct=res_sc.max_drawdown_pct,
                pf_delta=pf_sc - base_res.profit_factor,
                pl_delta_jpy=pl_sc - base_res.total_pl_jpy,
            )
        )

    mc_summary = run_monte_carlo_bootstrap(
        [t.pl_jpy for t in base_res.trades],
        initial_balance=bt_base.initial_balance,
        iterations=mc_iterations,
        block_size=mc_block_size,
        ruin_drawdown_pct=0.15,
        seed=42,
    )
    out_md = write_stress_report(
        rows, mc_summary, strategy_name=spec.name, timeframe=timeframe, output_path=report_path
    )
    return rows, mc_summary, out_md


def _load_yaml_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: 市場データ・約定履歴 改ざんストレステスト")
    parser.add_argument(
        "--config",
        default=str(ROOT / "stress_test" / "configs" / "default.yaml"),
        help="YAML設定ファイルパス",
    )
    parser.add_argument(
        "--modes",
        default="",
        help="カンマ区切りで単独/複合モードを指定（例: slippage_shock,flash_crash_gap）",
    )
    args = parser.parse_args()

    cfg = _load_yaml_config(Path(args.config))
    timeframe = cfg.get("timeframe", "1h")
    is_days = int(cfg.get("is_days", 180))
    oos_days = int(cfg.get("oos_days", 60))
    st_cfg = cfg.get("strategy", {})
    spec = StrategySpec(**st_cfg)

    loader = HistoricalDataLoader()
    bars = loader.load_many(MAJOR_PAIRS, timeframe=timeframe, years=5.0, refresh=False)

    if args.modes.strip():
        mode_list = tuple(m.strip() for m in args.modes.split(",") if m.strip())
        scenarios = [PerturbConfig(name="cli_custom", modes=mode_list, seed=int(cfg.get("seed", 42)))]
    else:
        scenarios = [
            PerturbConfig(
                name=s["name"],
                modes=tuple(s.get("modes", [])),
                seed=int(s.get("seed", cfg.get("seed", 42))),
                spread_multiplier=float(s.get("spread_multiplier", 2.5)),
                slippage_multiplier=float(s.get("slippage_multiplier", 3.0)),
                be_neg_slip_rate_override=s.get("be_neg_slip_rate_override", 0.75),
                be_neg_slip_pips_override=s.get("be_neg_slip_pips_override", 1.5),
                drop_top_pct=float(s.get("drop_top_pct", 0.10)),
                crash_pips_min=float(s.get("crash_pips_min", 150.0)),
                crash_pips_max=float(s.get("crash_pips_max", 500.0)),
                crash_count_per_pair=int(s.get("crash_count_per_pair", 2)),
                noise_atr_k=float(s.get("noise_atr_k", 0.5)),
                latency_bars=int(s.get("latency_bars", 2)),
            )
            for s in cfg.get("scenarios", [])
        ]

    mc_cfg = cfg.get("monte_carlo", {})
    rows, mc, report_path = run_stress_suite(
        bars_by_pair=bars,
        timeframe=timeframe,
        spec=spec,
        scenarios=scenarios,
        is_days=is_days,
        oos_days=oos_days,
        mc_iterations=int(mc_cfg.get("iterations", 1000)),
        mc_block_size=int(mc_cfg.get("block_size", 5)),
    )
    print(f"=== Phase 2 Stress Test Summary (report: {report_path.name}) ===")
    for r in rows:
        print(
            f"- {r.name:22s}: trades={r.trades:4d} PF={r.pf:.3f} ({r.pf_delta:+.3f}) "
            f"PL={r.total_pl_jpy:+10,.0f}JPY DD={r.max_dd_pct * 100:.2f}%"
        )
    print(
        f"- monte_carlo ({mc.iterations}x blk={mc.block_size}): "
        f"DD_p95={mc.max_dd_p95_pct:.2f}% DD_p99={mc.max_dd_p99_pct:.2f}% ruin={mc.ruin_prob_pct:.2f}%"
    )


if __name__ == "__main__":
    main()
