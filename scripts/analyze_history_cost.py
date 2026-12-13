"""約定履歴CSVから通貨ペア別実測コスト・戦略別保有時間/時間帯損益を集計するスクリプト。

生CSVを直接閲覧せず、集計結果のみを `data/derived/cost_profile.json` へ出力し、
標準出力には30行以内のサマリーを表示する。
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    pd = None


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "data" / "derived" / "cost_profile.json"


def resolve_input_csv(user_path: str | None) -> Path:
    """入力CSVパスを解決する。未指定時は `約定履歴.csv` → `reports/` 内最大 `*_trades_*.csv` の順で探索。"""
    if user_path:
        p = Path(user_path)
        if not p.is_absolute():
            p = ROOT / p
        if p.exists():
            return p
        raise FileNotFoundError(f"指定CSVが見つかりません: {p}")

    for cand in [ROOT / "約定履歴.csv", ROOT / "reports" / "約定履歴.csv"]:
        if cand.exists():
            return cand

    trades_csvs = sorted(
        (ROOT / "reports").glob("*_trades_*.csv"),
        key=lambda x: (x.stat().st_size, x.stat().st_mtime),
        reverse=True,
    )
    if trades_csvs:
        return trades_csvs[0]
    raise FileNotFoundError("約定履歴CSVが見つかりませんでした。--input で指定してください。")


def _hold_bucket(minutes: float) -> str:
    if minutes <= 5:
        return "01_<=5m"
    if minutes <= 15:
        return "02_6-15m"
    if minutes <= 30:
        return "03_16-30m"
    if minutes <= 60:
        return "04_31-60m"
    if minutes <= 120:
        return "05_61-120m"
    return "06_>120m"


def _session_jst(hour: int) -> str:
    if 9 <= hour <= 15:
        return "tokyo_09_15"
    if 16 <= hour <= 20:
        return "london_16_20"
    if hour >= 21 or hour <= 5:
        return "ny_21_05"
    return "early_06_08"


def _norm_reason(reason: str) -> str:
    r = (reason or "").strip()
    if "SL" in r or "損切り" in r:
        return "SL"
    if "TP" in r or "利益確定" in r:
        return "TP"
    if "BE" in r or "建値" in r:
        return "BE"
    if "TRAIL" in r or "トレール" in r:
        return "TRAIL"
    if "TIME" in r or "時間切れ" in r:
        return "TIME"
    return r or "OTHER"


def load_rows(csv_path: Path) -> list[dict]:
    """pandas 優先で読み込み、未導入環境では標準 csv モジュールでフォールバックする。"""
    if pd is not None:
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        return df.to_dict(orient="records")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def analyze(csv_path: Path) -> dict:
    raw_rows = load_rows(csv_path)
    records = []
    for r in raw_rows:
        entry_dt = datetime.strptime(str(r["新規約定日時"]).strip(), "%Y/%m/%d %H:%M:%S")
        exit_dt = datetime.strptime(str(r["約定日時"]).strip(), "%Y/%m/%d %H:%M:%S")
        hold_min = max((exit_dt - entry_dt).total_seconds() / 60.0, 0.0)
        records.append({
            "pair": str(r["通貨ペア"]).strip(),
            "strategy": str(r["戦略"]).strip(),
            "side": str(r["売買"]).strip(),
            "pips": float(r["pips"]),
            "fx_pl": float(r["売買損益(円)"]),
            "swap_pl": float(r["スワップ損益(円)"]),
            "total_pl": float(r["合計損益(円)"]),
            "reason": _norm_reason(str(r["決済理由"])),
            "hold_min": hold_min,
            "hold_bucket": _hold_bucket(hold_min),
            "entry_hour": entry_dt.hour,
            "session": _session_jst(entry_dt.hour),
            "entry_str": str(r["新規約定日時"]).strip(),
            "exit_str": str(r["約定日時"]).strip(),
        })

    # 1. 通貨ペア別コスト集計
    by_pair_raw: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        by_pair_raw[rec["pair"]].append(rec)

    by_pair = {}
    for pair in sorted(by_pair_raw):
        sub = by_pair_raw[pair]
        sl_pips = [abs(x["pips"]) for x in sub if x["reason"] == "SL"]
        tp_pips = [x["pips"] for x in sub if x["reason"] == "TP"]
        be_rows = [x for x in sub if x["reason"] == "BE"]
        be_neg = [abs(x["pips"]) for x in be_rows if x["pips"] < -1e-9]
        be_all_slip = [-x["pips"] for x in be_rows]  # 正の値=マイナス滑り量
        by_pair[pair] = {
            "trade_count": len(sub),
            "win_rate": round(sum(1 for x in sub if x["total_pl"] > 0) / len(sub), 4),
            "avg_pips": round(sum(x["pips"] for x in sub) / len(sub), 3),
            "total_pl_jpy": round(sum(x["total_pl"] for x in sub), 1),
            "sl_count": len(sl_pips),
            "avg_sl_pips": round(sum(sl_pips) / len(sl_pips), 3) if sl_pips else 0.0,
            "tp_count": len(tp_pips),
            "avg_tp_pips": round(sum(tp_pips) / len(tp_pips), 3) if tp_pips else 0.0,
            "be_count": len(be_rows),
            "be_negative_slip_count": len(be_neg),
            "be_negative_slip_rate": round(len(be_neg) / len(be_rows), 4) if be_rows else 0.0,
            "be_avg_slip_pips": round(sum(be_all_slip) / len(be_all_slip), 3) if be_all_slip else 0.0,
            "be_avg_neg_slip_pips": round(sum(be_neg) / len(be_neg), 3) if be_neg else 0.0,
        }

    # 2. 戦略別の保有時間別・時間帯別損益
    by_strategy = {}
    for strat in sorted({x["strategy"] for x in records}):
        sub = [x for x in records if x["strategy"] == strat]
        gp = sum(x["total_pl"] for x in sub if x["total_pl"] > 0)
        gl = -sum(x["total_pl"] for x in sub if x["total_pl"] < 0)

        def _agg(group_key: str) -> dict:
            groups: dict[str, list[dict]] = defaultdict(list)
            for x in sub:
                groups[str(x[group_key])].append(x)
            out = {}
            for k in sorted(groups):
                g = groups[k]
                out[k] = {
                    "count": len(g),
                    "win_rate": round(sum(1 for x in g if x["total_pl"] > 0) / len(g), 4),
                    "avg_pips": round(sum(x["pips"] for x in g) / len(g), 3),
                    "total_pl_jpy": round(sum(x["total_pl"] for x in g), 1),
                    "avg_pl_jpy": round(sum(x["total_pl"] for x in g) / len(g), 1),
                }
            return out

        by_strategy[strat] = {
            "trade_count": len(sub),
            "win_rate": round(sum(1 for x in sub if x["total_pl"] > 0) / len(sub), 4),
            "profit_factor": round(gp / gl, 3) if gl > 0 else None,
            "total_pl_jpy": round(sum(x["total_pl"] for x in sub), 1),
            "avg_pips": round(sum(x["pips"] for x in sub) / len(sub), 3),
            "by_hold_duration": _agg("hold_bucket"),
            "by_session_jst": _agg("session"),
            "by_entry_hour_jst": {f"{int(k):02d}": v for k, v in sorted(_agg("entry_hour").items(), key=lambda kv: int(kv[0]))},
        }

    return {
        "source_csv": str(csv_path.relative_to(ROOT)).replace("\\", "/") if csv_path.is_relative_to(ROOT) else str(csv_path),
        "total_trades": len(records),
        "period_jst": {
            "start": min(x["entry_str"] for x in records) if records else None,
            "end": max(x["exit_str"] for x in records) if records else None,
        },
        "overall_total_pl_jpy": round(sum(x["total_pl"] for x in records), 1),
        "by_pair": by_pair,
        "by_strategy": by_strategy,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="約定履歴CSVから実測コストプロファイルを生成")
    ap.add_argument("--input", default=None, help="入力CSVパス（省略時は自動探索）")
    ap.add_argument("--output", default=str(DEFAULT_OUT), help="出力JSONパス")
    args = ap.parse_args()

    csv_path = resolve_input_csv(args.input)
    result = analyze(csv_path)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    # 要約出力（30行以内厳守）
    print(f"Source: {result['source_csv']} | Trades: {result['total_trades']} | Net: {result['overall_total_pl_jpy']:+,.1f} JPY")
    print(f"Period(JST): {result['period_jst']['start']} -> {result['period_jst']['end']} | Saved: {out_path}")
    print("--- Strategy Summary ---")
    for st, d in result["by_strategy"].items():
        print(f"  {st:5s}: n={d['trade_count']:4d}, win={d['win_rate']*100:4.1f}%, PF={d['profit_factor']}, avg={d['avg_pips']:+.2f}p, net={d['total_pl_jpy']:+,.0f} JPY")
        sess = ", ".join(f"{k}:{v['total_pl_jpy']:+,.0f}" for k, v in d["by_session_jst"].items())
        hold = ", ".join(f"{k[3:]}:{v['total_pl_jpy']:+,.0f}" for k, v in d["by_hold_duration"].items())
        print(f"    sessions: {sess}")
        print(f"    hold:     {hold}")
    print("--- Pair Cost Profile (Top 10 by count) ---")
    top_pairs = sorted(result["by_pair"].items(), key=lambda kv: kv[1]["trade_count"], reverse=True)[:10]
    for p, d in top_pairs:
        print(f"  {p}: n={d['trade_count']:3d}, SL={d['avg_sl_pips']:5.2f}p, TP={d['avg_tp_pips']:5.2f}p, "
              f"BE={d['be_count']:2d}(neg={d['be_negative_slip_rate']*100:4.1f}%, slip={d['be_avg_slip_pips']:4.2f}p), net={d['total_pl_jpy']:+7,.0f}")


if __name__ == "__main__":
    main()
