"""OANDAの取引報告書にならった静的 HTML レポートと Excel 対応 CSV を自動生成するモジュール。

外部の JavaScript ライブラリや画像ファイルを一切使わず、CSS とインライン SVG だけで完結する
1枚の単体 HTML ファイル（ライト/ダークモード自動対応）を出力するため、GitHub Pages やブラウザでそのまま綺麗に閲覧できます。

単体実行コマンド:
  python report_generator.py [--prefix report] [--out DIR]
"""
from __future__ import annotations

import argparse
import html
import logging
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from broker_sim import Broker
from config import Settings
from database import Database, utcnow

log = logging.getLogger(__name__)
JST = ZoneInfo("Asia/Tokyo")

# 約定履歴（決済済みトレード）テーブル・CSVの「内部カラム名 → 日本語見出し」対応表
TRADE_COLS = {
    "exit_time_jst": "約定日時", "id": "取引番号", "pair": "通貨ペア", "strategy": "戦略", "side_jp": "売買",
    "units": "数量", "entry_time_jst": "新規約定日時", "entry_price": "新規約定価格", "exit_price": "決済約定価格",
    "pips": "pips", "realized_pl_jpy": "売買損益(円)", "swap_jpy": "スワップ損益(円)",
    "total_pl_jpy": "合計損益(円)", "exit_reason": "決済理由",
}

# 建玉明細（現在保有中の未決済ポジション）テーブル・CSVの「内部カラム名 → 日本語見出し」対応表
POS_COLS = {
    "entry_time_jst": "新規約定日時", "id": "取引番号", "pair": "通貨ペア", "strategy": "戦略", "side_jp": "売買",
    "units": "数量", "entry_price": "約定価格", "current": "現在値", "sl": "SL", "tp": "TP",
    "unrealized_jpy": "評価損益(円)", "swap_jpy": "未実現スワップ(円)", "margin_jpy": "必要証拠金(円)",
}

# 内部の決済理由コードを人間が読みやすい日本語表記へ変換する辞書
REASON_JP = {"TP": "利益確定(TP)", "SL": "損切り(SL)", "BE": "建値決済(BE)", "TRAIL": "トレール決済",
             "TIME": "時間切れ", "LOSSCUT": "ロスカット", "MANUAL": "手動"}


def _jst(s) -> str:
    """UTC の時刻文字列や Timestamp を日本時間（JST: YYYY/MM/DD HH:MM:SS）の文字列へ変換する。"""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    return pd.Timestamp(s).tz_convert(JST).strftime("%Y/%m/%d %H:%M:%S")


def latest_rates_from_db(db: Database) -> dict[str, float]:
    """DBに保存されている各通貨ペアの最新終値を取得する（レポート単体生成時に使用）。"""
    rows = db.query("""SELECT p.pair, p.close FROM prices p
                       JOIN (SELECT pair, MAX(ts) ts FROM prices GROUP BY pair) m
                       ON p.pair=m.pair AND p.ts=m.ts""")
    return {r["pair"]: r["close"] for r in rows}


def trade_stats(trades: pd.DataFrame) -> dict:
    """決済済み取引 DataFrame から、勝率・プロフィットファクター・平均損益などの成績サマリを計算する。

    プロフィットファクター（PF）とは「総利益 ÷ 総損失」のことで、1.0 を超えていればトータル黒字を表します。
    """
    if trades.empty:
        return {"count": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "profit_factor": None,
                "gross_profit": 0.0, "gross_loss": 0.0, "avg_pl": 0.0, "total_pl": 0.0,
                "realized_fx": 0.0, "realized_swap": 0.0, "total_pips": 0.0}
    tot = trades["total_pl_jpy"]
    gp, gl = tot[tot > 0].sum(), -tot[tot < 0].sum()
    return {"count": int(len(trades)), "wins": int((tot > 0).sum()), "losses": int((tot < 0).sum()),
            "win_rate": float((tot > 0).mean()), "profit_factor": (gp / gl) if gl > 0 else None,
            "gross_profit": float(gp), "gross_loss": float(gl), "avg_pl": float(tot.mean()),
            "total_pl": float(tot.sum()), "realized_fx": float(trades["realized_pl_jpy"].sum()),
            "realized_swap": float(trades["swap_jpy"].sum()), "total_pips": float(trades["pips"].sum())}


def max_drawdown(equity: pd.Series) -> tuple[float, float]:
    """資産推移から「最大ドローダウン（過去の最高資産額から一時的にどれだけ落ち込んだかの最大幅と率）」を求める。"""
    if equity.empty:
        return 0.0, 0.0
    peak = equity.cummax()  # その時点までの過去最高値
    dd = equity - peak      # 最高値からの下落額（0以下）
    i = dd.idxmin()
    mdd = abs(float(dd.min()))
    return mdd, (mdd / float(peak[i])) if peak[i] else 0.0


def group_stats(trades: pd.DataFrame, key: str) -> pd.DataFrame:
    """指定したキー（`'strategy'`=戦略別 または `'pair'`=通貨ペア別）ごとに成績を集計し、利益順に並べる。"""
    if trades.empty:
        return pd.DataFrame(columns=[key, "取引回数", "勝率", "合計pips", "売買損益(円)", "スワップ(円)", "合計損益(円)"])
    g = trades.groupby(key)
    out = pd.DataFrame({
        "取引回数": g.size(), "勝率": g["total_pl_jpy"].apply(lambda s: (s > 0).mean()),
        "合計pips": g["pips"].sum(), "売買損益(円)": g["realized_pl_jpy"].sum(),
        "スワップ(円)": g["swap_jpy"].sum(), "合計損益(円)": g["total_pl_jpy"].sum()})
    return out.sort_values("合計損益(円)", ascending=False).reset_index()


def collect(db: Database, settings: Settings, rates: dict[str, float] | None = None) -> dict:
    """レポートとダッシュボードの双方で使う全データ（口座状況・成績・建玉・履歴・資産推移）をDBから一括収集する。"""
    broker = Broker(db, settings)
    rates = rates or latest_rates_from_db(db)
    acct = broker.account_summary(rates) if rates or not broker.open_positions() else None
    if acct is None:
        acct = {"balance": broker.balance(), "unrealized_jpy": 0.0, "equity": broker.balance(),
                "margin_used": 0.0, "margin_level": None, "open_positions": 0,
                "initial_balance": broker.initial_balance()}
    side_jp = {"BUY": "買", "SELL": "売"}

    # 決済済み取引履歴を取得し、日本語表示用の列を追加
    trades = pd.DataFrame([dict(r) for r in db.query(
        "SELECT * FROM positions WHERE status='CLOSED' ORDER BY exit_time, id")])
    if not trades.empty:
        trades["total_pl_jpy"] = trades["realized_pl_jpy"] + trades["swap_jpy"]
        trades["side_jp"] = trades["side"].map(side_jp)
        trades["entry_time_jst"] = trades["entry_time"].map(_jst)
        trades["exit_time_jst"] = trades["exit_time"].map(_jst)
        trades["exit_reason"] = trades["exit_reason"].map(lambda r: REASON_JP.get(r, r))
    else:
        trades = pd.DataFrame(columns=list(dict.fromkeys(list(TRADE_COLS) + ["strategy", "pair"])))

    # 現在保有中の建玉一覧を取得し、最新レートでの含み損益を計算
    pos_rows = []
    for p in broker.open_positions():
        cur = rates.get(p["pair"])
        p["current"] = cur
        p["unrealized_jpy"] = broker.unrealized_fx(p, rates) if cur else 0.0
        p["side_jp"] = side_jp[p["side"]]
        p["entry_time_jst"] = _jst(p["entry_time"])
        pos_rows.append(p)
    positions = pd.DataFrame(pos_rows) if pos_rows else pd.DataFrame(columns=list(POS_COLS))

    # 資産推移（有効証拠金）の時系列データを取得
    eq = pd.DataFrame([dict(r) for r in db.query("SELECT ts, equity FROM equity_history ORDER BY ts")])
    equity = pd.Series(eq["equity"].values, index=pd.to_datetime(eq["ts"], utc=True)) if not eq.empty else pd.Series(dtype=float)
    stats = trade_stats(trades)
    dd, dd_pct = max_drawdown(equity)
    first = db.query("SELECT MIN(entry_time) t FROM positions")[0]["t"]
    return {"account": acct, "stats": stats, "max_dd": dd, "max_dd_pct": dd_pct, "trades": trades,
            "positions": positions, "equity": equity, "by_pair": group_stats(trades, "pair"),
            "by_strategy": group_stats(trades, "strategy"), "generated_at": utcnow(), "period_start": first,
            "settings": settings}


# ------------------------------------------------------------------ HTML 部品レンダリング
def _yen(v, sign=False) -> str:
    """数値を3桁カンマ区切りの円表記（`sign=True` なら `+` / `-` 符号付き）に整形する。"""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    return f"{v:+,.0f}" if sign else f"{v:,.0f}"


def _cls(v) -> str:
    """プラスなら青色クラス `'pos'`、マイナスなら赤色クラス `'neg'` を返す。"""
    try:
        return "pos" if v > 0 else "neg" if v < 0 else ""
    except TypeError:
        return ""


def _table(df: pd.DataFrame, cols: dict | None = None, money: set = frozenset(), pct: set = frozenset(),
           price: set = frozenset(), yen_plain: set = frozenset()) -> str:
    """DataFrame を XSS エスケープ済みのきれいな HTML `<table>` 文字列へ変換する。"""
    if df.empty:
        return '<p class="empty">該当なし</p>'
    cols = cols or {c: c for c in df.columns}
    head = "".join(f"<th>{html.escape(v)}</th>" for v in cols.values())
    body = []
    for _, r in df.iterrows():
        tds = []
        for k in cols:
            v = r.get(k)
            if k in money:
                tds.append(f'<td class="num {_cls(v)}">{_yen(v, sign=True)}</td>')
            elif k in yen_plain:
                tds.append(f'<td class="num">{_yen(v)}</td>')
            elif k in pct:
                tds.append(f'<td class="num">{v:.1%}</td>')
            elif k in price:
                # 対円ペア（価格20以上）は小数3桁、ドルストレート等は小数5桁で表示
                txt = "" if v is None or pd.isna(v) else (f"{v:,.3f}" if v >= 20 else f"{v:.5f}")
                tds.append(f'<td class="num">{txt}</td>')
            elif isinstance(v, (float, np.floating)):
                cls = _cls(v) if k in ("pips", "合計pips") else ""
                tds.append(f'<td class="num {cls}">{v:,.1f}</td>')
            elif isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                tds.append(f'<td class="num">{v:,}</td>')
            else:
                tds.append(f"<td>{html.escape(str(v if v is not None else ''))}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    return f'<div class="tw"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def equity_svg(equity: pd.Series, w: int = 960, h: int = 240) -> str:
    """有効証拠金の推移をインライン SVG の折れ線グラフとして描画する（マウスホバーで日時・金額を表示）。"""
    if len(equity) < 2:
        return '<p class="empty">資産推移データが不足しています</p>'
    # データ点数が多すぎるときは最大600点に間引いて HTML ファイルサイズを軽量に保つ
    if len(equity) > 600:
        equity = equity.iloc[np.linspace(0, len(equity) - 1, 600).astype(int)]
    pl, pr, pt, pb = 96, 16, 12, 28
    x0, x1 = equity.index[0].value, equity.index[-1].value
    lo, hi = float(equity.min()), float(equity.max())
    if hi - lo < 1:
        lo, hi = lo - 1000, hi + 1000
    pad = (hi - lo) * 0.08
    lo, hi = lo - pad, hi + pad
    X = lambda t: pl + (t - x0) / max(x1 - x0, 1) * (w - pl - pr)
    Y = lambda v: pt + (hi - v) / (hi - lo) * (h - pt - pb)
    pts = " ".join(f"{X(t.value):.1f},{Y(v):.1f}" for t, v in equity.items())
    fmt = (lambda v: f"{v / 1e6:,.2f}M") if hi - lo >= 200_000 else (lambda v: f"{v:,.0f}")
    grid = []
    # 横補助線と縦軸（金額）ラベル
    for i in range(5):
        v = lo + (hi - lo) * i / 4
        y = Y(v)
        grid.append(f'<line x1="{pl}" x2="{w - pr}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>'
                    f'<text x="{pl - 8}" y="{y + 4:.1f}" class="ax" text-anchor="end">{fmt(v)}</text>')
    # 横軸（日本時間の月日・時刻）ラベル
    for i in range(5):
        t = x0 + (x1 - x0) * i / 4
        lbl = pd.Timestamp(int(t), tz="UTC").tz_convert(JST).strftime("%m/%d %H:%M")
        anchor = "start" if i == 0 else "end" if i == 4 else "middle"
        grid.append(f'<text x="{X(t):.1f}" y="{h - 8}" class="ax" text-anchor="{anchor}">{lbl}</text>')
    # マウスを乗せたときにブラウザ標準のツールチップ（<title>）が出る透明サークルを配置
    step = max(1, len(equity) // 120)
    hits = "".join(
        f'<circle cx="{X(t.value):.1f}" cy="{Y(v):.1f}" r="8" class="hit"><title>{_jst(t)}  有効証拠金 {v:,.0f}円</title></circle>'
        for t, v in list(equity.items())[::step])
    last_t, last_v = equity.index[-1], float(equity.iloc[-1])
    return (f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="有効証拠金の推移">'
            f'{"".join(grid)}<polyline points="{pts}" class="line"/>'
            f'<circle cx="{X(last_t.value):.1f}" cy="{Y(last_v):.1f}" r="4" class="dot"/>{hits}</svg>')


# 報告書デザイン用の埋め込みスタイルシート（OSのダークモード設定にも自動追随）
CSS = """
.viz-root{color-scheme:light;--surface-1:#fff;--surface-2:#f6f7f9;--border:#d9dce1;--text-primary:#191919;
 --text-secondary:#666;--series-1:#257de0;--pos:#1f6fc7;--neg:#c93435;--head:#0b2d4f;--head-ink:#fff}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
 --surface-1:#191919;--surface-2:#222;--border:#3a3a3a;--text-primary:#efefef;--text-secondary:#9c9c9c;
 --series-1:#338ced;--pos:#5aa5f2;--neg:#eb6263;--head:#1d3a5c;--head-ink:#efefef}}
body{margin:0;background:var(--surface-1);color:var(--text-primary);
 font-family:"Hiragino Sans","Yu Gothic UI","Meiryo",system-ui,sans-serif;font-size:13px}
.wrap{max-width:1280px;margin:0 auto;padding:24px}
header{display:flex;justify-content:space-between;align-items:flex-end;border-bottom:3px solid var(--head);padding-bottom:10px}
h1{font-size:20px;margin:0}h2{font-size:15px;margin:28px 0 8px;padding:4px 10px;background:var(--head);color:var(--head-ink)}
.meta{color:var(--text-secondary);text-align:right;line-height:1.6}
.grid4{display:grid;grid-template-columns:repeat(4,1fr);gap:0;border:1px solid var(--border)}
.kv{padding:8px 12px;border:1px solid var(--border)}.kv .k{color:var(--text-secondary);font-size:12px}
.kv .v{font-size:17px;font-variant-numeric:tabular-nums;margin-top:2px}
.tw{overflow-x:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th{background:var(--surface-2);font-weight:600;border:1px solid var(--border);padding:5px 8px;white-space:nowrap}
td{border:1px solid var(--border);padding:4px 8px;white-space:nowrap}td.num{text-align:right}
.pos{color:var(--pos)}.neg{color:var(--neg)}.empty{color:var(--text-secondary)}
.chart{width:100%;height:auto}.chart .grid{stroke:var(--border);stroke-width:1}
.chart .ax{fill:var(--text-secondary);font-size:11px}
.chart .line{fill:none;stroke:var(--series-1);stroke-width:2;stroke-linejoin:round}
.chart .dot{fill:var(--series-1);stroke:var(--surface-1);stroke-width:2}
.chart .hit{fill:transparent}.chart .hit:hover{fill:var(--series-1);fill-opacity:.25}
footer{margin-top:28px;color:var(--text-secondary);font-size:11px;border-top:1px solid var(--border);padding-top:8px}
"""


def render_html(d: dict) -> str:
    """収集済みデータ辞書 `d` から完成品の単一 HTML 文字列を組み立てる。"""
    a, s, st = d["account"], d["settings"], d["stats"]
    init = a["initial_balance"]
    total_pl = a["equity"] - init
    ml = f'{a["margin_level"]:.1%}' if a["margin_level"] else "-"
    pf = f'{st["profit_factor"]:.2f}' if st["profit_factor"] else "-"
    gen = d["generated_at"].astimezone(JST).strftime("%Y/%m/%d %H:%M:%S")
    start = _jst(d["period_start"]) if d["period_start"] else "-"

    def kv(k, v, cls=""):
        return f'<div class="kv"><div class="k">{k}</div><div class="v {cls}">{v}</div></div>'

    acct_html = "".join([
        kv("期首残高", f"{_yen(init)} 円"), kv("現在残高（確定）", f"{_yen(a['balance'])} 円"),
        kv("実現損益（売買）", f"{_yen(st['realized_fx'], True)} 円", _cls(st["realized_fx"])),
        kv("実現スワップ損益", f"{_yen(st['realized_swap'], True)} 円", _cls(st["realized_swap"])),
        kv("評価損益（スワップ込）", f"{_yen(a['unrealized_jpy'], True)} 円", _cls(a["unrealized_jpy"])),
        kv("有効証拠金", f"{_yen(a['equity'])} 円"), kv("必要証拠金", f"{_yen(a['margin_used'])} 円"),
        kv("証拠金維持率", ml),
        kv("総損益", f"{_yen(total_pl, True)} 円", _cls(total_pl)),
        kv("総損益率", f"{total_pl / init:+.2%}", _cls(total_pl)),
        kv("建玉数", f"{a['open_positions']}"),
        kv("レバレッジ / 取引数量", f"{s.leverage:g}倍 / {s.units:,}通貨"),
    ])
    stats_html = "".join([
        kv("取引回数", f"{st['count']}"), kv("勝ち / 負け", f"{st['wins']} / {st['losses']}"),
        kv("勝率", f"{st['win_rate']:.1%}"), kv("プロフィットファクター", pf),
        kv("平均損益", f"{_yen(st['avg_pl'], True)} 円", _cls(st["avg_pl"])),
        kv("合計pips", f"{st['total_pips']:+,.1f}", _cls(st["total_pips"])),
        kv("最大ドローダウン", f"{_yen(d['max_dd'])} 円"), kv("最大DD率", f"{d['max_dd_pct']:.2%}"),
    ])
    gm = {"売買損益(円)", "スワップ(円)", "合計損益(円)"}
    return f"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>取引報告書 {gen}</title>
<style>{CSS}</style></head><body class="viz-root"><div class="wrap">
<header><div><h1>取引報告書 兼 残高報告書（ペーパートレード）</h1>
<div class="meta" style="text-align:left">FX Paper Trader ／ 口座番号: PAPER-0001 ／ 口座通貨: JPY</div></div>
<div class="meta">作成日時: {gen} (JST)<br>対象期間: {start} 〜 {gen}</div></header>
<h2>口座状況</h2><div class="grid4">{acct_html}</div>
<h2>取引成績サマリ</h2><div class="grid4">{stats_html}</div>
<h2>資産推移（有効証拠金）</h2>{equity_svg(d["equity"])}
<h2>戦略別成績</h2>{_table(d["by_strategy"].rename(columns={"strategy": "戦略"}), money=gm, pct={"勝率"})}
<h2>通貨ペア別成績</h2>{_table(d["by_pair"].rename(columns={"pair": "通貨ペア"}), money=gm, pct={"勝率"})}
<h2>建玉明細（未決済）</h2>{_table(d["positions"], POS_COLS, money={"unrealized_jpy", "swap_jpy"},
                              price={"entry_price", "current", "sl", "tp"}, yen_plain={"margin_jpy"})}
<h2>約定履歴（決済済み）</h2>{_table(d["trades"].iloc[::-1], TRADE_COLS,
                              money={"realized_pl_jpy", "swap_jpy", "total_pl_jpy"},
                              price={"entry_price", "exit_price"})}
<footer>本報告書はペーパートレード（仮想取引）の記録であり、実際の取引ではありません。価格: Yahoo Finance (yfinance)
／ スプレッド・スワップは設定値による疑似値です。証拠金維持率 {s.losscut_level:.0%} を下回るとロスカットされます。</footer>
</div></body></html>"""


def generate_report(db: Database, settings: Settings, rates: dict[str, float] | None = None,
                    prefix: str = "report", out_dir: str | None = None, update_latest: bool = True) -> dict:
    """HTML 報告書・約定履歴 CSV・建玉明細 CSV を出力し、`update_latest=True` なら `latest.*` も最新化する。

    CSV は `utf-8-sig`（UTF-8 BOM付き）で出力するため、Windows 版 Excel でダブルクリックしても文字化けしません。
    """
    out = Path(out_dir or settings.report_dir)
    out.mkdir(parents=True, exist_ok=True)
    d = collect(db, settings, rates)
    stamp = d["generated_at"].astimezone(JST).strftime("%Y%m%d_%H%M%S")
    paths = {"html": out / f"{prefix}_{stamp}.html", "trades_csv": out / f"{prefix}_trades_{stamp}.csv",
             "positions_csv": out / f"{prefix}_positions_{stamp}.csv"}
    paths["html"].write_text(render_html(d), encoding="utf-8")
    tcols = {k: v for k, v in TRADE_COLS.items()}
    d["trades"].reindex(columns=list(tcols)).rename(columns=tcols).to_csv(
        paths["trades_csv"], index=False, encoding="utf-8-sig")
    d["positions"].reindex(columns=list(POS_COLS)).rename(columns=POS_COLS).to_csv(
        paths["positions_csv"], index=False, encoding="utf-8-sig")
    # ドライラン以外の通常生成では、常に決まったファイル名（latest.html 等）で最新レポートを参照できるようコピーする
    if update_latest:
        shutil.copyfile(paths["html"], out / "latest.html")
        shutil.copyfile(paths["trades_csv"], out / "latest_trades.csv")
        shutil.copyfile(paths["positions_csv"], out / "latest_positions.csv")
    log.info("レポート生成: %s", paths["html"])
    return {"paths": {k: str(v) for k, v in paths.items()}, "stats": d["stats"], "account": d["account"]}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="report")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = Settings.from_env()
    res = generate_report(Database(cfg.db_path), cfg, prefix=args.prefix, out_dir=args.out)
    print(res["paths"])
