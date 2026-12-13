"""FX Paper Trader リアルタイム監視ダッシュボード（Streamlit 製 Web アプリ）。

ブラウザ（デフォルト http://localhost:8501）からアクセスすると、エンジンが更新している SQLite データベースを読み取り、
60秒ごとの自動更新で以下の情報をリアルタイム表示します。
- 口座状況カード（有効証拠金・確定残高・含み損益・証拠金維持率・勝率・プロフィットファクター）
- 資産推移のインタラクティブ折れ線グラフ（Altair）
- 現在保有中のポジション一覧と SL 状態（初期 / 建値 / トレール）
- 通貨ペア別・戦略別の損益ランキングと最新モデルシグナル
- サイドバーからの取引報告書（HTML / CSV）即時生成＆ダウンロード
"""
from __future__ import annotations

import os
from pathlib import Path
from zoneinfo import ZoneInfo

import altair as alt
import pandas as pd
import streamlit as st

from config import Settings
from database import Database
from report_generator import collect, generate_report

JST = ZoneInfo("Asia/Tokyo")
# グラフ配色: プラス（利益）は青、マイナス（損失）は赤
BLUE, RED = "#257de0", "#ec4647"

# ページタイトル・アイコン・横幅いっぱい使うワイドレイアウトを設定
st.set_page_config(page_title="FX Paper Trader", page_icon="💹", layout="wide")
cfg = Settings.from_env()


def get_db() -> Database | None:
    """DBファイルが既に作られていれば接続して返し、エンジン初回起動前でまだ無ければ `None` を返す。"""
    if not os.path.exists(cfg.db_path):
        return None
    return Database(cfg.db_path)


def yen(v, sign=False):
    """数値をカンマ区切りの『〇〇 円』形式へ整形する（`sign=True` なら `+/-` 符号付き）。"""
    return "-" if v is None else (f"{v:+,.0f} 円" if sign else f"{v:,.0f} 円")


# `@st.fragment(run_every="60s")` により、ページ全体をリロードせずこの関数内の表示だけを60秒おきに自動更新する
@st.fragment(run_every="60s")
def live():
    """ダッシュボードのメイン表示領域（60秒ごとに最新のDB状態を再取得して再描画）。"""
    db = get_db()
    if db is None:
        st.info(f"DB がまだありません ({cfg.db_path})。engine コンテナの起動を待っています…")
        return

    # レポート生成モジュールと共通の集計関数 `collect()` を使って口座・成績データを一括取得
    d = collect(db, cfg)
    a, s = d["account"], d["stats"]
    hb = db.get_state("heartbeat")
    model = db.get_state("model_source", "-")
    exec_mode = db.get_state("execution_mode", "FORWARD_PAPER")
    p6_pat = db.get_state("phase6_pattern", "")
    p6_act = db.get_state("phase6_active_pairs", "")
    hb_txt = pd.Timestamp(hb).tz_convert(JST).strftime("%m/%d %H:%M:%S") if hb else "-"
    extra_txt = f" ／ 実行: {exec_mode} ({p6_pat} | 稼働ペア: {p6_act})" if p6_pat else f" ／ 実行: {exec_mode}"
    st.caption(f"最終サイクル: {hb_txt} JST ／ モデル: {model}{extra_txt} ／ 60秒ごとに自動更新")

    # --- 1. 上段・下段3列ずつの主要KPIメトリクスカード ---
    total = a["equity"] - a["initial_balance"]
    r1, r2 = st.columns(3), st.columns(3)
    r1[0].metric("有効証拠金", yen(a["equity"]), f"{total:+,.0f} 円 ({total / a['initial_balance']:+.2%})")
    r1[1].metric("確定残高", yen(a["balance"]))
    r1[2].metric("評価損益（スワップ込）", yen(a["unrealized_jpy"], True))
    r2[0].metric("証拠金維持率", f"{a['margin_level']:.0%}" if a["margin_level"] else "-（建玉なし）")
    r2[1].metric("勝率 / 取引数", f"{s['win_rate']:.1%} / {s['count']}回")
    r2[2].metric("PF / 最大DD", (f"{s['profit_factor']:.2f}" if s["profit_factor"] else "-")
                 + f" / {d['max_dd']:,.0f} 円")

    # --- 2. 有効証拠金の推移グラフ（マウスホバーで縦ガイド線と金額ツールチップを表示） ---
    st.subheader("資産推移（有効証拠金）")
    eq = d["equity"]
    if len(eq) >= 2:
        df = pd.DataFrame({"時刻": eq.index.tz_convert(JST).tz_localize(None), "有効証拠金": eq.values})
        hover = alt.selection_point(fields=["時刻"], nearest=True, on="pointerover", empty=False)
        base = alt.Chart(df).encode(x=alt.X("時刻:T", title=None))
        line = base.mark_line(color=BLUE, strokeWidth=2).encode(
            y=alt.Y("有効証拠金:Q", title="円", scale=alt.Scale(zero=False), axis=alt.Axis(format=",.0f")))
        pts = base.mark_point(size=80, color=BLUE, filled=True).encode(
            y="有効証拠金:Q", opacity=alt.condition(hover, alt.value(1), alt.value(0)),
            tooltip=[alt.Tooltip("時刻:T", format="%m/%d %H:%M"), alt.Tooltip("有効証拠金:Q", format=",.0f")]
        ).add_params(hover)
        rule = base.mark_rule(color="#999").encode(opacity=alt.condition(hover, alt.value(0.6), alt.value(0)))
        st.altair_chart((line + pts + rule).properties(height=280), use_container_width=True)
    else:
        st.caption("資産推移データが蓄積されるとグラフを表示します。")

    # --- 3. 現在保有中のポジション（未決済建玉）テーブル ---
    st.subheader(f"保有ポジション（{a['open_positions']}件）")
    pos = d["positions"]
    if pos.empty:
        st.caption("保有ポジションはありません。")
    else:
        view = pos[["id", "entry_time_jst", "pair", "strategy", "side_jp", "units", "entry_price", "current",
                    "sl", "tp", "be_moved", "unrealized_jpy", "swap_jpy", "margin_jpy"]].rename(columns={
            "id": "#", "entry_time_jst": "新規日時", "pair": "ペア", "strategy": "戦略", "side_jp": "売買",
            "units": "数量", "entry_price": "約定", "current": "現在値", "be_moved": "SL状態",
            "unrealized_jpy": "評価損益", "swap_jpy": "スワップ", "margin_jpy": "証拠金"})
        view["SL状態"] = view["SL状態"].map({0: "初期", 1: "建値", 2: "トレール"})
        st.dataframe(view, hide_index=True, use_container_width=True,
                     column_config={k: st.column_config.NumberColumn(format="%,.0f")
                                    for k in ["評価損益", "スワップ", "証拠金"]})

    # --- 4. 左カラム: 通貨ペア別損益棒グラフ＆表 ／ 右カラム: 戦略別成績＆最新AI予測シグナル ---
    left, right = st.columns([3, 2])
    with left:
        st.subheader("通貨ペア別成績")
        bp = d["by_pair"]
        if bp.empty:
            st.caption("決済済みの取引はまだありません。")
        else:
            chart = alt.Chart(bp).mark_bar(cornerRadiusEnd=4, height=14).encode(
                y=alt.Y("pair:N", sort="-x", title=None),
                x=alt.X("合計損益(円):Q", title="合計損益（円）", axis=alt.Axis(format=",.0f")),
                color=alt.condition("datum['合計損益(円)'] >= 0", alt.value(BLUE), alt.value(RED)),
                tooltip=["pair", "取引回数", alt.Tooltip("勝率:Q", format=".1%"),
                         alt.Tooltip("合計pips:Q", format=",.1f"), alt.Tooltip("合計損益(円):Q", format=",.0f")])
            st.altair_chart(chart.properties(height=max(120, 26 * len(bp))), use_container_width=True)
            st.dataframe(bp, hide_index=True, use_container_width=True)
    with right:
        st.subheader("戦略別成績")
        st.dataframe(d["by_strategy"], hide_index=True, use_container_width=True)
        st.subheader("最新シグナル")
        sig = pd.DataFrame([dict(r) for r in db.query(
            "SELECT pair, prob_up, expected_value, source FROM signals "
            "WHERE ts=(SELECT MAX(ts) FROM signals) ORDER BY ABS(expected_value) DESC")])
        if sig.empty:
            st.caption("シグナル未生成")
        else:
            st.dataframe(sig.rename(columns={"pair": "ペア", "prob_up": "上昇確率", "expected_value": "EV",
                                             "source": "モデル"}), hide_index=True, use_container_width=True)

    # --- 5. 直近50件の決済済み約定履歴 ---
    st.subheader("約定履歴（直近50件）")
    tr = d["trades"]
    if tr.empty:
        st.caption("約定履歴はありません。")
    else:
        st.dataframe(tr.iloc[::-1].head(50)[["exit_time_jst", "id", "pair", "strategy", "side_jp", "entry_price",
                                             "exit_price", "pips", "realized_pl_jpy", "swap_jpy", "exit_reason"]],
                     hide_index=True, use_container_width=True)
    db.close()


st.title("💹 FX Paper Trader")
st.caption("15通貨ペア自動ペーパートレード")
live()

# --- 左サイドバー: 手動レポート生成ボタンと過去レポートのダウンロード一覧 ---
with st.sidebar:
    st.header("レポート")
    if st.button("📄 取引報告書を今すぐ生成", use_container_width=True):
        db = get_db()
        if db is None:
            st.error("DB がありません")
        else:
            st.session_state["last_report"] = generate_report(db, cfg, prefix="manual")["paths"]
            db.close()
    rep = st.session_state.get("last_report")
    if rep:
        st.success("生成しました")
        st.download_button("HTML をダウンロード", Path(rep["html"]).read_bytes(),
                           file_name=Path(rep["html"]).name, mime="text/html", use_container_width=True)
        st.download_button("約定履歴 CSV", Path(rep["trades_csv"]).read_bytes(),
                           file_name=Path(rep["trades_csv"]).name, mime="text/csv", use_container_width=True)
        st.download_button("建玉明細 CSV", Path(rep["positions_csv"]).read_bytes(),
                           file_name=Path(rep["positions_csv"]).name, mime="text/csv", use_container_width=True)
    st.divider()
    st.subheader("過去のレポート")
    files = sorted(Path(cfg.report_dir).glob("*.html"), key=lambda p: p.stat().st_mtime, reverse=True)[:10]
    for f in files:
        st.download_button(f.name, f.read_bytes(), file_name=f.name, mime="text/html", key=f"dl_{f.name}")
    st.divider()
    st.caption(f"初期残高 {cfg.initial_balance:,.0f}円 ／ {cfg.lot_size}ロット ／ レバレッジ {cfg.leverage:g}倍")
