"""レポート生成モジュール（`report_generator.py`）の単体テスト集。

取引0件の初期状態での HTML/CSV 出力、UTF-8 BOM（Excel 文字化け防止）の付与、
および複数トレード・スワップ・保有建玉がある状態での集計値・SVGチャート・`latest.html` 更新を検証します。
"""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from report_generator import generate_report, trade_stats

T0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)


def test_empty_report(db, settings, rates):
    """取引履歴がまだ0件の状態でもエラーなく報告書が作られ、CSVの先頭に UTF-8 BOM が付くことを確認。"""
    res = generate_report(db, settings, rates)
    html = open(res["paths"]["html"], encoding="utf-8").read()
    assert "取引報告書" in html and "該当なし" in html
    assert "17,000,000" in html
    raw = open(res["paths"]["trades_csv"], "rb").read()
    assert raw.startswith(b"\xef\xbb\xbf")  # Excel で文字化けしないための UTF-8 BOM (EF BB BF)
    df = pd.read_csv(res["paths"]["trades_csv"], encoding="utf-8-sig")
    assert list(df.columns)[:3] == ["約定日時", "取引番号", "通貨ペア"] and df.empty


def _make_trades(broker, rates):
    """テスト用に「利確1件・スワップ付き損切り1件・未決済建玉1件」のサンプル取引データを作成する。"""
    a = broker.open_position("USDJPY", "SCALP", "BUY", 150.0, 0.1, 149.9, 150.15, T0, rates)
    broker.close_position(a, 150.151, T0 + timedelta(minutes=30), "TP", rates)          # 売買損益 +1,500円
    b = broker.open_position("EURUSD", "SWING", "SELL", 1.08, 0.001, 1.084, 1.074, T0, rates)
    entry_b = broker.get_position(b)["entry_price"]
    broker.apply_daily_swap(datetime(2026, 12, 1, 22, 30, tzinfo=timezone.utc))         # スワップ +80円
    broker.close_position(b, entry_b + 0.0010, T0 + timedelta(days=1), "SL", rates)    # 売買損益 -1,500円（合計 -1,420円）
    c = broker.open_position("GBPJPY", "SWING", "BUY", 190.0, 0.2, 189.0, 191.0, T0, rates)
    return a, b, c


def test_report_with_trades(db, settings, broker, rates):
    """決済履歴・保有建玉・資産推移がある状態で、HTMLの各セクション・SVG・CSV集計値・PF・latest.html が正しいことを確認。"""
    _make_trades(broker, rates)
    broker.record_equity(rates, T0)
    broker.record_equity(dict(rates, GBPJPY=190.5), T0 + timedelta(hours=1))
    res = generate_report(db, settings, rates)
    html = open(res["paths"]["html"], encoding="utf-8").read()
    for word in ["USDJPY", "EURUSD", "GBPJPY", "利益確定(TP)", "損切り(SL)", "戦略別成績", "通貨ペア別成績",
                 "建玉明細", "約定履歴", "<svg"]:
        assert word in html
    df = pd.read_csv(res["paths"]["trades_csv"], encoding="utf-8-sig")
    assert len(df) == 2
    assert df["売買損益(円)"].sum() == pytest.approx(1500 - 1500, abs=1e-6)
    assert df["スワップ損益(円)"].sum() == pytest.approx(80)
    assert df["合計損益(円)"].sum() == pytest.approx(80)
    pos = pd.read_csv(res["paths"]["positions_csv"], encoding="utf-8-sig")
    assert list(pos["通貨ペア"]) == ["GBPJPY"]
    st = res["stats"]
    assert st["count"] == 2 and st["wins"] == 1 and st["win_rate"] == pytest.approx(0.5)
    assert st["profit_factor"] == pytest.approx(1500 / 1420)
    assert (settings.report_dir and open(f"{settings.report_dir}/latest.html", encoding="utf-8").read() == html)


def test_trade_stats_profit_factor():
    """`trade_stats` のプロフィットファクター（総利益300 ÷ 総損失50 = 6.0）と勝率（2/3）の計算を確認。"""
    t = pd.DataFrame({"total_pl_jpy": [100.0, -50.0, 200.0], "realized_pl_jpy": [100.0, -50.0, 200.0],
                      "swap_jpy": [0.0, 0.0, 0.0], "pips": [1.0, -0.5, 2.0]})
    st = trade_stats(t)
    assert st["profit_factor"] == pytest.approx(6.0)
    assert st["win_rate"] == pytest.approx(2 / 3)
    assert st["total_pl"] == pytest.approx(250)
