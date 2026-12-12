"""売買戦略（`strategy.py`）・特徴量（`features.py`）・市場データ（`market_data.py`）の単体テスト集。

SCALP の建値移動、SWING のトレーリングストップ、時間切れ決済、バーの二重処理防止、
エントリー閾値・通貨強弱フィルタ・ポジション上限・スプレッドフィルタ、
および ATR・通貨強弱・スパイク除去・週末クローズ判定を検証します。
"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from features import atr, currency_strength
from market_data import clean_bars, is_market_closed, is_weekend_closed, synthetic_bars
from strategy import StrategyEngine

T0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)


def bars_df(rows, start=T0 + timedelta(minutes=5)):
    """`[[open, high, low, close], ...]` のリストから5分足 DataFrame(UTC) を手軽に作るヘルパー関数。"""
    idx = pd.date_range(start, periods=len(rows), freq="5min", tz="UTC")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


@pytest.fixture
def engine(broker, settings):
    """テスト用の `StrategyEngine` インスタンスを返す。"""
    return StrategyEngine(broker, settings)


# ---------------------------------------------------------------- 建玉管理（建値移動・トレール・時間切れ）のテスト
def test_scalp_breakeven_move_then_be_exit(engine, broker, rates):
    """SCALP で含み益が 0.7 ATR に達すると SL が建値へ移動し、次の足で戻ってきたときに損益0円の BE 決済になることを確認。"""
    pid = broker.open_position("USDJPY", "SCALP", "BUY", 150.0, 0.10, 149.901, 150.151, T0, rates, bar_ts=T0)
    bars = {"USDJPY": bars_df([[150.00, 150.08, 149.98, 150.06]])}  # Bid高値 150.079 → 含み益 +0.078 ≥ 0.07(0.7ATR)
    assert engine.manage_positions(bars, rates) == []
    pos = broker.get_position(pid)
    assert pos["be_moved"] == 1 and pos["sl"] == pytest.approx(150.001)  # 約定価格（実質建値）へSL引き上げ
    bars = {"USDJPY": bars_df([[150.00, 150.08, 149.98, 150.06], [150.05, 150.06, 149.99, 150.00]])}
    assert engine.manage_positions(bars, rates) == [pid]
    pos = broker.get_position(pid)
    assert pos["exit_reason"] == "BE" and pos["realized_pl_jpy"] == pytest.approx(0)


def test_scalp_no_be_below_trigger(engine, broker, rates):
    """含み益が建値移動トリガー（0.7 ATR）に届いていないときは、SL が初期位置のまま動かないことを確認。"""
    pid = broker.open_position("USDJPY", "SCALP", "BUY", 150.0, 0.10, 149.901, 150.151, T0, rates, bar_ts=T0)
    engine.manage_positions({"USDJPY": bars_df([[150.0, 150.06, 149.98, 150.05]])}, rates)
    pos = broker.get_position(pid)
    assert pos["be_moved"] == 0 and pos["sl"] == pytest.approx(149.901)


def test_bars_not_processed_twice(engine, broker, rates):
    """同じローソク足データを2回渡しても、`last_bar_ts` により判定済みバーがスキップされることを確認。"""
    pid = broker.open_position("USDJPY", "SCALP", "BUY", 150.0, 0.10, 149.901, 150.151, T0, rates, bar_ts=T0)
    df = bars_df([[150.0, 150.02, 149.99, 150.01]] * 3)
    engine.manage_positions({"USDJPY": df}, rates)
    last = broker.get_position(pid)["last_bar_ts"]
    engine.manage_positions({"USDJPY": df}, rates)
    assert broker.get_position(pid)["last_bar_ts"] == last == "2026-12-01T00:15:00+00:00"


def test_swing_trailing_exit(engine, broker, rates):
    """SWING で大きく利益が伸びた際、SL が利益圏へトレール追従し、反転時にプラス利益の TRAIL 決済になることを確認。"""
    A = 0.0010
    entry = 1.08 - 0.000015
    pid = broker.open_position("EURUSD", "SWING", "SELL", 1.08, A, entry + 4 * A, entry - 6 * A, T0, rates, bar_ts=T0)
    bars = {"EURUSD": bars_df([[1.0795, 1.0798, 1.0768, 1.0770]])}
    engine.manage_positions(bars, rates)
    pos = broker.get_position(pid)
    assert pos["be_moved"] == 2
    assert pos["sl"] == pytest.approx(1.076815 + 3 * A)  # 最良Ask安値 + 3A の位置までSL引き下げ
    assert pos["sl"] < entry
    bars = {"EURUSD": bars_df([[1.0795, 1.0798, 1.0768, 1.0770], [1.0772, 1.0800, 1.0771, 1.0799]])}
    engine.manage_positions(bars, rates)
    pos = broker.get_position(pid)
    assert pos["exit_reason"] == "TRAIL"
    assert pos["realized_pl_jpy"] == pytest.approx((entry - (1.076815 + 3 * A)) * 10_000 * 150)
    assert pos["realized_pl_jpy"] > 0


def test_trailing_only_tightens(engine, broker, rates):
    """一度有利な方向へ引き上げたトレーリングSLは、その後価格が押し戻されても絶対に不利な方向へ緩まないことを確認。"""
    A = 0.10
    pid = broker.open_position("USDJPY", "SWING", "BUY", 150.0, A, 149.6, 150.6, T0, rates, bar_ts=T0)
    engine.manage_positions({"USDJPY": bars_df([[150.0, 150.40, 149.99, 150.35]])}, rates)
    sl1 = broker.get_position(pid)["sl"]
    df = bars_df([[150.0, 150.40, 149.99, 150.35], [150.30, 150.32, 150.15, 150.20]])
    engine.manage_positions({"USDJPY": df}, rates)
    assert broker.get_position(pid)["sl"] == pytest.approx(sl1)


def test_scalp_time_exit(engine, broker, rates):
    """SCALP で24本（2時間）経過してもTP/SLに届かなかった場合、`TIME`（時間切れ）で成行決済されることを確認。"""
    pid = broker.open_position("USDJPY", "SCALP", "BUY", 150.0, 0.10, 149.0, 151.0, T0, rates, bar_ts=T0)
    engine.manage_positions({"USDJPY": bars_df([[150.0, 150.01, 149.99, 150.0]] * 30)}, rates)
    pos = broker.get_position(pid)
    assert pos["exit_reason"] == "TIME"
    assert pos["exit_time"] == "2026-12-01T02:00:00+00:00"


# ---------------------------------------------------------------- 新規エントリー条件のテスト
def scored(rows):
    """テスト用の予測スコア済み DataFrame を作るヘルパー関数。"""
    df = pd.DataFrame(rows)
    df.index = pd.DatetimeIndex([T0] * len(df))
    return df


def test_entries_threshold_and_direction(engine, broker, rates):
    """予測確率が閾値以上のペアだけ買い/売りエントリーされ、閾値未満（0.52）のペアは見送られることを確認。"""
    sc = scored([
        dict(pair="USDJPY", prob_up=0.70, expected_value=0.6, atr=0.10, str_diff_48=0.001),
        dict(pair="EURUSD", prob_up=0.30, expected_value=-0.5, atr=0.001, str_diff_48=-0.001),
        dict(pair="GBPJPY", prob_up=0.52, expected_value=0.05, atr=0.15, str_diff_48=0.001),
    ])
    engine.generate_entries(sc, rates, T0)
    opens = {(p["pair"], p["strategy"]): p["side"] for p in broker.open_positions()}
    assert opens == {("USDJPY", "SCALP"): "BUY", ("USDJPY", "SWING"): "BUY",
                     ("EURUSD", "SCALP"): "SELL", ("EURUSD", "SWING"): "SELL"}
    p = [x for x in broker.open_positions() if x["pair"] == "USDJPY" and x["strategy"] == "SCALP"][0]
    assert p["tp"] == pytest.approx(150.001 + 0.15) and p["sl"] == pytest.approx(150.001 - 0.10)


def test_no_duplicate_entries(engine, broker, rates):
    """すでに保有中の（ペア×戦略）に対しては、重ねて重複エントリーしないことを確認。"""
    sc = scored([dict(pair="USDJPY", prob_up=0.7, expected_value=0.6, atr=0.1, str_diff_48=0.001)])
    engine.generate_entries(sc, rates, T0)
    engine.generate_entries(sc, rates, T0)
    assert len(broker.open_positions()) == 2  # SCALP と SWING が1件ずつ計2件のみ


def test_swing_requires_long_strength_alignment(engine, broker, rates):
    """SWING 戦略では、買い予測でも4時間の通貨強弱差がマイナス（逆向き）ならエントリーを見送ることを確認。"""
    sc = scored([dict(pair="USDJPY", prob_up=0.7, expected_value=0.6, atr=0.1, str_diff_48=-0.002)])
    engine.generate_entries(sc, rates, T0)
    assert [p["strategy"] for p in broker.open_positions()] == ["SCALP"]


def test_swing_needs_higher_threshold(engine, broker, rates):
    """確率 0.57 のとき、SCALP（閾値0.55）は発注されるが SWING（閾値0.60）は見送られることを確認。"""
    sc = scored([dict(pair="USDJPY", prob_up=0.57, expected_value=0.2, atr=0.1, str_diff_48=0.002)])
    engine.generate_entries(sc, rates, T0)
    assert [p["strategy"] for p in broker.open_positions()] == ["SCALP"]


def test_max_positions_per_strategy(engine, broker, settings, rates):
    """同時保有上限を超える候補があるとき、期待値（|EV|）が高い上位銘柄から優先して選ばれることを確認。"""
    settings.max_positions_per_strategy = 2
    pairs = ["USDJPY", "EURJPY", "GBPJPY", "AUDJPY"]
    sc = scored([dict(pair=p, prob_up=0.7, expected_value=0.9 - i * 0.1, atr=0.2, str_diff_48=0.001)
                 for i, p in enumerate(pairs)])
    engine.generate_entries(sc, rates, T0)
    scalp = sorted(p["pair"] for p in broker.open_positions(strategy="SCALP"))
    assert scalp == ["EURJPY", "USDJPY"]  # |EV| 上位2件のみ約定


def test_spread_filter_and_market_closed(engine, broker, rates):
    """ATRに対してスプレッドが広すぎる場合や、市場クローズ中（`market_open=False`）には発注しないことを確認。"""
    sc = scored([dict(pair="EURAUD", prob_up=0.8, expected_value=0.8, atr=0.0003, str_diff_48=0.001)])
    engine.generate_entries(sc, rates, T0)  # スプレッド 1.4pips > 0.3 × 3pips(ATR) なので見送り
    assert broker.open_positions() == []
    sc2 = scored([dict(pair="USDJPY", prob_up=0.8, expected_value=0.8, atr=0.1, str_diff_48=0.001)])
    assert engine.generate_entries(sc2, rates, T0, market_open=False) == []


# ---------------------------------------------------------------- 特徴量・異常値除去・市場時間のテスト
def test_currency_strength_jpy_weakness():
    """対円ペアが一斉に1%上昇（円安）したとき、JPYの強弱スコアがマイナス、他通貨がプラスになることを確認。"""
    idx = pd.date_range(T0, periods=13, freq="5min", tz="UTC")
    data = {}
    for p in ["USDJPY", "EURJPY", "EURUSD", "GBPUSD", "GBPJPY"]:
        v = np.ones(13)
        if p.endswith("JPY"):
            v[-1] = 1.01
        data[p] = v
    s = currency_strength(pd.DataFrame(data, index=idx), 12).iloc[-1]
    assert s["JPY"] == pytest.approx(-np.log(1.01))
    assert s["USD"] > 0 and s["EUR"] > 0 and s["GBP"] > 0


def test_atr_wilder():
    """Wilder 平滑 ATR の初回平均値（14本目）と2回目以降の指数平滑更新値が手計算と一致することを確認。"""
    rows = [[100, 101, 99, 100]] * 14 + [[100, 104, 100, 103]]
    a = atr(bars_df(rows))
    assert a.iloc[13] == pytest.approx(2.0)
    assert a.iloc[14] == pytest.approx(2.0 + (4.0 - 2.0) / 14)
    assert np.isnan(a.iloc[12])


def test_clean_bars_removes_spike():
    """正常な値動きの中に混入した1本だけの単発スパイク（+5%飛び値）が `clean_bars` で綺麗に除去されることを確認。"""
    rng = np.random.default_rng(0)
    c = 150 + np.cumsum(rng.normal(0, 0.01, 100))
    df = bars_df([[x, x + 0.005, x - 0.005, x] for x in c])
    df.iloc[60] = [c[60], 160.0, c[60], 158.0]  # 60本目に単発スパイクを注入
    out = clean_bars(df)
    assert len(out) == 99 and df.index[60] not in out.index
    assert (out["high"] >= out[["open", "close"]].max(axis=1)).all()


def test_synthetic_cross_consistency():
    """合成データで `EURUSD × USDJPY == EURJPY` のクロスレート整合性が成り立っていることを確認。"""
    b = synthetic_bars(["EURUSD", "USDJPY", "EURJPY"], n=50, seed=1)
    np.testing.assert_allclose(b["EURUSD"]["close"] * b["USDJPY"]["close"], b["EURJPY"]["close"], rtol=1e-9)


def test_market_hours():
    """NY時間の金曜17時〜日曜17時が週末クローズ判定になり、平日でもデータ更新停止時はクローズ扱いになることを確認。"""
    assert is_weekend_closed(datetime(2026, 12, 5, 12, 0, tzinfo=timezone.utc))       # 土曜 → クローズ
    assert is_weekend_closed(datetime(2026, 12, 4, 22, 30, tzinfo=timezone.utc))      # 金曜 17:30 NY (EST) → クローズ
    assert not is_weekend_closed(datetime(2026, 12, 6, 22, 30, tzinfo=timezone.utc))  # 日曜 17:30 NY → オープン
    assert not is_weekend_closed(datetime(2026, 12, 2, 3, 0, tzinfo=timezone.utc))    # 水曜 → オープン
    now = datetime(2026, 12, 2, 3, 0, tzinfo=timezone.utc)
    assert is_market_closed(now, now - timedelta(hours=2), 30)                        # 2時間前の古いデータ → クローズ扱い
    assert not is_market_closed(now, now - timedelta(minutes=10), 30)                 # 10分前の新鮮なデータ → オープン


def test_min_ev_and_strategy_spread_filter(engine, broker, settings, rates):
    """戦略別の最小|EV|フィルタとスプレッド対ATR比率上限が正しく機能することを確認。"""
    settings.scalp_min_ev = 0.30
    settings.scalp_max_spread_atr_ratio = 0.15
    settings.swing_min_ev = 0.20
    settings.swing_max_spread_atr_ratio = 0.20
    # USDJPY (spr=0.002円): ATR=0.015 なら spr/ATR=0.133 (OK), |EV|=0.25 なら SCALP見送り・SWING採用
    sc = scored([dict(pair="USDJPY", prob_up=0.70, expected_value=0.25, atr=0.015, str_diff_48=0.001)])
    engine.generate_entries(sc, rates, T0)
    assert [p["strategy"] for p in broker.open_positions()] == ["SWING"]


def test_max_loss_per_trade_scales_units(engine, broker, settings, rates):
    """1トレードの想定SL損失上限を超える高ATR時、1,000通貨単位で自動縮小されることを確認。"""
    settings.max_loss_per_trade_jpy = 2500.0
    # USDJPY SWING (SL=4ATR): ATR=0.15 -> 1万通貨なら SL=0.60円=6,000円損失 → 2,500円以内なら4,000通貨に縮小
    sc = scored([dict(pair="USDJPY", prob_up=0.70, expected_value=0.50, atr=0.15, str_diff_48=0.001)])
    engine.generate_entries(sc, rates, T0)
    sw = [p for p in broker.open_positions() if p["strategy"] == "SWING"][0]
    assert sw["units"] == 4000
