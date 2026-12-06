"""仮想ブローカー（`broker_sim.py`）の単体テスト集。

スプレッドの適用、円換算損益、必要証拠金、同一バー内でのSL優先ルール、窓開け時の始値約定、
日次スワップ（木曜3倍・二重付与防止・土日除外）、強制ロスカット、DB再起動後の状態復元を検証します。
"""
from datetime import datetime, timezone

import pytest

from broker_sim import Bar, Broker
from config import Settings
from database import Database

# テスト基準時刻: 2026年12月1日 00:00 UTC（日本時間: 火曜 09:00 JST）
T0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)


def bar(o, h, l, c, ts=T0):
    """テスト用の1本のローソク足 `Bar` を簡潔に作るヘルパー関数。"""
    return Bar(ts, o, h, l, c)


def small_account(tmp_path, name, balance=100_000):
    """証拠金不足やロスカットのテスト用に、少額残高（デフォルト10万円）の口座を作るヘルパー関数。"""
    s = Settings(db_path=str(tmp_path / name), initial_balance=balance)
    return Broker(Database(s.db_path), s)


def test_spread_applied_on_entry(broker, rates):
    """新規エントリー時、買い(BUY)は Ask（仲値+スプレッド/2）、売り(SELL)は Bid（仲値-スプレッド/2）で約定することを確認。"""
    pid_b = broker.open_position("USDJPY", "SCALP", "BUY", 150.0, 0.1, 149.0, 151.0, T0, rates)
    pid_s = broker.open_position("EURUSD", "SCALP", "SELL", 1.08, 0.001, 1.09, 1.07, T0, rates)
    assert broker.get_position(pid_b)["entry_price"] == pytest.approx(150.001)  # USDJPY 0.2pips(=0.002円)の半分
    assert broker.get_position(pid_s)["entry_price"] == pytest.approx(1.08 - 0.000015)  # EURUSD 0.3pipsの半分


def test_margin_required(broker, rates):
    """対円ペア（USDJPY）と外貨ペア（EURUSD）の必要証拠金（レバレッジ25倍）が正しく円換算されることを確認。"""
    assert broker.margin_required("USDJPY", 150.0, 10_000, rates) == pytest.approx(60_000)
    # EURUSD: 10,000通貨 × 1.08ドル × 150円(USDJPY) ÷ 25倍 = 64,800円
    assert broker.margin_required("EURUSD", 1.08, 10_000, rates) == pytest.approx(64_800)


def test_tp_hit_jpy_cross(broker, rates):
    """クロス円の買いポジションが利確(TP)に到達した際、損益・残高・獲得pipsが正確に計算されることを確認。"""
    pid = broker.open_position("USDJPY", "SCALP", "BUY", 150.0, 0.1, 149.5, 150.5, T0, rates)
    hit = broker.check_exit(broker.get_position(pid), bar(150.1, 150.6, 150.0, 150.4))
    assert hit == (150.5, "TP")
    pl = broker.close_position(pid, hit[0], T0, hit[1], rates)
    assert pl == pytest.approx((150.5 - 150.001) * 10_000)
    assert broker.balance() == pytest.approx(17_000_000 + pl)
    assert broker.get_position(pid)["pips"] == pytest.approx(49.9)


def test_pl_conversion_usd_quote(broker, rates):
    """決済通貨が米ドルのペア（EURUSD）で、ドル損益に USDJPY レート（150円）を掛けて円換算されることを確認。"""
    pid = broker.open_position("EURUSD", "SWING", "BUY", 1.0800, 0.001, 1.07, 1.09, T0, rates)
    entry = broker.get_position(pid)["entry_price"]
    pl = broker.close_position(pid, 1.0900, T0, "TP", rates)
    assert pl == pytest.approx((1.09 - entry) * 10_000 * 150.0)


def test_pl_conversion_gbp_quote_sell(broker, rates):
    """円もドルも含まないクロス通貨（EURGBP 売り）で、ポンド損益に GBPJPY（190円）を掛けて円換算されることを確認。"""
    pid = broker.open_position("EURGBP", "SCALP", "SELL", 0.8500, 0.001, 0.86, 0.84, T0, rates)
    entry = broker.get_position(pid)["entry_price"]
    pl = broker.close_position(pid, 0.8400, T0, "TP", rates)
    assert pl == pytest.approx((entry - 0.84) * 10_000 * 190.0)


def test_sl_priority_when_both_hit(broker, rates):
    """1本のローソク足で高値がTPを超え、かつ安値がSLを割った場合、保守的に SL（損切り）が優先されることを確認。"""
    pid = broker.open_position("USDJPY", "SCALP", "BUY", 150.0, 0.1, 149.5, 150.5, T0, rates)
    assert broker.check_exit(broker.get_position(pid), bar(150.0, 151.0, 149.0, 150.2)) == (149.5, "SL")


def test_sell_uses_ask_for_exit(broker, rates):
    """売り(SELL)ポジションの損切り判定は仲値ではなく買戻し価格（Ask = 仲値 + スプレッド/2）で行われることを確認。"""
    pid = broker.open_position("USDJPY", "SCALP", "SELL", 150.0, 0.1, 150.5, 149.5, T0, rates)
    pos = broker.get_position(pid)
    assert broker.check_exit(pos, bar(150.0, 150.4995, 149.9, 150.1)) == (150.5, "SL")  # Ask高値 = 150.5005 ≥ 150.5
    assert broker.check_exit(pos, bar(150.0, 150.498, 149.9, 150.1)) is None            # Ask高値 = 150.4990 < 150.5


def test_gap_fills_at_open(broker, rates):
    """窓開け（ギャップダウン）で始値がすでに SL を下回っていた場合、SL価格ではなく不利な始値(Bid)で約定することを確認。"""
    pid = broker.open_position("USDJPY", "SCALP", "BUY", 150.0, 0.1, 149.5, 150.5, T0, rates)
    hit = broker.check_exit(broker.get_position(pid), bar(149.0, 149.2, 148.8, 149.1))
    assert hit[1] == "SL" and hit[0] == pytest.approx(149.0 - 0.001)


def test_insufficient_margin_rejected(tmp_path, rates):
    """余剰証拠金を超える2本目の注文がきちんと拒否（`None`）されることを確認。"""
    b = small_account(tmp_path, "m.db")  # 残高10万円
    assert b.open_position("USDJPY", "SCALP", "BUY", 150.0, 0.1, 149, 151, T0, rates) is not None  # 必要証拠金 60,000円（OK）
    assert b.open_position("EURJPY", "SCALP", "BUY", 162.0, 0.1, 161, 163, T0, rates) is None      # 追加 64,800円 → 合計124,800円 > 10万円（拒否）


def test_swap_idempotent_and_triple_thursday(broker, rates):
    """スワップが同日に二重付与されないこと、および木曜朝（JST）に週末3日分（3倍）が付与されることを確認。"""
    pid = broker.open_position("USDJPY", "SWING", "BUY", 150.0, 0.1, 140, 160, T0, rates)
    wed = datetime(2026, 12, 1, 22, 30, tzinfo=timezone.utc)   # 水曜 07:30 JST（1倍デー）
    assert broker.apply_daily_swap(wed) == 1
    assert broker.apply_daily_swap(wed) == 0                    # 同じ日に再実行しても二重付与しない
    assert broker.get_position(pid)["swap_jpy"] == pytest.approx(150)
    thu = datetime(2026, 12, 2, 23, 0, tzinfo=timezone.utc)     # 木曜 08:00 JST（3倍デー: 150×3=450円）
    broker.apply_daily_swap(thu)
    assert broker.get_position(pid)["swap_jpy"] == pytest.approx(150 + 450)


def test_swap_not_before_grant_hour(broker, rates):
    """日本時間の朝7時になる前は当日分のスワップが付与されず、7時ちょうど以降に付与されることを確認。"""
    pid = broker.open_position("USDJPY", "SWING", "BUY", 150.0, 0.1, 140, 160, T0, rates)
    broker.apply_daily_swap(datetime(2026, 12, 1, 21, 30, tzinfo=timezone.utc))  # 水曜 06:30 JST（まだ7時前）
    # 前日(火曜)分として処理されるが、火曜09:00建てのポジションは火曜07:00より後なので対象外
    assert broker.get_position(pid)["swap_jpy"] == 0
    broker.apply_daily_swap(datetime(2026, 12, 1, 22, 0, tzinfo=timezone.utc))   # 水曜 07:00 JST（付与時刻到達）
    assert broker.get_position(pid)["swap_jpy"] == pytest.approx(150)


def test_swap_not_on_sunday_monday_and_catchup(broker, rates):
    """日曜・月曜朝にはスワップが付かず、停止期間があっても後からまとめて未処理日分が自動補填されることを確認。"""
    opened = datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc)   # 土曜 05:00 JST に建玉
    pid = broker.open_position("EURUSD", "SWING", "SELL", 1.08, 0.001, 1.2, 1.0, opened, rates)
    broker.apply_daily_swap(datetime(2026, 12, 4, 22, 1, tzinfo=timezone.utc))  # 土曜 07:01 JST（1日分=+80円）
    assert broker.get_position(pid)["swap_jpy"] == pytest.approx(80)
    broker.apply_daily_swap(datetime(2026, 12, 7, 23, 0, tzinfo=timezone.utc))  # 火曜 08:00 JST（日=0, 月=0, 火=1日分）
    assert broker.get_position(pid)["swap_jpy"] == pytest.approx(160)


def test_swap_excludes_positions_opened_after_grant(broker, rates):
    """朝7時のロールオーバー時刻より後（例: 07:10 JST）に建てたポジションには当日分スワップが付かないことを確認。"""
    after = datetime(2026, 12, 1, 22, 10, tzinfo=timezone.utc)  # 水曜 07:10 JST に建玉
    pid = broker.open_position("USDJPY", "SWING", "BUY", 150.0, 0.1, 140, 160, after, rates)
    broker.apply_daily_swap(datetime(2026, 12, 1, 22, 30, tzinfo=timezone.utc))
    assert broker.get_position(pid)["swap_jpy"] == 0


def test_swap_realized_on_close(broker, rates):
    """ポジション決済時に、蓄積されたマイナススワップも含めて確定口座残高へ正しく反映されることを確認。"""
    pid = broker.open_position("USDJPY", "SWING", "SELL", 150.0, 0.1, 160, 140, T0, rates)
    broker.apply_daily_swap(datetime(2026, 12, 1, 22, 30, tzinfo=timezone.utc))  # 売りスワップ -180円
    entry = broker.get_position(pid)["entry_price"]
    assert broker.close_position(pid, entry, T0, "MANUAL", rates) == pytest.approx(0)
    assert broker.balance() == pytest.approx(17_000_000 - 180)


def test_losscut(tmp_path, rates):
    """証拠金維持率が50%以上の間は耐え、50%を割り込んだ瞬間に全建玉が LOSSCUT で強制決済されることを確認。"""
    b = small_account(tmp_path, "l.db")  # 初期残高 100,000円、必要証拠金 60,000円
    pid = b.open_position("USDJPY", "SWING", "BUY", 150.0, 0.1, 100, 200, T0, rates)
    assert b.check_losscut(dict(rates, USDJPY=144.0), T0) == 0   # 含み損約6万円 → 有効証拠金4万円 ÷ 6万円 ≈ 67%（セーフ）
    assert b.check_losscut(dict(rates, USDJPY=142.0), T0) == 1   # 含み損約8万円 → 有効証拠金2万円 ÷ 6万円 ≈ 33%（ロスカット発動）
    assert b.get_position(pid)["exit_reason"] == "LOSSCUT"
    assert b.open_positions() == []


def test_account_summary(broker, rates):
    """含み益・必要証拠金・有効証拠金の集計値が計算式どおり一致することを確認。"""
    broker.open_position("USDJPY", "SCALP", "BUY", 150.0, 0.1, 149, 151, T0, rates)
    a = broker.account_summary(dict(rates, USDJPY=151.0))
    assert a["unrealized_jpy"] == pytest.approx((150.999 - 150.001) * 10_000)
    assert a["margin_used"] == pytest.approx(60_000)
    assert a["equity"] == pytest.approx(17_000_000 + a["unrealized_jpy"])


def test_state_restored_after_reopen(settings, rates):
    """一度DBを閉じて開き直しても（コンテナ再起動相当）、保有建玉・最終スワップ日・WAL設定が完全に復元されることを確認。"""
    d1 = Database(settings.db_path)
    b1 = Broker(d1, settings)
    pid = b1.open_position("USDJPY", "SCALP", "BUY", 150.0, 0.1, 149, 151, T0, rates)
    b1.apply_daily_swap(datetime(2026, 12, 1, 22, 30, tzinfo=timezone.utc))
    d1.close()
    d2 = Database(settings.db_path)
    b2 = Broker(d2, settings)
    assert [p["id"] for p in b2.open_positions()] == [pid]
    assert d2.get_state("last_swap_date") == "2026-12-02"
    assert d2.query("PRAGMA journal_mode")[0][0] == "wal"
    d2.close()
