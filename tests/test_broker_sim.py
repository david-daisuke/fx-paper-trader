from datetime import datetime, timezone

import pytest

from broker_sim import Bar, Broker
from config import Settings
from database import Database

T0 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)  # 火曜 09:00 JST


def bar(o, h, l, c, ts=T0):
    return Bar(ts, o, h, l, c)


def small_account(tmp_path, name, balance=100_000):
    s = Settings(db_path=str(tmp_path / name), initial_balance=balance)
    return Broker(Database(s.db_path), s)


def test_spread_applied_on_entry(broker, rates):
    pid_b = broker.open_position("USDJPY", "SCALP", "BUY", 150.0, 0.1, 149.0, 151.0, T0, rates)
    pid_s = broker.open_position("EURUSD", "SCALP", "SELL", 1.08, 0.001, 1.09, 1.07, T0, rates)
    assert broker.get_position(pid_b)["entry_price"] == pytest.approx(150.001)  # 0.2pips/2
    assert broker.get_position(pid_s)["entry_price"] == pytest.approx(1.08 - 0.000015)


def test_margin_required(broker, rates):
    assert broker.margin_required("USDJPY", 150.0, 10_000, rates) == pytest.approx(60_000)
    # EURUSD: 10,000 × 1.08 × 150(USDJPY) / 25
    assert broker.margin_required("EURUSD", 1.08, 10_000, rates) == pytest.approx(64_800)


def test_tp_hit_jpy_cross(broker, rates):
    pid = broker.open_position("USDJPY", "SCALP", "BUY", 150.0, 0.1, 149.5, 150.5, T0, rates)
    hit = broker.check_exit(broker.get_position(pid), bar(150.1, 150.6, 150.0, 150.4))
    assert hit == (150.5, "TP")
    pl = broker.close_position(pid, hit[0], T0, hit[1], rates)
    assert pl == pytest.approx((150.5 - 150.001) * 10_000)
    assert broker.balance() == pytest.approx(17_000_000 + pl)
    assert broker.get_position(pid)["pips"] == pytest.approx(49.9)


def test_pl_conversion_usd_quote(broker, rates):
    pid = broker.open_position("EURUSD", "SWING", "BUY", 1.0800, 0.001, 1.07, 1.09, T0, rates)
    entry = broker.get_position(pid)["entry_price"]
    pl = broker.close_position(pid, 1.0900, T0, "TP", rates)
    assert pl == pytest.approx((1.09 - entry) * 10_000 * 150.0)


def test_pl_conversion_gbp_quote_sell(broker, rates):
    pid = broker.open_position("EURGBP", "SCALP", "SELL", 0.8500, 0.001, 0.86, 0.84, T0, rates)
    entry = broker.get_position(pid)["entry_price"]
    pl = broker.close_position(pid, 0.8400, T0, "TP", rates)
    assert pl == pytest.approx((entry - 0.84) * 10_000 * 190.0)


def test_sl_priority_when_both_hit(broker, rates):
    pid = broker.open_position("USDJPY", "SCALP", "BUY", 150.0, 0.1, 149.5, 150.5, T0, rates)
    assert broker.check_exit(broker.get_position(pid), bar(150.0, 151.0, 149.0, 150.2)) == (149.5, "SL")


def test_sell_uses_ask_for_exit(broker, rates):
    pid = broker.open_position("USDJPY", "SCALP", "SELL", 150.0, 0.1, 150.5, 149.5, T0, rates)
    pos = broker.get_position(pid)
    assert broker.check_exit(pos, bar(150.0, 150.4995, 149.9, 150.1)) == (150.5, "SL")  # ask=150.5005
    assert broker.check_exit(pos, bar(150.0, 150.498, 149.9, 150.1)) is None            # ask=150.499


def test_gap_fills_at_open(broker, rates):
    pid = broker.open_position("USDJPY", "SCALP", "BUY", 150.0, 0.1, 149.5, 150.5, T0, rates)
    hit = broker.check_exit(broker.get_position(pid), bar(149.0, 149.2, 148.8, 149.1))
    assert hit[1] == "SL" and hit[0] == pytest.approx(149.0 - 0.001)


def test_insufficient_margin_rejected(tmp_path, rates):
    b = small_account(tmp_path, "m.db")
    assert b.open_position("USDJPY", "SCALP", "BUY", 150.0, 0.1, 149, 151, T0, rates) is not None  # 60,000
    assert b.open_position("EURJPY", "SCALP", "BUY", 162.0, 0.1, 161, 163, T0, rates) is None      # +64,800


def test_swap_idempotent_and_triple_thursday(broker, rates):
    pid = broker.open_position("USDJPY", "SWING", "BUY", 150.0, 0.1, 140, 160, T0, rates)
    wed = datetime(2026, 12, 1, 22, 30, tzinfo=timezone.utc)   # 水 07:30 JST
    assert broker.apply_daily_swap(wed) == 1
    assert broker.apply_daily_swap(wed) == 0                    # 同日2回目は付与しない
    assert broker.get_position(pid)["swap_jpy"] == pytest.approx(150)
    thu = datetime(2026, 12, 2, 23, 0, tzinfo=timezone.utc)     # 木 08:00 JST → 3倍
    broker.apply_daily_swap(thu)
    assert broker.get_position(pid)["swap_jpy"] == pytest.approx(150 + 450)


def test_swap_not_before_grant_hour(broker, rates):
    pid = broker.open_position("USDJPY", "SWING", "BUY", 150.0, 0.1, 140, 160, T0, rates)
    broker.apply_daily_swap(datetime(2026, 12, 1, 21, 30, tzinfo=timezone.utc))  # 水 06:30 JST
    # 前日(火)分として付与済み扱いになり、火曜の付与時刻(07:00)より後の建玉は対象外
    assert broker.get_position(pid)["swap_jpy"] == 0
    broker.apply_daily_swap(datetime(2026, 12, 1, 22, 0, tzinfo=timezone.utc))   # 水 07:00 JST
    assert broker.get_position(pid)["swap_jpy"] == pytest.approx(150)


def test_swap_not_on_sunday_monday_and_catchup(broker, rates):
    opened = datetime(2026, 12, 4, 20, 0, tzinfo=timezone.utc)   # 土 05:00 JST
    pid = broker.open_position("EURUSD", "SWING", "SELL", 1.08, 0.001, 1.2, 1.0, opened, rates)
    broker.apply_daily_swap(datetime(2026, 12, 4, 22, 1, tzinfo=timezone.utc))  # 土 07:01 JST
    assert broker.get_position(pid)["swap_jpy"] == pytest.approx(80)
    broker.apply_daily_swap(datetime(2026, 12, 7, 23, 0, tzinfo=timezone.utc))  # 火 08:00 (日月=0, 火=1)
    assert broker.get_position(pid)["swap_jpy"] == pytest.approx(160)


def test_swap_excludes_positions_opened_after_grant(broker, rates):
    after = datetime(2026, 12, 1, 22, 10, tzinfo=timezone.utc)  # 水 07:10 JST に建玉
    pid = broker.open_position("USDJPY", "SWING", "BUY", 150.0, 0.1, 140, 160, after, rates)
    broker.apply_daily_swap(datetime(2026, 12, 1, 22, 30, tzinfo=timezone.utc))
    assert broker.get_position(pid)["swap_jpy"] == 0


def test_swap_realized_on_close(broker, rates):
    pid = broker.open_position("USDJPY", "SWING", "SELL", 150.0, 0.1, 160, 140, T0, rates)
    broker.apply_daily_swap(datetime(2026, 12, 1, 22, 30, tzinfo=timezone.utc))  # -180
    entry = broker.get_position(pid)["entry_price"]
    assert broker.close_position(pid, entry, T0, "MANUAL", rates) == pytest.approx(0)
    assert broker.balance() == pytest.approx(17_000_000 - 180)


def test_losscut(tmp_path, rates):
    b = small_account(tmp_path, "l.db")
    pid = b.open_position("USDJPY", "SWING", "BUY", 150.0, 0.1, 100, 200, T0, rates)
    assert b.check_losscut(dict(rates, USDJPY=144.0), T0) == 0   # 維持率 ≈ 67%
    assert b.check_losscut(dict(rates, USDJPY=142.0), T0) == 1   # 維持率 ≈ 35%
    assert b.get_position(pid)["exit_reason"] == "LOSSCUT"
    assert b.open_positions() == []


def test_account_summary(broker, rates):
    broker.open_position("USDJPY", "SCALP", "BUY", 150.0, 0.1, 149, 151, T0, rates)
    a = broker.account_summary(dict(rates, USDJPY=151.0))
    assert a["unrealized_jpy"] == pytest.approx((150.999 - 150.001) * 10_000)
    assert a["margin_used"] == pytest.approx(60_000)
    assert a["equity"] == pytest.approx(17_000_000 + a["unrealized_jpy"])


def test_state_restored_after_reopen(settings, rates):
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
