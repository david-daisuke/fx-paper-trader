"""Phase 3 単体テスト: `published_at` 厳格管理・未来リーク遮断・3種フィード統合検証。"""
from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from macro_feed.calendar_feed import fetch_calendar_events, import_calendar_csv, mock_calendar_events  # noqa: E402
from macro_feed.market_macro import mock_macro_points  # noqa: E402
from macro_feed.news_feed import mock_news_items, parse_rss_xml  # noqa: E402
from macro_feed.store import MacroStore, to_utc_iso  # noqa: E402


def test_events_as_of_masks_future_actual_and_upcoming_schedule(tmp_path: Path):
    """過去時刻 `t` 指定時に未来の `actual` が絶対に漏れず、予定取得でもマスクされることを検証する。"""
    anchor = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    store = MacroStore(db_path=tmp_path / "macro.db")
    events = mock_calendar_events(anchor_utc=anchor)
    store.upsert_events(events)

    # anchor 時点では、過去(-72h〜-6h)の actual は見えるが、未来(+1h〜+24h)の actual は None になること
    as_of_events = store.get_events_as_of(
        anchor - timedelta(days=5),
        anchor + timedelta(days=2),
        as_of_utc=anchor,
    )
    past_evs = [e for e in as_of_events if e.event_time <= to_utc_iso(anchor)]
    future_evs = [e for e in as_of_events if e.event_time > to_utc_iso(anchor)]
    assert len(past_evs) == 4
    assert all(e.actual is not None for e in past_evs)
    assert len(future_evs) == 3
    assert all(e.actual is None for e in future_evs)

    # 未来予定取得（先90分以内）では FOMC (+1h) が返り、actual は None であること
    upcoming = store.get_upcoming_events(now_utc=anchor, within_minutes=90, importance="High")
    assert len(upcoming) == 1
    assert upcoming[0].title == "FOMC Rate Decision"
    assert upcoming[0].actual is None


def test_news_and_macro_snapshot_block_future_leaks(tmp_path: Path):
    """時刻 `t` 時点で `published_at > t` のニュースとマクロ指標が完全に遮断されることを検証する。"""
    anchor = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
    store = MacroStore(db_path=tmp_path / "macro.db")

    store.upsert_news(mock_news_items(anchor_utc=anchor))
    news = store.get_news_as_of(since_utc=anchor - timedelta(days=1), as_of_utc=anchor)
    assert len(news) == 2
    assert all(n.published_at <= to_utc_iso(anchor) for n in news)
    assert not any("Future US CPI" in n.title for n in news)

    pts = mock_macro_points(days=5, anchor_utc=anchor)
    store.upsert_market_points(pts)
    snap = store.get_macro_snapshot(as_of_utc=anchor)
    assert set(snap.keys()) == {"^TNX", "^VIX", "DX-Y.NYB", "US_JP_10Y_SPREAD"}
    assert all(p.published_at <= to_utc_iso(anchor) for p in snap.values())


def test_csv_calendar_import_and_rss_deduplication(tmp_path: Path):
    """CSV カレンダーインポート、RSS XML パース、および重複排除保存を検証する。"""
    csv_file = tmp_path / "cal.csv"
    csv_file.write_text(
        "event_time,currency,title,importance,forecast,previous,actual,published_at\n"
        "2026-11-01T12:30:00Z,USD,US CPI MoM,High,0.2,0.2,0.4,2026-11-01T12:30:00Z\n",
        encoding="utf-8",
    )
    store = MacroStore(db_path=tmp_path / "macro.db")
    imported = import_calendar_csv(csv_file, store=store)
    assert len(imported) == 1
    assert imported[0].actual == 0.4

    rss_xml = """<?xml version="1.0" encoding="UTF-8" ?>
    <rss version="2.0"><channel>
      <item>
        <title>FOMC raises awareness on inflation</title>
        <description>USD policy update</description>
        <pubDate>Thu, 10 Dec 2026 10:00:00 +0000</pubDate>
      </item>
    </channel></rss>"""
    parsed = parse_rss_xml(rss_xml, source="fed_press")
    assert len(parsed) == 1
    assert "USD" in parsed[0].currencies
    store.upsert_news(parsed)
    store.upsert_news(parsed)  # 重複投入しても1件のみ
    fetched = store.get_news_as_of("2026-12-10T00:00:00Z", "2026-12-10T23:59:59Z")
    assert len(fetched) == 1

    # APIキー未設定でもモックフォールバックで取得可能
    cal = fetch_calendar_events(store=store, use_mock_fallback=True)
    assert len(cal) >= 5
