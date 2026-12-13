"""経済指標カレンダーフィード（FOMC・日銀会合・米CPI・NFP・PCE・ECB・BOE 等）。

- 外部APIキー（`TRADING_ECONOMICS_API_KEY`）が `.env` に設定されている場合は外部APIを優先し、
  未設定時はローカルCSVインポートまたは組み込みモックスケジュール／実績を使用する。
"""
from __future__ import annotations

import csv
import hashlib
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

from macro_feed.store import MacroEvent, MacroStore, to_utc_iso


def _make_event_id(event_time: str, currency: str, title: str) -> str:
    raw = f"{to_utc_iso(event_time)}|{currency.upper()}|{title}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _parse_opt_float(val: str | float | None) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def import_calendar_csv(csv_path: str | Path, store: MacroStore | None = None, source: str = "csv") -> list[MacroEvent]:
    """過去実績・予定CSV（`event_time,currency,title,importance,forecast,previous,actual,published_at`）を取り込む。"""
    events: list[MacroEvent] = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            ev_time = to_utc_iso(row["event_time"])
            pub_raw = row.get("published_at") or ev_time
            pub_iso = to_utc_iso(pub_raw)
            cur = row["currency"].strip().upper()
            title = row["title"].strip()
            ev = MacroEvent(
                event_id=row.get("event_id") or _make_event_id(ev_time, cur, title),
                event_time=ev_time,
                currency=cur,
                title=title,
                importance=(row.get("importance") or "High").strip(),
                forecast=_parse_opt_float(row.get("forecast")),
                previous=_parse_opt_float(row.get("previous")),
                actual=_parse_opt_float(row.get("actual")),
                published_at=pub_iso,
                source=source,
            )
            events.append(ev)
    if store is not None and events:
        store.upsert_events(events)
    return events


def mock_calendar_events(anchor_utc: datetime | None = None) -> list[MacroEvent]:
    """APIキー未設定・オフライン検証用の主要中銀・重要経済指標スケジュール＆実績を生成する。"""
    now = (anchor_utc or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    specs = [
        (-72, "USD", "US Non-Farm Payrolls (NFP)", "High", 185.0, 175.0, 210.0),
        (-48, "USD", "US CPI YoY", "High", 2.6, 2.5, 2.7),
        (-24, "JPY", "BOJ Monetary Policy Statement", "High", 0.25, 0.25, 0.50),
        (-6, "USD", "US Core PCE Price Index MoM", "High", 0.2, 0.2, 0.3),
        (1, "USD", "FOMC Rate Decision", "High", 4.50, 4.50, 4.25),
        (4, "EUR", "ECB Monetary Policy Decision", "High", 3.00, 3.25, 3.00),
        (24, "GBP", "BOE Bank Rate Decision", "High", 4.75, 4.75, 4.50),
    ]
    events: list[MacroEvent] = []
    for offset_h, cur, title, imp, fc, prev, act in specs:
        ev_dt = now + timedelta(hours=offset_h)
        ev_iso = to_utc_iso(ev_dt)
        # 実績値 `actual` が公開される時刻は発表時刻（offset > 0 なら未来）
        events.append(
            MacroEvent(
                event_id=_make_event_id(ev_iso, cur, title),
                event_time=ev_iso,
                currency=cur,
                title=title,
                importance=imp,
                forecast=fc,
                previous=prev,
                actual=act,
                published_at=ev_iso,
                source="mock",
            )
        )
    return events


def fetch_calendar_events(
    store: MacroStore | None = None,
    use_mock_fallback: bool = True,
    anchor_utc: datetime | None = None,
) -> list[MacroEvent]:
    """`.env` の API キー有無に応じて経済指標を取得し、`MacroStore` に保存して返す。"""
    api_key = os.environ.get("TRADING_ECONOMICS_API_KEY", "").strip()
    events: list[MacroEvent] = []

    if api_key:
        try:
            url = f"https://api.tradingeconomics.com/calendar?c={api_key}&importance=3"
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            for item in resp.json():
                dt_str = item.get("Date")
                if not dt_str:
                    continue
                ev_iso = to_utc_iso(dt_str)
                cur = str(item.get("Currency") or "USD").upper()[:3]
                title = str(item.get("Event") or "Macro Event")
                events.append(
                    MacroEvent(
                        event_id=_make_event_id(ev_iso, cur, title),
                        event_time=ev_iso,
                        currency=cur,
                        title=title,
                        importance="High",
                        forecast=_parse_opt_float(item.get("Forecast")),
                        previous=_parse_opt_float(item.get("Previous")),
                        actual=_parse_opt_float(item.get("Actual")),
                        published_at=ev_iso,
                        source="tradingeconomics",
                    )
                )
        except Exception:  # noqa: BLE001
            events = []

    if not events and use_mock_fallback:
        events = mock_calendar_events(anchor_utc=anchor_utc)

    if store is not None and events:
        store.upsert_events(events)
    return events
