"""中央銀行声明・速報ニュースフィード（RSS / 公式フィード / モックフォールバック）。

- XML RSS2.0 / Atom を標準ライブラリでパースし、`published_at` 付きで重複排除保存する。
- ネットワーク不可・未設定時はモックニュースを返却可能。
"""
from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

import requests

from macro_feed.store import MacroStore, NewsItem, to_utc_iso

DEFAULT_RSS_FEEDS: tuple[tuple[str, str], ...] = (
    ("fed_press", "https://www.federalreserve.gov/feeds/press_monetary.xml"),
    ("boj_news", "https://www.boj.or.jp/en/rss/whatsnew.xml"),
)


def _news_id(source: str, title: str, published_at: str) -> str:
    raw = f"{source}|{title}|{published_at}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _detect_currencies(text: str) -> str:
    upper = text.upper()
    hits = []
    if any(k in upper for k in ("FED", "FOMC", "USD", "DOLLAR", "US CPI", "POWELL")):
        hits.append("USD")
    if any(k in upper for k in ("BOJ", "BANK OF JAPAN", "JPY", "YEN", "UEDA")):
        hits.append("JPY")
    if any(k in upper for k in ("ECB", "EUR", "EURO", "LAGARDE")):
        hits.append("EUR")
    if any(k in upper for k in ("BOE", "GBP", "STERLING", "POUND")):
        hits.append("GBP")
    return ",".join(hits) if hits else "USD"


def parse_rss_xml(xml_text: str, source: str) -> list[NewsItem]:
    """RSS XML 文字列をパースして `NewsItem` リストを返す。"""
    items: list[NewsItem] = []
    root = ET.fromstring(xml_text)
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        desc = (item.findtext("description") or "").strip()
        pub_raw = (item.findtext("pubDate") or "").strip()
        if not title:
            continue
        if pub_raw:
            try:
                pub_iso = to_utc_iso(parsedate_to_datetime(pub_raw))
            except Exception:  # noqa: BLE001
                pub_iso = to_utc_iso(datetime.now(timezone.utc))
        else:
            pub_iso = to_utc_iso(datetime.now(timezone.utc))
        items.append(
            NewsItem(
                news_id=_news_id(source, title, pub_iso),
                published_at=pub_iso,
                source=source,
                title=title,
                body=desc,
                currencies=_detect_currencies(f"{title} {desc}"),
            )
        )
    return items


def mock_news_items(anchor_utc: datetime | None = None) -> list[NewsItem]:
    """オフラインテスト用の中銀声明・速報ニュースを生成する。"""
    now = (anchor_utc or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(minute=0, second=0, microsecond=0)
    samples = [
        (-12, "fed_press", "Federal Reserve issues FOMC statement", "The Committee decided to maintain the target range."),
        (-2, "boj_news", "BOJ Monetary Policy Decision", "Bank of Japan reviews yield curve and policy rate."),
        (6, "reuters_mock", "Future US CPI shock headline", "This future news must not leak before published_at."),
    ]
    out: list[NewsItem] = []
    for offset_h, src, title, body in samples:
        pub_iso = to_utc_iso(now + timedelta(hours=offset_h))
        out.append(
            NewsItem(
                news_id=_news_id(src, title, pub_iso),
                published_at=pub_iso,
                source=src,
                title=title,
                body=body,
                currencies=_detect_currencies(f"{title} {body}"),
            )
        )
    return out


def fetch_news_feeds(
    store: MacroStore | None = None,
    feeds: tuple[tuple[str, str], ...] = DEFAULT_RSS_FEEDS,
    use_mock_fallback: bool = True,
    anchor_utc: datetime | None = None,
) -> list[NewsItem]:
    """RSSフィードからニュースを取得・重複排除して `MacroStore` に保存する。"""
    collected: dict[str, NewsItem] = {}
    for src, url in feeds:
        try:
            resp = requests.get(url, timeout=8)
            resp.raise_for_status()
            for item in parse_rss_xml(resp.text, source=src):
                collected[item.news_id] = item
        except Exception:  # noqa: BLE001
            continue

    if not collected and use_mock_fallback:
        for item in mock_news_items(anchor_utc=anchor_utc):
            collected[item.news_id] = item

    items = list(collected.values())
    if store is not None and items:
        store.upsert_news(items)
    return items
