"""統一マクロデータストア（SQLite, UTC ISO8601 `published_at` 厳格管理）。

- 過去再現（`as_of_utc`）では `published_at <= as_of_utc` の情報のみを返し、未来の `actual` やニュースのリークを防ぐ。
- 未来予定取得（`get_upcoming_events`）では `[now_utc, now_utc + within_minutes]` のスケジュールを返しつつ、
  `published_at > now_utc` のイベントの `actual` は必ず `None` にマスクする。
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def to_utc_iso(ts: datetime | str) -> str:
    """任意の datetime / ISO文字列を UTC ISO8601 (`YYYY-MM-DDTHH:MM:SS+00:00`) に正規化する。"""
    if isinstance(ts, str):
        s = ts.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
    else:
        dt = ts
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.isoformat(timespec="seconds")


@dataclass(frozen=True)
class MacroEvent:
    """経済指標イベント1件分の統一データ構造（`published_at` で実績値公開時刻を厳格管理）。"""

    event_id: str
    event_time: str       # UTC ISO8601
    currency: str
    title: str
    importance: str       # "High" | "Medium" | "Low"
    forecast: float | None
    previous: float | None
    actual: float | None
    published_at: str     # UTC ISO8601（実績値確定時刻）
    source: str = "mock"


@dataclass(frozen=True)
class MacroMarketPoint:
    """マクロ市場指標（VIX・米10年債利回り・ドル指数・金利差）の日次スナップショット。"""

    ts: str               # UTC ISO8601
    symbol: str           # 例: "^TNX", "^VIX", "DX-Y.NYB", "US_JP_10Y_SPREAD"
    close: float
    pct_change_1d: float
    published_at: str     # UTC ISO8601
    source: str = "yfinance"


@dataclass(frozen=True)
class NewsItem:
    """中銀声明・速報ニュース1件分の統一データ構造（`published_at` 厳格管理）。"""

    news_id: str
    published_at: str     # UTC ISO8601
    source: str
    title: str
    body: str
    currencies: str       # カンマ区切り（例: "USD,JPY"）


class MacroStore:
    """SQLite ベースの統一マクロ・指標・ニュースストア。"""

    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path) if db_path else (ROOT / "data" / "macro.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS macro_events (
                    event_id TEXT PRIMARY KEY,
                    event_time TEXT NOT NULL,
                    currency TEXT NOT NULL,
                    title TEXT NOT NULL,
                    importance TEXT NOT NULL,
                    forecast REAL,
                    previous REAL,
                    actual REAL,
                    published_at TEXT NOT NULL,
                    source TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_events_time ON macro_events(event_time);
                CREATE INDEX IF NOT EXISTS idx_events_pub ON macro_events(published_at);

                CREATE TABLE IF NOT EXISTS macro_market (
                    symbol TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    close REAL NOT NULL,
                    pct_change_1d REAL NOT NULL,
                    published_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    PRIMARY KEY (symbol, ts)
                );
                CREATE INDEX IF NOT EXISTS idx_market_pub ON macro_market(published_at);

                CREATE TABLE IF NOT EXISTS macro_news (
                    news_id TEXT PRIMARY KEY,
                    published_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    title TEXT NOT NULL,
                    body TEXT NOT NULL,
                    currencies TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_news_pub ON macro_news(published_at);
                """
            )

    # ------------------------------------------------------------------
    # Upsert APIs
    # ------------------------------------------------------------------
    def upsert_events(self, events: list[MacroEvent]) -> int:
        """経済指標イベント一覧を `macro_events` テーブルへ登録・更新する。"""
        if not events:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO macro_events
                (event_id, event_time, currency, title, importance, forecast, previous, actual, published_at, source)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    event_time=excluded.event_time,
                    currency=excluded.currency,
                    title=excluded.title,
                    importance=excluded.importance,
                    forecast=excluded.forecast,
                    previous=excluded.previous,
                    actual=excluded.actual,
                    published_at=excluded.published_at,
                    source=excluded.source
                """,
                [
                    (
                        e.event_id,
                        to_utc_iso(e.event_time),
                        e.currency.upper(),
                        e.title,
                        e.importance,
                        e.forecast,
                        e.previous,
                        e.actual,
                        to_utc_iso(e.published_at),
                        e.source,
                    )
                    for e in events
                ],
            )
        return len(events)

    def upsert_market_points(self, points: list[MacroMarketPoint]) -> int:
        """マクロ市場指標ポイントを `macro_market` テーブルへ登録・更新する。"""
        if not points:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO macro_market (symbol, ts, close, pct_change_1d, published_at, source)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, ts) DO UPDATE SET
                    close=excluded.close,
                    pct_change_1d=excluded.pct_change_1d,
                    published_at=excluded.published_at,
                    source=excluded.source
                """,
                [
                    (
                        p.symbol,
                        to_utc_iso(p.ts),
                        float(p.close),
                        float(p.pct_change_1d),
                        to_utc_iso(p.published_at),
                        p.source,
                    )
                    for p in points
                ],
            )
        return len(points)

    def upsert_news(self, items: list[NewsItem]) -> int:
        """ニュース項目を `news_id` 重複排除付きで `macro_news` テーブルへ保存する。"""
        if not items:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO macro_news (news_id, published_at, source, title, body, currencies)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        n.news_id,
                        to_utc_iso(n.published_at),
                        n.source,
                        n.title,
                        n.body,
                        n.currencies,
                    )
                    for n in items
                ],
            )
        return len(items)

    # ------------------------------------------------------------------
    # Point-in-Time Query APIs（未来リーク厳格遮断）
    # ------------------------------------------------------------------
    def get_events_as_of(
        self,
        start_utc: datetime | str,
        end_utc: datetime | str,
        as_of_utc: datetime | str,
        importance: str | None = None,
    ) -> list[MacroEvent]:
        """`[start_utc, end_utc]` のイベントを返す。ただし `published_at > as_of_utc` の `actual` は必ず None にマスクする。"""
        s_iso = to_utc_iso(start_utc)
        e_iso = to_utc_iso(end_utc)
        asof_iso = to_utc_iso(as_of_utc)
        sql = "SELECT * FROM macro_events WHERE event_time >= ? AND event_time <= ?"
        params: list = [s_iso, e_iso]
        if importance:
            sql += " AND importance = ?"
            params.append(importance)
        sql += " ORDER BY event_time ASC"

        out: list[MacroEvent] = []
        with self._connect() as conn:
            for r in conn.execute(sql, params):
                is_published = r["published_at"] <= asof_iso
                out.append(
                    MacroEvent(
                        event_id=r["event_id"],
                        event_time=r["event_time"],
                        currency=r["currency"],
                        title=r["title"],
                        importance=r["importance"],
                        forecast=r["forecast"],
                        previous=r["previous"],
                        actual=r["actual"] if is_published else None,
                        published_at=r["published_at"],
                        source=r["source"],
                    )
                )
        return out

    def get_upcoming_events(
        self,
        now_utc: datetime | str,
        within_minutes: int = 60,
        importance: str | None = "High",
    ) -> list[MacroEvent]:
        """`now_utc` から先 `within_minutes` 以内の予定イベントを返す（未確定の `actual` は常に None）。"""
        now_iso = to_utc_iso(now_utc)
        now_dt = datetime.fromisoformat(now_iso)
        end_iso = to_utc_iso(now_dt + timedelta(minutes=within_minutes))
        return self.get_events_as_of(now_iso, end_iso, as_of_utc=now_iso, importance=importance)

    def get_macro_snapshot(self, as_of_utc: datetime | str) -> dict[str, MacroMarketPoint]:
        """`published_at <= as_of_utc` における各マクロシンボルの最新値を返す。"""
        asof_iso = to_utc_iso(as_of_utc)
        sql = """
            SELECT m.*
            FROM macro_market m
            INNER JOIN (
                SELECT symbol, MAX(published_at) AS max_pub
                FROM macro_market
                WHERE published_at <= ?
                GROUP BY symbol
            ) latest
            ON m.symbol = latest.symbol AND m.published_at = latest.max_pub
        """
        out: dict[str, MacroMarketPoint] = {}
        with self._connect() as conn:
            for r in conn.execute(sql, (asof_iso,)):
                out[r["symbol"]] = MacroMarketPoint(
                    ts=r["ts"],
                    symbol=r["symbol"],
                    close=float(r["close"]),
                    pct_change_1d=float(r["pct_change_1d"]),
                    published_at=r["published_at"],
                    source=r["source"],
                )
        return out

    def get_news_as_of(
        self,
        since_utc: datetime | str,
        as_of_utc: datetime | str,
    ) -> list[NewsItem]:
        """`since_utc <= published_at <= as_of_utc` のニュースのみ返す（未来ニュースは遮断）。"""
        s_iso = to_utc_iso(since_utc)
        asof_iso = to_utc_iso(as_of_utc)
        sql = """
            SELECT * FROM macro_news
            WHERE published_at >= ? AND published_at <= ?
            ORDER BY published_at ASC
        """
        with self._connect() as conn:
            return [
                NewsItem(
                    news_id=r["news_id"],
                    published_at=r["published_at"],
                    source=r["source"],
                    title=r["title"],
                    body=r["body"],
                    currencies=r["currencies"],
                )
                for r in conn.execute(sql, (s_iso, asof_iso))
            ]
