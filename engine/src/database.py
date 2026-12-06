"""SQLite 初期化 (WAL モード)・トランザクション管理・state KV。"""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS prices (
  pair TEXT NOT NULL, ts TEXT NOT NULL,
  open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
  PRIMARY KEY (pair, ts));
CREATE TABLE IF NOT EXISTS account (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  initial_balance REAL NOT NULL, balance REAL NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS positions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  pair TEXT NOT NULL, strategy TEXT NOT NULL, side TEXT NOT NULL,
  units INTEGER NOT NULL, entry_price REAL NOT NULL, entry_time TEXT NOT NULL,
  sl REAL NOT NULL, tp REAL NOT NULL, initial_sl REAL NOT NULL,
  atr_at_entry REAL NOT NULL, be_moved INTEGER NOT NULL DEFAULT 0,
  best_price REAL,
  swap_jpy REAL NOT NULL DEFAULT 0, margin_jpy REAL NOT NULL,
  score REAL, status TEXT NOT NULL DEFAULT 'OPEN',
  exit_price REAL, exit_time TEXT, exit_reason TEXT,
  pips REAL, realized_pl_jpy REAL, last_bar_ts TEXT);
CREATE INDEX IF NOT EXISTS idx_positions_status ON positions(status);
CREATE TABLE IF NOT EXISTS equity_history (
  ts TEXT PRIMARY KEY, balance REAL, unrealized_jpy REAL, equity REAL,
  margin_used REAL, margin_level REAL, open_positions INTEGER);
CREATE TABLE IF NOT EXISTS signals (
  ts TEXT NOT NULL, pair TEXT NOT NULL, prob_up REAL, expected_value REAL,
  strength_diff REAL, atr REAL, source TEXT, PRIMARY KEY (ts, pair));
CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT);
"""


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def to_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")


def from_iso(s: str) -> datetime:
    return datetime.fromisoformat(s).astimezone(timezone.utc)


class Database:
    def __init__(self, path: str):
        self.path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, timeout=30, check_same_thread=False,
                                    isolation_level=None)  # autocommit; 明示トランザクション
        self.conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self._depth = 0
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA busy_timeout=30000")
        self.conn.executescript(SCHEMA)

    def init_account(self, initial_balance: float) -> None:
        with self.transaction():
            row = self.conn.execute("SELECT id FROM account WHERE id=1").fetchone()
            if row is None:
                self.conn.execute(
                    "INSERT INTO account(id, initial_balance, balance, updated_at) VALUES (1, ?, ?, ?)",
                    (initial_balance, initial_balance, to_iso(utcnow())))

    @contextmanager
    def transaction(self):
        """ネスト可能なトランザクション (最外周のみ BEGIN/COMMIT)。"""
        with self._lock:
            outer = self._depth == 0
            if outer:
                self.conn.execute("BEGIN IMMEDIATE")
            self._depth += 1
            try:
                yield self.conn
            except BaseException:
                self._depth -= 1
                if outer:
                    self.conn.execute("ROLLBACK")
                raise
            else:
                self._depth -= 1
                if outer:
                    self.conn.execute("COMMIT")

    def execute(self, sql: str, params=()):
        with self._lock:
            return self.conn.execute(sql, params)

    def query(self, sql: str, params=()) -> list[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, params).fetchall()

    def get_state(self, key: str, default: str | None = None) -> str | None:
        row = self.query("SELECT value FROM state WHERE key=?", (key,))
        return row[0]["value"] if row else default

    def set_state(self, key: str, value: str) -> None:
        self.execute("INSERT OR REPLACE INTO state(key, value) VALUES (?, ?)", (key, str(value)))

    def close(self):
        with self._lock:
            self.conn.close()
