"""Docker HEALTHCHECK 用スクリプト: SQLite DB の heartbeat 更新時刻を検査する。"""
from __future__ import annotations

import datetime as dt
import os
import sqlite3
import sys


def main() -> int:
    """DB 内の `heartbeat` が `POLL_INTERVAL_SEC * 3 + 120` 秒以内であれば正常 (0) を返す。"""
    db_path = os.environ.get("DB_PATH", "/app/data/fx.db")
    max_age = 3 * int(os.environ.get("POLL_INTERVAL_SEC", "300")) + 120

    try:
        conn = sqlite3.connect(db_path, timeout=5)
        row = conn.execute("SELECT value FROM state WHERE key='heartbeat'").fetchone()
        conn.close()
    except sqlite3.OperationalError:
        # Windows Docker バインドマウント上の WAL 共有メモリ競合時は immutable 読み取り専用で参照
        conn = sqlite3.connect(f"file:{db_path}?mode=ro&immutable=1", uri=True)
        row = conn.execute("SELECT value FROM state WHERE key='heartbeat'").fetchone()
        conn.close()

    if not row or not row[0]:
        return 1

    hb = dt.datetime.fromisoformat(row[0])
    if hb.tzinfo is None:
        hb = hb.replace(tzinfo=dt.timezone.utc)
    age = (dt.datetime.now(dt.timezone.utc) - hb).total_seconds()
    return 0 if age < max_age else 1


if __name__ == "__main__":
    sys.exit(main())
