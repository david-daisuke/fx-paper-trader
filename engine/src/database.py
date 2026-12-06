"""SQLite データベースの初期化（WAL モード）・トランザクション管理・状態保存（Key-Value）を担うモジュール。

コンテナを再起動しても口座残高・保有ポジション・学習時刻などが消えないよう、
すべての永続データを1つの SQLite ファイル（デフォルト `/app/data/fx.db`）に保存します。
また、エンジンが書き込み中にダッシュボードが同時に読み取ってもロックエラーになりにくいよう、
SQLite の WAL（Write-Ahead Logging）モードを有効化しています。
"""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

# データベース起動時に自動作成されるテーブル定義（すでに存在する場合は何もしない）
SCHEMA = """
-- 1. 通貨ペアごとの5分足価格（OHLC: 始値・高値・安値・終値）
CREATE TABLE IF NOT EXISTS prices (
  pair TEXT NOT NULL, ts TEXT NOT NULL,
  open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
  PRIMARY KEY (pair, ts));

-- 2. 口座情報（id=1 の1行だけを常に保持し、初期残高と現在の確定残高を記録）
CREATE TABLE IF NOT EXISTS account (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  initial_balance REAL NOT NULL, balance REAL NOT NULL, updated_at TEXT NOT NULL);

-- 3. ポジション（未決済の建玉 status='OPEN' と、決済済みの取引履歴 status='CLOSED' の両方を管理）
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

-- 4. 有効証拠金（資産残高＋含み損益）の時系列履歴（グラフ描画や最大ドローダウン計算に使用）
CREATE TABLE IF NOT EXISTS equity_history (
  ts TEXT PRIMARY KEY, balance REAL, unrealized_jpy REAL, equity REAL,
  margin_used REAL, margin_level REAL, open_positions INTEGER);

-- 5. 各サイクルでモデルが出力した通貨ペアごとの予測確率・期待値の履歴
CREATE TABLE IF NOT EXISTS signals (
  ts TEXT NOT NULL, pair TEXT NOT NULL, prob_up REAL, expected_value REAL,
  strength_diff REAL, atr REAL, source TEXT, PRIMARY KEY (ts, pair));

-- 6. システムの内部状態（最終スワップ付与日・最終学習時刻・死活監視 heartbeat など）を保存する Key-Value 表
CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT);
"""


def utcnow() -> datetime:
    """現在の UTC（協定世界時）の datetime オブジェクトを返す。"""
    return datetime.now(timezone.utc)


def to_iso(dt: datetime) -> str:
    """datetime を UTC に統一した ISO 8601 形式の文字列（例: '2026-12-01T00:00:00+00:00'）へ変換する。

    DB内の時刻をすべて UTC の同じ書式に揃えることで、文字列の大小比較でも正しく時系列順になります。
    """
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")


def from_iso(s: str) -> datetime:
    """DBに保存された ISO 8601 文字列を UTC の datetime オブジェクトへ戻す。"""
    return datetime.fromisoformat(s).astimezone(timezone.utc)


class Database:
    """SQLite 接続をラップし、スレッドセーフなクエリ実行とネスト可能なトランザクションを提供するクラス。"""

    def __init__(self, path: str):
        self.path = path
        # インメモリDB（":memory:"）以外なら、親フォルダを自動作成する
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None（自動コミット）にし、トランザクション境界を自前で明示制御する
        self.conn = sqlite3.connect(path, timeout=30, check_same_thread=False,
                                    isolation_level=None)
        # カラム名（row["balance"] のような辞書風アクセス）で値を取り出せるようにする
        self.conn.row_factory = sqlite3.Row
        # 同一プロセス内の複数スレッドから呼ばれても安全にするための再入可能ロック
        self._lock = threading.RLock()
        self._depth = 0
        # WALモード: 読み取りと書き込みを並行しやすくなり、クラッシュ耐性も高い
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        # 別プロセス（ダッシュボード等）が一時的にDBを掴んでいても最大30秒待機する
        self.conn.execute("PRAGMA busy_timeout=30000")
        self.conn.executescript(SCHEMA)

    def init_account(self, initial_balance: float) -> None:
        """口座レコード（id=1）が未作成のときだけ初期残高で作成する（2回目以降の起動では上書きしない）。"""
        with self.transaction():
            row = self.conn.execute("SELECT id FROM account WHERE id=1").fetchone()
            if row is None:
                self.conn.execute(
                    "INSERT INTO account(id, initial_balance, balance, updated_at) VALUES (1, ?, ?, ?)",
                    (initial_balance, initial_balance, to_iso(utcnow())))

    @contextmanager
    def transaction(self):
        """複数のDB更新をひとまとめにするトランザクション（途中でエラーが起きたらすべて元に戻す）。

        `with db.transaction():` の中にさらに `with db.transaction():` が入っても（ネストしても）、
        一番外側のブロックだけで `BEGIN IMMEDIATE` と `COMMIT` / `ROLLBACK` を実行する安全な仕組みです。
        """
        with self._lock:
            outer = self._depth == 0
            if outer:
                # BEGIN IMMEDIATE で書き込みロックを先に確保し、途中の競合を防ぐ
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
        """INSERT / UPDATE / DELETE などの更新系SQLを1文実行する。"""
        with self._lock:
            return self.conn.execute(sql, params)

    def query(self, sql: str, params=()) -> list[sqlite3.Row]:
        """SELECT 文を実行し、結果の全行をリストで返す。"""
        with self._lock:
            return self.conn.execute(sql, params).fetchall()

    def get_state(self, key: str, default: str | None = None) -> str | None:
        """`state` テーブルから指定キーの設定値・状態文字列を取得する（無ければ `default`）。"""
        row = self.query("SELECT value FROM state WHERE key=?", (key,))
        return row[0]["value"] if row else default

    def set_state(self, key: str, value: str) -> None:
        """`state` テーブルに指定キーの値を保存（既存なら上書き）する。"""
        self.execute("INSERT OR REPLACE INTO state(key, value) VALUES (?, ?)", (key, str(value)))

    def close(self):
        """データベース接続を閉じる。"""
        with self._lock:
            self.conn.close()
