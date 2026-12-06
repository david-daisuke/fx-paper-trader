"""pytest 共通フィクスチャ（テスト用の一時DB・設定・仮想ブローカー・固定為替レート）を定義するファイル。

各テスト関数が引数に `settings`, `db`, `broker`, `rates` と書くだけで、
本番データ（`data/fx.db`）には一切触れない「使い捨ての一時環境」が毎回まっさらな状態で自動準備されます。
"""
import sys
from pathlib import Path

import pytest

# テストコードから `engine/src/` 配下のモジュールを直接 import できるよう検索パスへ追加
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine" / "src"))

from broker_sim import Broker  # noqa: E402
from config import Settings  # noqa: E402
from database import Database  # noqa: E402

# テスト全体で使う15通貨ペアの基準レート（手計算で検算しやすいキリの良い数値に設定）
RATES = {"USDJPY": 150.0, "EURJPY": 162.0, "GBPJPY": 190.0, "AUDJPY": 99.0, "NZDJPY": 90.0,
         "CADJPY": 110.0, "CHFJPY": 170.0, "EURUSD": 1.08, "GBPUSD": 1.27, "AUDUSD": 0.66,
         "NZDUSD": 0.60, "USDCAD": 1.36, "USDCHF": 0.88, "EURGBP": 0.85, "EURAUD": 1.64}


@pytest.fixture
def settings(tmp_path):
    """テストごとに独立した一時フォルダ（`tmp_path`）を使う `Settings` を返す。"""
    return Settings(db_path=str(tmp_path / "fx.db"), report_dir=str(tmp_path / "reports"))


@pytest.fixture
def db(settings):
    """一時ファイル上に初期化された SQLite `Database` を返し、テスト終了後に自動で close する。"""
    d = Database(settings.db_path)
    yield d
    d.close()


@pytest.fixture
def broker(db, settings):
    """初期残高1,700万円で初期化されたテスト用 `Broker` を返す。"""
    return Broker(db, settings)


@pytest.fixture
def rates():
    """テスト用の基準レート辞書のコピーを返す（テスト内で一部書き換えても他テストに影響しない）。"""
    return dict(RATES)
