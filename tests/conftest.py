import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine" / "src"))

from broker_sim import Broker  # noqa: E402
from config import Settings  # noqa: E402
from database import Database  # noqa: E402

RATES = {"USDJPY": 150.0, "EURJPY": 162.0, "GBPJPY": 190.0, "AUDJPY": 99.0, "NZDJPY": 90.0,
         "CADJPY": 110.0, "CHFJPY": 170.0, "EURUSD": 1.08, "GBPUSD": 1.27, "AUDUSD": 0.66,
         "NZDUSD": 0.60, "USDCAD": 1.36, "USDCHF": 0.88, "EURGBP": 0.85, "EURAUD": 1.64}


@pytest.fixture
def settings(tmp_path):
    return Settings(db_path=str(tmp_path / "fx.db"), report_dir=str(tmp_path / "reports"))


@pytest.fixture
def db(settings):
    d = Database(settings.db_path)
    yield d
    d.close()


@pytest.fixture
def broker(db, settings):
    return Broker(db, settings)


@pytest.fixture
def rates():
    return dict(RATES)
