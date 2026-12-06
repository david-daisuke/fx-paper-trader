"""通貨ペア設定・疑似スプレッド・スワップ定数・環境変数設定。"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PairSpec:
    symbol: str          # 例: "USDJPY"
    spread_pips: float   # 疑似スプレッド(pips)
    swap_long: float     # 1万通貨・1日あたりの円 (買い)
    swap_short: float    # 1万通貨・1日あたりの円 (売り)

    @property
    def base(self) -> str:
        return self.symbol[:3]

    @property
    def quote(self) -> str:
        return self.symbol[3:]

    @property
    def pip_size(self) -> float:
        return 0.01 if self.quote == "JPY" else 0.0001

    @property
    def spread(self) -> float:
        return self.spread_pips * self.pip_size

    @property
    def yf_ticker(self) -> str:
        return f"{self.symbol}=X"


# スワップは参考値の定数 (実際の金利差に応じて調整すること)
_PAIR_LIST = [
    PairSpec("USDJPY", 0.2, 150, -180),
    PairSpec("EURJPY", 0.5, 120, -150),
    PairSpec("GBPJPY", 1.0, 180, -210),
    PairSpec("AUDJPY", 0.6, 80, -110),
    PairSpec("NZDJPY", 1.0, 70, -100),
    PairSpec("CADJPY", 1.2, 90, -120),
    PairSpec("CHFJPY", 1.5, -30, 5),
    PairSpec("EURUSD", 0.3, -110, 80),
    PairSpec("GBPUSD", 0.8, -60, 30),
    PairSpec("AUDUSD", 0.5, -80, 50),
    PairSpec("NZDUSD", 1.0, -90, 60),
    PairSpec("USDCAD", 1.0, 40, -70),
    PairSpec("USDCHF", 1.2, 120, -150),
    PairSpec("EURGBP", 0.9, -50, 20),
    PairSpec("EURAUD", 1.4, -40, 10),
]
PAIRS: dict[str, PairSpec] = {p.symbol: p for p in _PAIR_LIST}
CURRENCIES = ["USD", "EUR", "JPY", "GBP", "AUD", "NZD", "CAD", "CHF"]
STRATEGIES = ("SCALP", "SWING")


def _env(name: str, default, cast=str):
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return cast(v)


@dataclass
class Settings:
    initial_balance: float = 17_000_000
    lot_size: float = 0.10
    lot_units: int = 100_000
    leverage: float = 25
    poll_interval_sec: int = 300
    yf_interval: str = "5m"
    yf_period: str = "1mo"
    retrain_interval_hours: float = 24
    min_train_samples: int = 2000
    score_threshold: float = 0.55
    max_positions_per_strategy: int = 5
    scalp_tp_atr: float = 1.5
    scalp_sl_atr: float = 1.0
    scalp_be_trigger_atr: float = 0.7
    scalp_max_hold_bars: int = 24
    swing_tp_atr: float = 6.0
    swing_sl_atr: float = 4.0
    swing_be_trigger_atr: float = 3.0
    swing_trail_atr: float = 3.0
    swing_max_hold_days: float = 5
    max_spread_atr_ratio: float = 0.3
    losscut_level: float = 0.5
    swap_hour_jst: int = 7
    daily_report_hour_jst: int = 7
    stale_minutes: int = 30
    db_path: str = "/app/data/fx.db"
    report_dir: str = "/app/reports"
    model_path: str = ""
    allow_synthetic: bool = False
    pairs: dict = field(default_factory=lambda: dict(PAIRS))

    @property
    def units(self) -> int:
        return int(round(self.lot_size * self.lot_units))

    def __post_init__(self):
        if not self.model_path:
            self.model_path = str(Path(self.db_path).parent / "model.txt")

    @classmethod
    def from_env(cls) -> "Settings":
        b = lambda s: str(s).strip().lower() in ("1", "true", "yes", "on")
        return cls(
            initial_balance=_env("INITIAL_BALANCE", 17_000_000, float),
            lot_size=_env("LOT_SIZE", 0.10, float),
            lot_units=_env("LOT_UNITS", 100_000, int),
            leverage=_env("LEVERAGE", 25, float),
            poll_interval_sec=_env("POLL_INTERVAL_SEC", 300, int),
            yf_interval=_env("YF_INTERVAL", "5m"),
            yf_period=_env("YF_PERIOD", "1mo"),
            retrain_interval_hours=_env("RETRAIN_INTERVAL_HOURS", 24, float),
            min_train_samples=_env("MIN_TRAIN_SAMPLES", 2000, int),
            score_threshold=_env("SCORE_THRESHOLD", 0.55, float),
            max_positions_per_strategy=_env("MAX_POSITIONS_PER_STRATEGY", 5, int),
            scalp_tp_atr=_env("SCALP_TP_ATR", 1.5, float),
            scalp_sl_atr=_env("SCALP_SL_ATR", 1.0, float),
            scalp_be_trigger_atr=_env("SCALP_BE_TRIGGER_ATR", 0.7, float),
            scalp_max_hold_bars=_env("SCALP_MAX_HOLD_BARS", 24, int),
            swing_tp_atr=_env("SWING_TP_ATR", 6.0, float),
            swing_sl_atr=_env("SWING_SL_ATR", 4.0, float),
            swing_be_trigger_atr=_env("SWING_BE_TRIGGER_ATR", 3.0, float),
            swing_trail_atr=_env("SWING_TRAIL_ATR", 3.0, float),
            swing_max_hold_days=_env("SWING_MAX_HOLD_DAYS", 5, float),
            losscut_level=_env("LOSSCUT_LEVEL", 0.5, float),
            swap_hour_jst=_env("SWAP_HOUR_JST", 7, int),
            daily_report_hour_jst=_env("DAILY_REPORT_HOUR_JST", 7, int),
            stale_minutes=_env("STALE_MINUTES", 30, int),
            db_path=_env("DB_PATH", "/app/data/fx.db"),
            report_dir=_env("REPORT_DIR", "/app/reports"),
            model_path=_env("MODEL_PATH", ""),
            allow_synthetic=b(_env("ALLOW_SYNTHETIC", "0")),
        )


def quote_to_jpy(quote: str, rates: dict[str, float]) -> float:
    """決済通貨1単位あたりの円。rates はペア→mid。"""
    if quote == "JPY":
        return 1.0
    key = f"{quote}JPY"
    if key in rates and rates[key] > 0:
        return rates[key]
    inv = f"JPY{quote}"
    if inv in rates and rates[inv] > 0:
        return 1.0 / rates[inv]
    raise KeyError(f"円換算レートがありません: {quote}")
