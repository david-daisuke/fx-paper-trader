"""yfinance 価格取得・スパイク異常値フィルタ・市場クローズ判定・合成データ。"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import CURRENCIES, PAIRS
from database import Database, to_iso

log = logging.getLogger(__name__)
NY = ZoneInfo("America/New_York")
COLS = ["open", "high", "low", "close"]


# ---------------------------------------------------------------- 取得
def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=COLS)
    df = df.rename(columns=str.lower)
    df = df[[c for c in COLS if c in df.columns]].copy()
    if len(df.columns) < 4:
        return pd.DataFrame(columns=COLS)
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    df.index = idx
    return df.astype(float)


def _extract(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=COLS)
    if isinstance(raw.columns, pd.MultiIndex):
        lv0 = raw.columns.get_level_values(0)
        sub = raw[ticker] if ticker in lv0 else raw.xs(ticker, axis=1, level=1)
    else:
        sub = raw
    return clean_bars(_normalize(sub))


def fetch_yfinance(pairs: list[str], period: str, interval: str, retries: int = 2) -> dict[str, pd.DataFrame]:
    """yfinance から複数ペアを取得し、ペア→OHLC DataFrame(UTC) を返す。

    threads=True だと yfinance 内部の tz キャッシュ(SQLite)がロック競合するため逐次取得し、
    欠落したペアは個別に再試行する。
    """
    import yfinance as yf

    out: dict[str, pd.DataFrame] = {p: pd.DataFrame(columns=COLS) for p in pairs}
    todo = list(pairs)
    for attempt in range(retries + 1):
        if not todo:
            break
        tickers = [PAIRS[p].yf_ticker for p in todo]
        try:
            raw = yf.download(tickers if len(tickers) > 1 else tickers[0], period=period, interval=interval,
                              group_by="ticker", auto_adjust=False, progress=False, threads=False)
        except Exception as e:  # noqa: BLE001
            log.warning("yfinance 例外 (試行%d): %s", attempt + 1, e)
            raw = None
        for p, t in zip(todo, tickers):
            try:
                out[p] = _extract(raw, t)
            except Exception as e:  # noqa: BLE001
                log.debug("抽出失敗 %s: %s", p, e)
        todo = [p for p in todo if out[p].empty]
        if todo:
            log.warning("取得できなかったペア (試行%d): %s", attempt + 1, todo)
    return out


# ---------------------------------------------------------------- 異常値フィルタ
def clean_bars(df: pd.DataFrame, window: int = 50, k_mad: float = 10.0,
               min_jump: float = 0.005, hard_jump: float = 0.03) -> pd.DataFrame:
    """NaN/非正値除去・高安補正・スパイク(単発の外れ値)除去。"""
    if df.empty:
        return df
    df = df.dropna(subset=COLS)
    df = df[(df[COLS] > 0).all(axis=1)].copy()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df["high"] = df[COLS].max(axis=1)
    df["low"] = df[COLS].min(axis=1)
    # 反復的に除去 (除去後に隣接リターンが変わるため)
    for _ in range(3):
        if len(df) < 3:
            break
        r = np.log(df["close"]).diff()
        med = r.rolling(window, min_periods=10).median()
        mad = (r - med).abs().rolling(window, min_periods=10).median()
        sigma = (1.4826 * mad).bfill().fillna(0)
        thresh = np.maximum(k_mad * sigma, min_jump)
        spike = (r.abs() > thresh) | (r.abs() > hard_jump)
        # 単発スパイク: 次のリターンが逆方向に大きく戻る or 絶対閾値超え
        r_next = r.shift(-1)
        revert = (np.sign(r) != np.sign(r_next)) & (r_next.abs() > 0.5 * r.abs())
        bad = (spike & (revert | (r.abs() > hard_jump))).fillna(False)
        bad &= ~bad.shift(1, fill_value=False)  # スパイク直後の「戻り」バーは残す
        if not bad.any():
            break
        df = df[~bad]
    return df


# ---------------------------------------------------------------- 市場時間
def is_weekend_closed(now_utc: datetime) -> bool:
    """NY時間 金曜17:00〜日曜17:00 はクローズ (DST自動追随)。"""
    ny = now_utc.astimezone(NY)
    wd, h = ny.weekday(), ny.hour  # Mon=0
    if wd == 4 and h >= 17:
        return True
    if wd == 5:
        return True
    if wd == 6 and h < 17:
        return True
    return False


def is_stale(last_ts: datetime | None, now_utc: datetime, minutes: int) -> bool:
    if last_ts is None:
        return True
    return (now_utc - last_ts) > timedelta(minutes=minutes)


def is_market_closed(now_utc: datetime, last_ts: datetime | None = None,
                     stale_minutes: int | None = None) -> bool:
    if is_weekend_closed(now_utc):
        return True
    if stale_minutes is not None and is_stale(last_ts, now_utc, stale_minutes):
        return True
    return False


# ---------------------------------------------------------------- DB 入出力
def store_bars(db: Database, pair: str, df: pd.DataFrame) -> int:
    if df.empty:
        return 0
    rows = [(pair, to_iso(ts.to_pydatetime()), float(r.open), float(r.high), float(r.low), float(r.close))
            for ts, r in df.iterrows()]
    with db.transaction() as c:
        c.executemany("INSERT OR REPLACE INTO prices(pair, ts, open, high, low, close) VALUES (?,?,?,?,?,?)", rows)
    return len(rows)


def load_bars(db: Database, pair: str, limit: int | None = None) -> pd.DataFrame:
    sql = "SELECT ts, open, high, low, close FROM prices WHERE pair=? ORDER BY ts DESC"
    params: tuple = (pair,)
    if limit:
        sql += " LIMIT ?"
        params = (pair, limit)
    rows = db.query(sql, params)
    if not rows:
        return pd.DataFrame(columns=COLS)
    df = pd.DataFrame([dict(r) for r in rows])
    df.index = pd.to_datetime(df.pop("ts"), utc=True)
    return df.sort_index()


def latest_rates(bars: dict[str, pd.DataFrame]) -> dict[str, float]:
    return {p: float(df["close"].iloc[-1]) for p, df in bars.items() if not df.empty}


# ---------------------------------------------------------------- 合成データ
_USD_VALUE = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "AUD": 0.66, "NZD": 0.60,
              "CAD": 0.73, "CHF": 1.13, "JPY": 1 / 150.0}


def synthetic_bars(pairs: list[str], n: int = 3000, end: datetime | None = None,
                   seed: int = 42, freq_min: int = 5, vol: float = 0.0006) -> dict[str, pd.DataFrame]:
    """通貨ファクターモデルでクロス整合な5分足を生成 (オフライン検証・テスト用)。"""
    rng = np.random.default_rng(seed)
    end = (end or datetime.now(timezone.utc)).replace(second=0, microsecond=0)
    end = end - timedelta(minutes=end.minute % freq_min)
    idx = pd.date_range(end=end, periods=n, freq=f"{freq_min}min", tz="UTC")
    sub = 5
    # 各通貨の対USD対数価値 (USDは0固定)。弱いトレンド成分を持たせる
    paths = {}
    for c in CURRENCIES:
        if c == "USD":
            paths[c] = np.zeros(n * sub)
            continue
        drift = np.cumsum(rng.normal(0, vol * 0.05, n * sub))
        noise = rng.normal(0, vol / np.sqrt(sub), n * sub)
        paths[c] = np.log(_USD_VALUE[c]) + np.cumsum(noise + drift * 0.002)
    out = {}
    for p in pairs:
        b, q = p[:3], p[3:]
        lp = (paths[b] - paths[q]).reshape(n, sub)
        px = np.exp(lp)
        opens = np.r_[px[0, 0], px[:-1, -1]]
        df = pd.DataFrame({"open": opens, "high": np.maximum(px.max(1), opens),
                           "low": np.minimum(px.min(1), opens), "close": px[:, -1]}, index=idx)
        out[p] = df
    return out
