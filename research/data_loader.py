"""複数年OHLCVデータ取得・`data/raw/` キャッシュ・`published_at`（足確定時刻）管理ローダー。

特徴:
- 主要通貨ペア（USDJPY, EURUSD, AUDJPY, GBPJPY, CADJPY 等）の 1d / 4h / 1h / 15m に対応。
- すべてのバーに `published_at = bar_open_ts + timeframe_delta` を付与し、
  未確定バーや未来バーの参照（Look-ahead bias）を `slice_as_of()` で構造的に遮断する。
- `data/raw/{pair}_{timeframe}.parquet` へ自動キャッシュし、2回目以降は差分マージまたは即時読込を行う。
"""
from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ENGINE_SRC = ROOT / "engine" / "src"
if str(ENGINE_SRC) not in sys.path:
    sys.path.insert(0, str(ENGINE_SRC))

from config import PAIRS  # noqa: E402
from market_data import clean_bars  # noqa: E402

log = logging.getLogger(__name__)

MAJOR_PAIRS: tuple[str, ...] = ("USDJPY", "EURUSD", "AUDJPY", "GBPJPY", "CADJPY")

TIMEFRAME_DELTA: dict[str, pd.Timedelta] = {
    "5m": pd.Timedelta(minutes=5),
    "15m": pd.Timedelta(minutes=15),
    "1h": pd.Timedelta(hours=1),
    "4h": pd.Timedelta(hours=4),
    "1d": pd.Timedelta(days=1),
}

# yfinance のサーバー側取得上限日数（1dは10年以上取得可能、1hは729日上限、15mは59日上限）
YF_MAX_DAYS: dict[str, int] = {
    "15m": 58,
    "1h": 728,
    "1d": 3652,
}

OHLCV_COLS = ["open", "high", "low", "close", "volume"]
ALL_COLS = OHLCV_COLS + ["published_at"]


def ensure_utc(ts: datetime | pd.Timestamp) -> pd.Timestamp:
    """任意の datetime / Timestamp を UTC の pd.Timestamp に統一する。"""
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def attach_published_at(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """バー開始時刻インデックスから足確定時刻 `published_at` 列を付与して整形する。"""
    if timeframe not in TIMEFRAME_DELTA:
        raise ValueError(f"未対応の時間足です: {timeframe}")
    if df is None or df.empty:
        empty = pd.DataFrame(columns=ALL_COLS)
        empty.index = pd.DatetimeIndex([], tz="UTC", name="ts")
        return empty

    out = df.copy()
    idx = pd.DatetimeIndex(out.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    idx.freq = None
    out.index = idx.rename("ts")
    out = out[~out.index.duplicated(keep="last")].sort_index()

    if "volume" not in out.columns:
        out["volume"] = 0.0
    for c in OHLCV_COLS:
        out[c] = pd.to_numeric(out[c], errors="coerce")
    out["volume"] = out["volume"].fillna(0.0)
    out = out.dropna(subset=["open", "high", "low", "close"])
    out = out[(out[["open", "high", "low", "close"]] > 0).all(axis=1)]
    out["high"] = out[["open", "high", "low", "close"]].max(axis=1)
    out["low"] = out[["open", "high", "low", "close"]].min(axis=1)

    # 足が完全に閉じて利用可能になる確定時刻
    out["published_at"] = out.index + TIMEFRAME_DELTA[timeframe]
    return out[ALL_COLS]


def slice_as_of(df: pd.DataFrame, as_of: datetime | pd.Timestamp) -> pd.DataFrame:
    """時刻 `as_of` 時点で確定済み（`published_at <= as_of`）のバーのみを厳格抽出する。"""
    if df.empty:
        return df.copy()
    cutoff = ensure_utc(as_of)
    if "published_at" not in df.columns:
        raise KeyError("DataFrame に published_at 列が存在しません。")
    mask = df["published_at"] <= cutoff
    return df.loc[mask].copy()


def resample_ohlcv(df_1h: pd.DataFrame, target_tf: str = "4h") -> pd.DataFrame:
    """1時間足から4時間足等を因果的にリサンプルし、確定時刻 `published_at` を再計算する。"""
    if df_1h.empty:
        return attach_published_at(df_1h, target_tf)
    agg = (
        df_1h[OHLCV_COLS]
        .resample(target_tf, closed="left", label="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna(subset=["open", "high", "low", "close"])
    )
    return attach_published_at(agg, target_tf)


def _normalize_yf_raw(raw: pd.DataFrame, ticker: str, timeframe: str) -> pd.DataFrame:
    """yfinance の戻り値 DataFrame を単一ペアのクレンジング済み OHLCV+published_at に変換する。"""
    if raw is None or raw.empty:
        return attach_published_at(pd.DataFrame(), timeframe)
    if isinstance(raw.columns, pd.MultiIndex):
        lv0 = raw.columns.get_level_values(0)
        lv1 = raw.columns.get_level_values(1)
        if ticker in lv0:
            sub = raw[ticker].copy()
        elif ticker in lv1:
            sub = raw.xs(ticker, axis=1, level=1).copy()
        else:
            sub = raw.droplevel(1, axis=1).copy()
    else:
        sub = raw.copy()

    sub = sub.rename(columns=str.lower)
    req = ["open", "high", "low", "close"]
    if not all(c in sub.columns for c in req):
        return attach_published_at(pd.DataFrame(), timeframe)
    vol = sub["volume"].copy() if "volume" in sub.columns else pd.Series(0.0, index=sub.index)
    # 既存の MAD スパイク異常値除去を適用（日足は急変閾値を緩める）
    hard_jump = 0.08 if timeframe == "1d" else 0.05 if timeframe in ("1h", "4h") else 0.03
    cleaned = clean_bars(sub[req].copy(), hard_jump=hard_jump)
    cleaned["volume"] = vol.reindex(cleaned.index).fillna(0.0)
    return attach_published_at(cleaned, timeframe)


class HistoricalDataLoader:
    """複数年OHLCVデータを `yfinance` から取得し `data/raw/` に Parquet キャッシュするローダー。"""

    def __init__(self, cache_dir: str | Path | None = None):
        self.cache_dir = Path(cache_dir) if cache_dir else (ROOT / "data" / "raw")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def cache_path(self, pair: str, timeframe: str) -> Path:
        return self.cache_dir / f"{pair}_{timeframe}.parquet"

    def _read_cache(self, path: Path, timeframe: str) -> pd.DataFrame:
        if not path.exists():
            return attach_published_at(pd.DataFrame(), timeframe)
        df = pd.read_parquet(path)
        return attach_published_at(df, timeframe)

    def _write_cache(self, df: pd.DataFrame, path: Path) -> None:
        if not df.empty:
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(path, index=True)

    def _fetch_yf_chunks(
        self,
        pair: str,
        timeframe: str,
        years: float,
        end_utc: datetime | None = None,
    ) -> pd.DataFrame:
        """yfinance の期間制限に合わせて最適取得（通常は高速な period 指定、過去日付指定時はチャンク取得）して返す。"""
        import yfinance as yf

        ticker = PAIRS[pair].yf_ticker if pair in PAIRS else f"{pair}=X"
        req_days = int(round(years * 365.25))
        max_days = YF_MAX_DAYS.get(timeframe, req_days)

        # 最新時点までの取得は yfinance のサーバー時刻基準 `period` 指定が最速かつ最大本数を取得できる
        if end_utc is None:
            if timeframe == "1d":
                period_arg = f"{max(1, min(10, int(round(years))))}y"
            elif timeframe == "1h":
                period_arg = f"{min(req_days, 730)}d"
            elif timeframe == "15m":
                period_arg = f"{min(req_days, 60)}d"
            else:
                period_arg = f"{min(req_days, max_days)}d"
            try:
                raw = yf.download(
                    ticker,
                    period=period_arg,
                    interval=timeframe,
                    auto_adjust=False,
                    progress=False,
                    threads=False,
                )
                norm = _normalize_yf_raw(raw, ticker, timeframe)
                if not norm.empty:
                    return norm
            except Exception as exc:  # noqa: BLE001
                log.warning("yfinance period取得失敗 %s %s (%s): %s", pair, timeframe, period_arg, exc)

        end_dt = (end_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
        if req_days > max_days:
            log.info(
                "%s %s: 要求 %d 日に対し yfinance 上限 %d 日分を取得します",
                pair, timeframe, req_days, max_days,
            )
        span_days = min(req_days, max_days)
        start_utc = end_dt - timedelta(days=span_days)

        chunk_days = 360 if timeframe == "1h" else 28 if timeframe == "15m" else span_days + 5
        frames: list[pd.DataFrame] = []
        cur_start = start_utc
        while cur_start < end_dt:
            cur_end = min(cur_start + timedelta(days=chunk_days), end_dt + timedelta(days=1))
            try:
                raw = yf.download(
                    ticker,
                    start=cur_start.strftime("%Y-%m-%d"),
                    end=cur_end.strftime("%Y-%m-%d"),
                    interval=timeframe,
                    auto_adjust=False,
                    progress=False,
                    threads=False,
                )
                norm = _normalize_yf_raw(raw, ticker, timeframe)
                if not norm.empty:
                    frames.append(norm)
            except Exception as exc:  # noqa: BLE001
                log.warning("yfinance チャンク取得失敗 %s %s (%s〜%s): %s", pair, timeframe, cur_start.date(), cur_end.date(), exc)
            cur_start = cur_end - timedelta(days=1) if cur_end < end_dt else end_dt

        if not frames:
            return attach_published_at(pd.DataFrame(), timeframe)
        merged = pd.concat(frames).sort_index()
        merged = merged[~merged.index.duplicated(keep="last")]
        return attach_published_at(merged, timeframe)

    def load_pair(
        self,
        pair: str,
        timeframe: str = "1h",
        years: float = 10.0,
        refresh: bool = False,
        end_utc: datetime | None = None,
    ) -> pd.DataFrame:
        """単一ペアの複数年OHLCVを取得（またはキャッシュ読込）して返す。"""
        if timeframe not in TIMEFRAME_DELTA:
            raise ValueError(f"未対応の timeframe: {timeframe}")
        cpath = self.cache_path(pair, timeframe)

        cached = self._read_cache(cpath, timeframe)
        if not cached.empty and not refresh:
            return cached

        if timeframe == "4h":
            # yfinance には 4h 足が直接存在しないため 1h 足を取得・キャッシュしてから因果リサンプルする
            base_1h = self.load_pair(pair, timeframe="1h", years=years, refresh=refresh, end_utc=end_utc)
            df_4h = resample_ohlcv(base_1h, "4h")
            if not cached.empty:
                df_4h = attach_published_at(pd.concat([cached, df_4h]), "4h")
            self._write_cache(df_4h, cpath)
            return df_4h

        fetched = self._fetch_yf_chunks(pair, timeframe, years=years, end_utc=end_utc)
        if not cached.empty and not fetched.empty:
            combined = attach_published_at(pd.concat([cached, fetched]), timeframe)
        elif not fetched.empty:
            combined = fetched
        else:
            combined = cached

        self._write_cache(combined, cpath)
        return combined

    def load_many(
        self,
        pairs: list[str] | tuple[str, ...] = MAJOR_PAIRS,
        timeframe: str = "1h",
        years: float = 10.0,
        refresh: bool = False,
    ) -> dict[str, pd.DataFrame]:
        """複数ペアの OHLCV+published_at を一括取得して辞書で返す。"""
        return {
            p: self.load_pair(p, timeframe=timeframe, years=years, refresh=refresh)
            for p in pairs
        }

    def summarize(self, data: dict[str, pd.DataFrame]) -> list[dict]:
        """生データを直接開かずに件数・期間・欠損有無を確認するための要約辞書リストを返す。"""
        rows = []
        for pair, df in data.items():
            if df.empty:
                rows.append({"pair": pair, "bars": 0, "start": None, "end": None, "last_published_at": None})
            else:
                rows.append({
                    "pair": pair,
                    "bars": int(len(df)),
                    "start": str(df.index[0]),
                    "end": str(df.index[-1]),
                    "last_published_at": str(df["published_at"].iloc[-1]),
                })
        return rows


def synthetic_multiyear_bars(
    pairs: list[str] | tuple[str, ...] = MAJOR_PAIRS,
    timeframe: str = "1h",
    n_bars: int = 4000,
    seed: int = 42,
    start_utc: datetime | None = None,
) -> dict[str, pd.DataFrame]:
    """オフライン単体テスト用にクロスレート整合かつ `published_at` 付きの複数年OHLCVを生成する。"""
    delta = TIMEFRAME_DELTA[timeframe]
    rng = np.random.default_rng(seed)
    start = ensure_utc(start_utc or datetime(2020, 1, 1, 0, 0, tzinfo=timezone.utc))
    idx = pd.date_range(start=start, periods=n_bars, freq=delta, tz="UTC")

    usd_val = {
        "USD": 1.0, "EUR": 1.08, "GBP": 1.27, "AUD": 0.66,
        "NZD": 0.60, "CAD": 0.73, "CHF": 1.13, "JPY": 1.0 / 150.0,
    }
    currencies = sorted({p[:3] for p in pairs} | {p[3:] for p in pairs} | {"USD", "JPY"})
    vol = 0.0020 if timeframe == "1h" else 0.0040 if timeframe == "4h" else 0.0075
    sub = 4
    paths: dict[str, np.ndarray] = {}
    for c in currencies:
        if c == "USD":
            paths[c] = np.zeros(n_bars * sub)
            continue
        # レジーム変化のあるドリフト＋ノイズ
        regime = np.sin(np.linspace(0, 12 * np.pi, n_bars * sub) + rng.uniform(0, 2 * np.pi)) * (vol * 0.08)
        noise = rng.normal(0, vol / np.sqrt(sub), n_bars * sub)
        paths[c] = np.log(usd_val.get(c, 1.0)) + np.cumsum(noise + regime)

    out: dict[str, pd.DataFrame] = {}
    for p in pairs:
        b, q = p[:3], p[3:]
        lp = (paths[b] - paths[q]).reshape(n_bars, sub)
        px = np.exp(lp)
        opens = np.r_[px[0, 0], px[:-1, -1]]
        raw_df = pd.DataFrame(
            {
                "open": opens,
                "high": np.maximum(px.max(axis=1), opens),
                "low": np.minimum(px.min(axis=1), opens),
                "close": px[:, -1],
                "volume": rng.integers(100, 5000, size=n_bars).astype(float),
            },
            index=idx,
        )
        out[p] = attach_published_at(raw_df, timeframe)
    return out
