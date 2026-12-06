"""8通貨相対強弱スコア・ATR(14)・ボラティリティ・モデル特徴量。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import CURRENCIES

FEATURE_COLS = ["ret_1", "ret_3", "ret_12", "ret_48", "str_diff_12", "str_diff_48",
                "str_base_12", "str_quote_12", "atr_pct", "vol20", "z_sma20", "rsi14",
                "hour_sin", "hour_cos"]
HORIZON = 12  # 1時間先 (5分足)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Wilder 平滑 ATR。初期値は最初の n 本の TR 単純平均。"""
    h, l, c = df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
    m = len(df)
    out = np.full(m, np.nan)
    if m == 0:
        return pd.Series(out, index=df.index)
    prev = np.r_[np.nan, c[:-1]]
    tr = np.nanmax(np.vstack([h - l, np.abs(h - prev), np.abs(l - prev)]), axis=0)
    if m >= n:
        out[n - 1] = tr[:n].mean()
        for i in range(n, m):
            out[i] = out[i - 1] + (tr[i] - out[i - 1]) / n
    return pd.Series(out, index=df.index, name="atr")


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def align_closes(bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    closes = pd.DataFrame({p: df["close"] for p, df in bars.items() if not df.empty})
    return closes.sort_index().ffill()


def currency_strength(closes: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """S_c = mean_{p∋c} s_{c,p} · ln(C_t / C_{t-L})"""
    rets = np.log(closes / closes.shift(lookback))
    out = {}
    for c in CURRENCIES:
        parts = []
        for p in rets.columns:
            if p[:3] == c:
                parts.append(rets[p])
            elif p[3:] == c:
                parts.append(-rets[p])
        out[c] = pd.concat(parts, axis=1).mean(axis=1) if parts else pd.Series(0.0, index=rets.index)
    return pd.DataFrame(out)


def pair_features(pair: str, df: pd.DataFrame, s12: pd.DataFrame, s48: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]
    lc = np.log(c)
    a = atr(df)
    f = pd.DataFrame(index=df.index)
    f["close"] = c
    f["atr"] = a
    for k in (1, 3, 12, 48):
        f[f"ret_{k}"] = lc.diff(k)
    b, q = pair[:3], pair[3:]
    s12r, s48r = s12.reindex(df.index).ffill(), s48.reindex(df.index).ffill()
    f["str_base_12"] = s12r[b]
    f["str_quote_12"] = s12r[q]
    f["str_diff_12"] = s12r[b] - s12r[q]
    f["str_diff_48"] = s48r[b] - s48r[q]
    f["atr_pct"] = a / c
    f["vol20"] = lc.diff().rolling(20).std()
    f["z_sma20"] = (c - c.rolling(20).mean()) / a
    f["rsi14"] = rsi(c)
    hours = df.index.hour + df.index.minute / 60.0
    f["hour_sin"] = np.sin(2 * np.pi * hours / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hours / 24)
    f["fwd_ret"] = lc.shift(-HORIZON) - lc
    f["pair"] = pair
    return f


def build_features(bars: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    closes = align_closes(bars)
    if closes.empty:
        return {}
    s12, s48 = currency_strength(closes, 12), currency_strength(closes, 48)
    return {p: pair_features(p, df, s12, s48) for p, df in bars.items() if len(df) > 0}


def latest_feature_rows(feats: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for p, f in feats.items():
        valid = f.dropna(subset=FEATURE_COLS)
        if not valid.empty:
            rows.append(valid.iloc[-1])
    return pd.DataFrame(rows)


def training_set(feats: dict[str, pd.DataFrame]) -> pd.DataFrame:
    frames = [f.dropna(subset=FEATURE_COLS + ["fwd_ret"]) for f in feats.values()]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=FEATURE_COLS + ["fwd_ret", "pair"])
    return pd.concat(frames).sort_index()
