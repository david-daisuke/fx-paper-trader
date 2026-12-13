"""マクロ市場指標フィード（米10年債利回り `^TNX`・VIX `^VIX`・ドルインデックス `DX-Y.NYB`・日米金利差）。

- 無料ソース `yfinance` から日次終値を取得し、`published_at`（UTC）付きで `MacroStore` に保存する。
- オフライン環境やテスト時はモックデータへ自動フォールバック可能。
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from macro_feed.store import MacroMarketPoint, MacroStore, to_utc_iso

MACRO_SYMBOLS: tuple[str, ...] = ("^TNX", "^VIX", "DX-Y.NYB")


def mock_macro_points(days: int = 10, anchor_utc: datetime | None = None) -> list[MacroMarketPoint]:
    """オフライン検証用の日次マクロ指標（`^TNX`, `^VIX`, `DX-Y.NYB`, `US_JP_10Y_SPREAD`）を生成する。"""
    end = (anchor_utc or datetime.now(timezone.utc)).astimezone(timezone.utc).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    rng = np.random.default_rng(42)
    bases = {"^TNX": 4.25, "^VIX": 16.5, "DX-Y.NYB": 105.2}
    points: list[MacroMarketPoint] = []
    tnx_by_day: dict[str, float] = {}

    for sym, base in bases.items():
        prev = base
        for d in range(days, -1, -1):
            dt = end - timedelta(days=d)
            ts_iso = to_utc_iso(dt)
            pub_iso = to_utc_iso(dt + timedelta(days=1))
            val = max(0.1, prev * (1.0 + float(rng.normal(0.0, 0.01))))
            chg = (val / prev - 1.0) * 100.0
            points.append(MacroMarketPoint(ts=ts_iso, symbol=sym, close=round(val, 4), pct_change_1d=round(chg, 4), published_at=pub_iso, source="mock"))
            if sym == "^TNX":
                tnx_by_day[ts_iso] = val
            prev = val

    # 日米10年金利差（日本10年債を参考基準 1.05% としたスプレッド）
    jp_10y = 1.05
    prev_sp = None
    for ts_iso in sorted(tnx_by_day.keys()):
        sp = tnx_by_day[ts_iso] - jp_10y
        chg = ((sp - prev_sp) / abs(prev_sp) * 100.0) if prev_sp else 0.0
        pub_iso = to_utc_iso(datetime.fromisoformat(ts_iso) + timedelta(days=1))
        points.append(
            MacroMarketPoint(
                ts=ts_iso,
                symbol="US_JP_10Y_SPREAD",
                close=round(sp, 4),
                pct_change_1d=round(chg, 4),
                published_at=pub_iso,
                source="mock",
            )
        )
        prev_sp = sp
    return points


def fetch_macro_market(
    store: MacroStore | None = None,
    period: str = "1mo",
    use_mock_fallback: bool = True,
    anchor_utc: datetime | None = None,
) -> list[MacroMarketPoint]:
    """`yfinance` からマクロ指標を取得し、`MacroStore` に保存して返す。"""
    points: list[MacroMarketPoint] = []
    try:
        import yfinance as yf

        tnx_series: dict[str, float] = {}
        for sym in MACRO_SYMBOLS:
            raw = yf.download(sym, period=period, interval="1d", progress=False, threads=False)
            if raw is None or raw.empty:
                continue
            close_col = raw["Close"]
            if isinstance(close_col, pd.DataFrame):
                close_col = close_col.iloc[:, 0]
            close_col = close_col.dropna()
            pct = close_col.pct_change().fillna(0.0) * 100.0
            for idx, val in close_col.items():
                dt = pd.Timestamp(idx).to_pydatetime()
                ts_iso = to_utc_iso(dt)
                pub_iso = to_utc_iso(datetime.fromisoformat(ts_iso) + timedelta(days=1))
                v = float(val)
                points.append(
                    MacroMarketPoint(
                        ts=ts_iso,
                        symbol=sym,
                        close=round(v, 4),
                        pct_change_1d=round(float(pct.loc[idx]), 4),
                        published_at=pub_iso,
                        source="yfinance",
                    )
                )
                if sym == "^TNX":
                    tnx_series[ts_iso] = v

        if tnx_series:
            jp_10y = 1.05
            prev_sp = None
            for ts_iso in sorted(tnx_series.keys()):
                sp = tnx_series[ts_iso] - jp_10y
                chg = ((sp - prev_sp) / abs(prev_sp) * 100.0) if prev_sp else 0.0
                pub_iso = to_utc_iso(datetime.fromisoformat(ts_iso) + timedelta(days=1))
                points.append(
                    MacroMarketPoint(
                        ts=ts_iso,
                        symbol="US_JP_10Y_SPREAD",
                        close=round(sp, 4),
                        pct_change_1d=round(chg, 4),
                        published_at=pub_iso,
                        source="yfinance",
                    )
                )
                prev_sp = sp
    except Exception:  # noqa: BLE001
        points = []

    if not points and use_mock_fallback:
        points = mock_macro_points(anchor_utc=anchor_utc)

    if store is not None and points:
        store.upsert_market_points(points)
    return points
