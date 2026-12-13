"""Phase 6: マクロレジームフィルター（`published_at <= t` 厳守・前営業日確定値のみ参照）。

固定ルール（グリッドサーチ禁止）:
1. 高ボラ警戒遮断:
   - `^VIX` 確定値 >= 25.0 または前日比 >= +15.0% のとき新規エントリーを全面停止（既存建玉は維持・防御委任）。
   - `^VIX` データ自体が欠損している場合はフェイルオープンせず安全側（新規停止）としログを記録する。
2. 日米金利差モメンタム補助:
   - クロス円（`USDJPY`, `AUDJPY`, `GBPJPY`, `CADJPY` 等 `*JPY`）の `BUY`（順張りロング）について、
     日米10年金利差（`US_JP_10Y_SPREAD` または `^TNX`）の5営業日変化が `-0.25`（-25bps）以下に急落している
     金利ショック局面では新規ロングを抑制する。
   - 金利差データが欠損・不足している場合はログ記録のうえ VIX フィルターのみで稼働する。
"""
from __future__ import annotations

import bisect
import logging
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from macro_feed.market_macro import fetch_macro_market  # noqa: E402
from macro_feed.store import MacroMarketPoint, MacroStore  # noqa: E402
from research.data_loader import ensure_utc  # noqa: E402

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class MacroRegimeConfig:
    """マクロレジームフィルターの固定閾値設定。"""

    vix_max_close: float = 25.0
    vix_max_pct_change_1d: float = 15.0
    yield_spread_lookback_days: int = 5
    yield_spread_plunge_threshold: float = -0.25  # 5営業日で -0.25% (-25bps) 以下の急落
    fail_closed_on_missing_vix: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class MacroFilterDecision:
    """単一エントリー候補に対するマクロレジーム判定結果。"""

    allowed: bool
    reason: str
    vix_close: float | None = None
    vix_pct_change_1d: float | None = None
    yield_spread_5d_change: float | None = None


def ensure_macro_history_cached(
    db_path: str | Path | None = None,
    period: str = "5y",
    refresh: bool = False,
    min_expected_rows: int = 400,
) -> MacroStore:
    """複数年バックテストをカバーする `^VIX`・`^TNX`・日米金利差を `data/macro_backtest.db` に準備する。"""
    target_db = Path(db_path) if db_path else (ROOT / "data" / "macro_backtest.db")
    store = MacroStore(db_path=target_db)

    existing_vix = 0
    with store._connect() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM macro_market WHERE symbol = '^VIX'"
        ).fetchone()
        if row is not None:
            existing_vix = int(row["cnt"])

    if refresh or existing_vix < min_expected_rows:
        fetch_macro_market(store=store, period=period, use_mock_fallback=True)
    return store


class MacroRegimeFilter:
    """`published_at <= now_utc`（前営業日確定値）のみを二分探索で高速参照する因果マクロフィルター。"""

    def __init__(
        self,
        points_by_symbol: dict[str, list[MacroMarketPoint]],
        config: MacroRegimeConfig | None = None,
    ):
        self.cfg = config or MacroRegimeConfig()
        self._series: dict[str, tuple[list[int], list[MacroMarketPoint]]] = {}
        for sym, pts in points_by_symbol.items():
            ordered = sorted(pts, key=lambda p: ensure_utc(p.published_at).value)
            pub_ns = [int(ensure_utc(p.published_at).value) for p in ordered]
            self._series[sym] = (pub_ns, ordered)
        self._warned_missing_vix = False
        self._warned_missing_spread = False

    @classmethod
    def from_store(
        cls,
        store: MacroStore,
        config: MacroRegimeConfig | None = None,
        as_of_limit: datetime | pd.Timestamp | None = None,
    ) -> "MacroRegimeFilter":
        """`MacroStore` から市場マクロ系列を読み込んで構築する（`as_of_limit` 指定時は未来側を物理遮断）。"""
        points_by_symbol: dict[str, list[MacroMarketPoint]] = {}
        limit_ns = int(ensure_utc(as_of_limit).value) if as_of_limit is not None else None
        with store._connect() as conn:
            for r in conn.execute("SELECT * FROM macro_market ORDER BY published_at ASC"):
                pub_ns = int(ensure_utc(r["published_at"]).value)
                if limit_ns is not None and pub_ns > limit_ns:
                    continue
                pt = MacroMarketPoint(
                    ts=r["ts"],
                    symbol=r["symbol"],
                    close=float(r["close"]),
                    pct_change_1d=float(r["pct_change_1d"]),
                    published_at=r["published_at"],
                    source=r["source"],
                )
                points_by_symbol.setdefault(pt.symbol, []).append(pt)
        return cls(points_by_symbol=points_by_symbol, config=config)

    def _latest_index_as_of(self, symbol: str, cutoff_ns: int) -> int:
        """`published_at <= cutoff_ns` を満たす最新インデックス（存在しなければ -1）を返す。"""
        entry = self._series.get(symbol)
        if not entry:
            return -1
        pub_ns_list, _ = entry
        pos = bisect.bisect_right(pub_ns_list, cutoff_ns) - 1
        return pos

    def evaluate_entry(
        self,
        now_utc: datetime | pd.Timestamp,
        pair: str,
        side: str,
    ) -> MacroFilterDecision:
        """時刻 `now_utc` 時点で確定済みのマクロ指標のみから新規エントリー可否を判定する。"""
        cutoff_ns = int(ensure_utc(now_utc).value)

        # 1) VIX 高ボラ警戒遮断
        vix_idx = self._latest_index_as_of("^VIX", cutoff_ns)
        if vix_idx < 0:
            if not self._warned_missing_vix:
                log.warning("MacroRegimeFilter: ^VIX 確定値が存在しません (as_of=%s)", now_utc)
                self._warned_missing_vix = True
            if self.cfg.fail_closed_on_missing_vix:
                return MacroFilterDecision(allowed=False, reason="vix_missing_fail_closed")
            vix_close, vix_chg = None, None
        else:
            vix_pt = self._series["^VIX"][1][vix_idx]
            vix_close = vix_pt.close
            vix_chg = vix_pt.pct_change_1d
            if vix_close >= self.cfg.vix_max_close or vix_chg >= self.cfg.vix_max_pct_change_1d:
                return MacroFilterDecision(
                    allowed=False,
                    reason=f"vix_high_vol(vix={vix_close:.2f},chg={vix_chg:+.1f}%)",
                    vix_close=vix_close,
                    vix_pct_change_1d=vix_chg,
                )

        # 2) クロス円ロングに対する日米金利差5日急落ショック抑制
        pair_u = pair.upper()
        side_u = side.upper()
        spread_5d: float | None = None
        if pair_u.endswith("JPY"):
            sp_sym = "US_JP_10Y_SPREAD" if "US_JP_10Y_SPREAD" in self._series else "^TNX"
            sp_idx = self._latest_index_as_of(sp_sym, cutoff_ns)
            lb = self.cfg.yield_spread_lookback_days
            if sp_idx < lb:
                if not self._warned_missing_spread:
                    log.warning(
                        "MacroRegimeFilter: 金利差データ不足 (%s idx=%d < %d) のため VIX フィルターのみで稼働します",
                        sp_sym,
                        sp_idx,
                        lb,
                    )
                    self._warned_missing_spread = True
                return MacroFilterDecision(
                    allowed=True,
                    reason="vix_ok_spread_fallback",
                    vix_close=vix_close,
                    vix_pct_change_1d=vix_chg,
                    yield_spread_5d_change=None,
                )

            pts_sp = self._series[sp_sym][1]
            spread_5d = float(pts_sp[sp_idx].close - pts_sp[sp_idx - lb].close)
            if side_u == "BUY" and spread_5d <= self.cfg.yield_spread_plunge_threshold:
                return MacroFilterDecision(
                    allowed=False,
                    reason=f"yield_spread_plunge_5d({spread_5d:+.3f}<={self.cfg.yield_spread_plunge_threshold:+.2f})",
                    vix_close=vix_close,
                    vix_pct_change_1d=vix_chg,
                    yield_spread_5d_change=spread_5d,
                )

        return MacroFilterDecision(
            allowed=True,
            reason="macro_ok",
            vix_close=vix_close,
            vix_pct_change_1d=vix_chg,
            yield_spread_5d_change=spread_5d,
        )
