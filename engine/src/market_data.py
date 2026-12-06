"""為替レートの取得（yfinance）・異常値（スパイク）除去・市場クローズ判定・検証用合成データを扱うモジュール。

無料の Yahoo Finance データは手軽に使えますが、まれに「1本だけ価格が数%飛んで次の足で元に戻る」ような
配信ノイズ（スパイク）が混ざることがあります。そのまま使うと架空の損切り・利確が誤発動してしまうため、
統計的な外れ値フィルタ（`clean_bars`）を通してからデータベースへ保存しています。
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import CURRENCIES, PAIRS
from database import Database, to_iso

log = logging.getLogger(__name__)
# FX市場の週次オープン・クローズはニューヨーク時間（米国東部時間、夏時間自動対応）の17時が基準
NY = ZoneInfo("America/New_York")
COLS = ["open", "high", "low", "close"]


# ---------------------------------------------------------------- 価格データの取得・整形
def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    """yfinance から受け取った DataFrame の列名を小文字の OHLC に揃え、時刻インデックスを UTC に統一する。"""
    if df is None or df.empty:
        return pd.DataFrame(columns=COLS)
    df = df.rename(columns=str.lower)
    df = df[[c for c in COLS if c in df.columns]].copy()
    if len(df.columns) < 4:
        return pd.DataFrame(columns=COLS)
    idx = pd.DatetimeIndex(df.index)
    # タイムゾーン情報が無ければ UTC を付与し、既にあれば UTC に変換する
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    df.index = idx
    return df.astype(float)


def _extract(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """複数銘柄まとめた DataFrame（MultiIndex列）から特定ティッカー1銘柄分を切り出してクレンジングする。"""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=COLS)
    if isinstance(raw.columns, pd.MultiIndex):
        lv0 = raw.columns.get_level_values(0)
        sub = raw[ticker] if ticker in lv0 else raw.xs(ticker, axis=1, level=1)
    else:
        sub = raw
    return clean_bars(_normalize(sub))


def fetch_yfinance(pairs: list[str], period: str, interval: str, retries: int = 2) -> dict[str, pd.DataFrame]:
    """yfinance から複数通貨ペアのローソク足を取得し、`{ペア名: OHLC DataFrame(UTC)}` の辞書を返す。

    注意点:
    `threads=True`（並列取得）にすると yfinance 内部のタイムゾーンキャッシュ用 SQLite がロック競合を起こすことがあるため、
    `threads=False` で安全に取得し、一時的な通信失敗で欠けたペアだけを最大 `retries` 回まで再試行します。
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
        # まだ空のまま残っているペアだけを次のループで再取得する
        todo = [p for p in todo if out[p].empty]
        if todo:
            log.warning("取得できなかったペア (試行%d): %s", attempt + 1, todo)
    return out


# ---------------------------------------------------------------- 異常値（スパイク）フィルタ
def clean_bars(df: pd.DataFrame, window: int = 50, k_mad: float = 10.0,
               min_jump: float = 0.005, hard_jump: float = 0.03) -> pd.DataFrame:
    """欠損値・0以下の不正価格を除き、高値/安値の整合性を補正したうえで、単発の異常スパイク足を除去する。

    スパイク判定の仕組み:
    1. 直前バーとの対数変化率 `r` を計算する。
    2. 外れ値に強い「中央値絶対偏差（MAD: Median Absolute Deviation）」から通常の値動き幅 `sigma` を推定する。
    3. 通常の10倍（かつ最低0.5% = `min_jump`）を超える急変があり、直後の足で半分以上逆戻りしているもの、
       または1本で3%（`hard_jump`）を超える非現実的な飛び値を「配信ノイズ」とみなして除外する。
    """
    if df.empty:
        return df
    # NaN を含む行や、0以下のあり得ない価格行を除外
    df = df.dropna(subset=COLS)
    df = df[(df[COLS] > 0).all(axis=1)].copy()
    # 同じ時刻の重複行があれば最後のものを採用し、時系列順に並べる
    df = df[~df.index.duplicated(keep="last")].sort_index()
    # まれに high < open/close や low > open/close になっているデータを正しく補正
    df["high"] = df[COLS].max(axis=1)
    df["low"] = df[COLS].min(axis=1)

    # スパイクを1本除去すると前後の変化率が変わるため、最大3回まで反復チェックする
    for _ in range(3):
        if len(df) < 3:
            break
        r = np.log(df["close"]).diff()
        med = r.rolling(window, min_periods=10).median()
        mad = (r - med).abs().rolling(window, min_periods=10).median()
        # 正規分布において 1.4826 × MAD は標準偏差 σ とほぼ一致する統計定数
        sigma = (1.4826 * mad).bfill().fillna(0)
        thresh = np.maximum(k_mad * sigma, min_jump)
        spike = (r.abs() > thresh) | (r.abs() > hard_jump)
        # 単発スパイクの特徴: 次の足（r_next）で逆方向へ大きく引き戻される
        r_next = r.shift(-1)
        revert = (np.sign(r) != np.sign(r_next)) & (r_next.abs() > 0.5 * r.abs())
        bad = (spike & (revert | (r.abs() > hard_jump))).fillna(False)
        # スパイクの「直後に元の価格へ戻った正常なバー」まで一緒に消さないよう除外対象から外す
        bad &= ~bad.shift(1, fill_value=False)
        if not bad.any():
            break
        df = df[~bad]
    return df


# ---------------------------------------------------------------- 市場オープン・クローズ判定
def is_weekend_closed(now_utc: datetime) -> bool:
    """FX市場の週末クローズ時間帯（NY時間の金曜17:00 〜 日曜17:00）かどうかを判定する。

    `ZoneInfo("America/New_York")` を使っているため、米国の夏時間・冬時間の切り替えにも自動で追随します。
    （日本時間では土曜早朝6時/7時 〜 月曜早朝6時/7時に相当します）
    """
    ny = now_utc.astimezone(NY)
    wd, h = ny.weekday(), ny.hour  # 月曜=0, ..., 金曜=4, 土曜=5, 日曜=6
    if wd == 4 and h >= 17:
        return True
    if wd == 5:
        return True
    if wd == 6 and h < 17:
        return True
    return False


def is_stale(last_ts: datetime | None, now_utc: datetime, minutes: int) -> bool:
    """最新のローソク足時刻 `last_ts` が現在時刻から `minutes` 分以上古くなっているか判定する。"""
    if last_ts is None:
        return True
    return (now_utc - last_ts) > timedelta(minutes=minutes)


def is_market_closed(now_utc: datetime, last_ts: datetime | None = None,
                     stale_minutes: int | None = None) -> bool:
    """週末クローズ中、または価格データの更新が止まっている（祝日・配信停止等）場合に True を返す。"""
    if is_weekend_closed(now_utc):
        return True
    if stale_minutes is not None and is_stale(last_ts, now_utc, stale_minutes):
        return True
    return False


# ---------------------------------------------------------------- データベースへの保存・読み込み
def store_bars(db: Database, pair: str, df: pd.DataFrame) -> int:
    """取得したローソク足 DataFrame を SQLite の `prices` テーブルに一括保存（既存時刻は上書き）する。"""
    if df.empty:
        return 0
    rows = [(pair, to_iso(ts.to_pydatetime()), float(r.open), float(r.high), float(r.low), float(r.close))
            for ts, r in df.iterrows()]
    with db.transaction() as c:
        c.executemany("INSERT OR REPLACE INTO prices(pair, ts, open, high, low, close) VALUES (?,?,?,?,?,?)", rows)
    return len(rows)


def load_bars(db: Database, pair: str, limit: int | None = None) -> pd.DataFrame:
    """SQLite から指定ペアのローソク足を新しい順に最大 `limit` 本読み込み、古い順（昇順）の DataFrame で返す。"""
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
    """各通貨ペアのローソク足辞書から、一番新しい終値（現在の仲値 mid として使用）を取り出す。"""
    return {p: float(df["close"].iloc[-1]) for p, df in bars.items() if not df.empty}


# ---------------------------------------------------------------- オフライン検証・テスト用の合成データ生成
# 各通貨の「1単位あたり何米ドルか」のおおよその初期基準レート
_USD_VALUE = {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "AUD": 0.66, "NZD": 0.60,
              "CAD": 0.73, "CHF": 1.13, "JPY": 1 / 150.0}


def synthetic_bars(pairs: list[str], n: int = 3000, end: datetime | None = None,
                   seed: int = 42, freq_min: int = 5, vol: float = 0.0006) -> dict[str, pd.DataFrame]:
    """インターネット未接続時やテスト用に、クロスレート間の計算が完全に一致する模擬5分足を生成する。

    ペアごとにバラバラの乱数を作ると「EURUSD × USDJPY ≠ EURJPY」という矛盾が起きてしまいますが、
    先に「各通貨そのものの対ドル価値」をランダムウォークさせ、その差（対数差）から各ペアの価格を作ることで、
    三角裁定の矛盾がない自然な模擬チャートを生成しています。
    """
    rng = np.random.default_rng(seed)
    end = (end or datetime.now(timezone.utc)).replace(second=0, microsecond=0)
    end = end - timedelta(minutes=end.minute % freq_min)
    idx = pd.date_range(end=end, periods=n, freq=f"{freq_min}min", tz="UTC")
    sub = 5  # 1本の5分足の中に5ステップの細かい値動きを作り、自然な高値(high)・安値(low)を表現する

    # 各通貨の対USD対数価値（USD自身は基準なので常に 0）。緩やかなトレンド成分（drift）を加える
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
        # 通貨ペア b/q の対数価格 = 通貨bの対数価値 - 通貨qの対数価値
        lp = (paths[b] - paths[q]).reshape(n, sub)
        px = np.exp(lp)
        # 直前バーの終値が次バーの始値（open）になるようにつなげる
        opens = np.r_[px[0, 0], px[:-1, -1]]
        df = pd.DataFrame({"open": opens, "high": np.maximum(px.max(1), opens),
                           "low": np.minimum(px.min(1), opens), "close": px[:, -1]}, index=idx)
        out[p] = df
    return out
