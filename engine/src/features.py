"""8通貨の相対強弱スコア・ATR（平均真の値幅）・RSI などのテクニカル特徴量を計算するモジュール。

機械学習モデル（LightGBM）が「これから1時間後に価格が上がるか下がるか」を予測するためのヒント（特徴量）を作ります。
単一ペアの値動きだけでなく、全15ペアを横断して「今どの通貨が一番買われていて、どの通貨が売られているか」を表す
『8通貨相対強弱スコア』を組み込んでいるのが大きな特徴です。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import CURRENCIES

# 機械学習モデルに入力する14個の特徴量カラム名
# - ret_1, ret_3, ret_12, ret_48 : 直近 5分 / 15分 / 1時間 / 4時間 の対数リターン（価格変化率）
# - str_diff_12, str_diff_48     : 基軸通貨と決済通貨の強弱差（1時間 / 4時間）
# - str_base_12, str_quote_12    : 基軸通貨・決済通貨それぞれの単独強弱スコア（1時間）
# - atr_pct                      : 価格に対するボラティリティ比率（ATR ÷ 終値）
# - vol20                        : 直近20本の対数リターン標準偏差
# - z_sma20                      : 20本移動平均線からの乖離度（ATR何個分離れているか）
# - rsi14                        : 買われすぎ・売られすぎを表すオシレーター指標 RSI(14)
# - hour_sin, hour_cos           : 時間帯（東京・ロンドン・NY市場の周期性）を表すサイン・コサイン変換値
FEATURE_COLS = ["ret_1", "ret_3", "ret_12", "ret_48", "str_diff_12", "str_diff_48",
                "str_base_12", "str_quote_12", "atr_pct", "vol20", "z_sma20", "rsi14",
                "hour_sin", "hour_cos"]

# 予測ターゲットとする未来の本数（5分足 × 12本 = 1時間後の値動きを予測する）
HORIZON = 12


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """Wilder の平滑化法による ATR（Average True Range: 平均真の値幅）を計算する。

    ATR とは「1本のローソク足で平均してどれくらい価格が動くか（ボラティリティ）」を表す指標です。
    値動きが激しい通貨ペアでは利確・損切り幅を広く、静かな通貨ペアでは狭く自動調整するために使います。
    """
    h, l, c = df["high"].to_numpy(float), df["low"].to_numpy(float), df["close"].to_numpy(float)
    m = len(df)
    out = np.full(m, np.nan)
    if m == 0:
        return pd.Series(out, index=df.index)
    prev = np.r_[np.nan, c[:-1]]
    # True Range (真の値幅) = 「当日高安差」「高値と前日終値の差」「安値と前日終値の差」のうち最大のもの（窓開けも考慮）
    tr = np.nanmax(np.vstack([h - l, np.abs(h - prev), np.abs(l - prev)]), axis=0)
    if m >= n:
        # 最初の n 本目は単純平均、それ以降は Wilder の指数平滑（前日ATR × 13/14 + 当日TR × 1/14）
        out[n - 1] = tr[:n].mean()
        for i in range(n, m):
            out[i] = out[i - 1] + (tr[i] - out[i - 1]) / n
    return pd.Series(out, index=df.index, name="atr")


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """RSI（Relative Strength Index: 相対力指数、0〜100）を計算する。

    一般に 70 以上は「買われすぎ」、30 以下は「売られすぎ」の目安とされる定番指標です。
    """
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def align_closes(bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """全通貨ペアの終値を同じ時刻軸の1枚の表に並べ、わずかな時刻欠損を直前値（ffill）で補完する。"""
    closes = pd.DataFrame({p: df["close"] for p, df in bars.items() if not df.empty})
    return closes.sort_index().ffill()


def currency_strength(closes: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """主要8通貨それぞれの「相対的な強さ（買われ具合）」を算出する。

    計算イメージ:
    例えば USDJPY が上がり、EURJPY も上がり、GBPJPY も上がっているとき、
    共通して「円（JPY）が売られて弱い」ことが分かります。
    各通貨 `c` が含まれるすべてのペアについて、直近 `lookback` 本の対数変化率を集め
    （基軸通貨ならプラス、決済通貨ならマイナスに符号を揃えて）平均をとることで通貨単体の強さを数値化します。
    """
    rets = np.log(closes / closes.shift(lookback))
    out = {}
    for c in CURRENCIES:
        parts = []
        for p in rets.columns:
            if p[:3] == c:      # 例: c="USD", p="USDJPY" → USD高ならペア価格も上昇(+)
                parts.append(rets[p])
            elif p[3:] == c:    # 例: c="USD", p="EURUSD" → USD高ならペア価格は下落(-)なので符号反転
                parts.append(-rets[p])
        out[c] = pd.concat(parts, axis=1).mean(axis=1) if parts else pd.Series(0.0, index=rets.index)
    return pd.DataFrame(out)


def pair_features(pair: str, df: pd.DataFrame, s12: pd.DataFrame, s48: pd.DataFrame) -> pd.DataFrame:
    """1つの通貨ペアに対して、モデル予測・戦略判定・学習用の全特徴量と正解ラベル（`fwd_ret`）を組み立てる。"""
    c = df["close"]
    lc = np.log(c)
    a = atr(df)
    f = pd.DataFrame(index=df.index)
    f["close"] = c
    f["atr"] = a
    # 短期〜中期（5分、15分、1時間、4時間）の価格変化率
    for k in (1, 3, 12, 48):
        f[f"ret_{k}"] = lc.diff(k)

    # 通貨強弱スコア（12本=1時間、48本=4時間）から基軸通貨と決済通貨の強弱差を計算
    b, q = pair[:3], pair[3:]
    s12r, s48r = s12.reindex(df.index).ffill(), s48.reindex(df.index).ffill()
    f["str_base_12"] = s12r[b]
    f["str_quote_12"] = s12r[q]
    f["str_diff_12"] = s12r[b] - s12r[q]
    f["str_diff_48"] = s48r[b] - s48r[q]

    # ボラティリティ・トレンド乖離・オシレーター指標
    f["atr_pct"] = a / c
    f["vol20"] = lc.diff().rolling(20).std()
    f["z_sma20"] = (c - c.rolling(20).mean()) / a
    f["rsi14"] = rsi(c)

    # 時刻（0時と24時が滑らかにつながるよう sin / cos の円環座標で表現）
    hours = df.index.hour + df.index.minute / 60.0
    f["hour_sin"] = np.sin(2 * np.pi * hours / 24)
    f["hour_cos"] = np.cos(2 * np.pi * hours / 24)

    # 学習用の正解データ: 12本後（1時間後）の対数リターン（未来がまだ無い最新バー付近は NaN になる）
    f["fwd_ret"] = lc.shift(-HORIZON) - lc
    f["pair"] = pair
    return f


def build_features(bars: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """全通貨ペアのローソク足辞書から、一括で通貨強弱と各ペアの特徴量 DataFrame を生成する。"""
    closes = align_closes(bars)
    if closes.empty:
        return {}
    s12, s48 = currency_strength(closes, 12), currency_strength(closes, 48)
    return {p: pair_features(p, df, s12, s48) for p, df in bars.items() if len(df) > 0}


def latest_feature_rows(feats: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """いま現在のエントリー判定に使うため、各通貨ペアの「最新1行」だけを集めた DataFrame を返す。"""
    rows = []
    for p, f in feats.items():
        valid = f.dropna(subset=FEATURE_COLS)
        if not valid.empty:
            rows.append(valid.iloc[-1])
    return pd.DataFrame(rows)


def training_set(feats: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """モデル学習用に、全ペア分の過去データから特徴量と1時間後の結果（`fwd_ret`）が揃っている行を結合して返す。"""
    frames = [f.dropna(subset=FEATURE_COLS + ["fwd_ret"]) for f in feats.values()]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=FEATURE_COLS + ["fwd_ret", "pair"])
    return pd.concat(frames).sort_index()
