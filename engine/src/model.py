"""LightGBM による上昇確率・期待値スコアリングと定期再学習を担うモジュール。

このモジュールは各通貨ペアについて以下の2つのスコアを計算します。
1. `prob_up`（0.0〜1.0）: 1時間後に現在より価格が上がっている予測確率（0.5 が五分五分）
2. `expected_value`（期待値スコア）: 予測確率の優位性と通貨強弱の勢いを掛け合わせた優先度スコア

また、学習データがまだ少ない初期状態や LightGBM 未導入環境でも止まらずに動くよう、
通貨強弱を使ったシンプルなルールベース予測への自動フォールバック機能を備えています。
"""
from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

from features import FEATURE_COLS, HORIZON

log = logging.getLogger(__name__)

# LightGBM がインストールされていない環境（軽量テスト環境など）でもエラーにせず読み込めるようにする
try:
    import lightgbm as lgb
except Exception:  # noqa: BLE001
    lgb = None

# LightGBM（決定木勾配ブースティング）のハイパーパラメータ設定。
# 為替データはノイズが多いため、木を浅め（num_leaves=15）にし正則化（lambda_l2=1.0）をかけて過学習を抑えています。
LGB_PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=50,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  verbose=-1, seed=7)


def _sigmoid(x):
    """実数値を 0.0 〜 1.0 の確率風スコアへ滑らかに変換するシグモイド関数。"""
    return 1.0 / (1.0 + np.exp(-x))


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    """二値分類の予測精度指標 ROC-AUC（0.5=当てずっぽう、1.0=完璧）を scikit-learn 無しで計算する。"""
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # 順位和（Mann-Whitney U統計量）から AUC を求める公式
    ranks = pd.Series(np.r_[pos, neg]).rank().to_numpy()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def expected_value(prob_up: np.ndarray, str_diff: np.ndarray, atr_pct: np.ndarray) -> np.ndarray:
    """上昇確率 `prob_up` と通貨強弱差 `str_diff` から、エントリー優先順位付け用の期待値スコアを算出する。

    - `edge = 2p - 1`: 確率 0.5 を 0 とし、買い優位なら正（最大+1）、売り優位なら負（最小-1）に変換
    - `z`: 通貨強弱差をボラティリティで割って標準化した勢いの強さ
    - `agree`: モデルの予測方向（edge）と通貨強弱の向き（z）が一致していれば 1.0、逆向きなら 0.5 に減衰
    """
    edge = 2 * prob_up - 1
    z = str_diff / (atr_pct * np.sqrt(12) + 1e-9)
    agree = np.where(np.sign(z) == np.sign(edge), 1.0, 0.5)
    return edge * (1 + 0.5 * np.minimum(np.abs(z), 2)) * agree


class Scorer:
    """モデルの読み込み・学習（再学習）・各通貨ペアのスコアリングを管理するクラス。"""

    def __init__(self, model_path: str, min_samples: int = 2000):
        self.model_path = model_path
        self.min_samples = min_samples
        self.booster = None
        self.metrics: dict = {}

    @property
    def source(self) -> str:
        """現在使われている予測方式（学習済みモデルなら 'lgbm'、フォールバック中なら 'rule'）。"""
        return "lgbm" if self.booster is not None else "rule"

    def load(self) -> bool:
        """ディスクに保存済みの学習モデル（`model.txt`）があれば読み込んで復元する。"""
        if lgb is not None and os.path.exists(self.model_path):
            try:
                self.booster = lgb.Booster(model_file=self.model_path)
                log.info("モデル復元: %s", self.model_path)
                return True
            except Exception as e:  # noqa: BLE001
                log.warning("モデル読込失敗: %s", e)
        return False

    def train(self, data: pd.DataFrame) -> dict:
        """過去の特徴量データを使って LightGBM モデルを学習し、ファイルへ保存する。

        学習手順:
        1. 時系列の古い80%を学習用、新しい20%を検証用に分割（未来データのカンニング＝リークを防ぐため時系列順で分割）
        2. 検証用データで Early Stopping（精度が伸びなくなったら自動停止）を行い、最適な木の本数を見つける
        3. 見つけた最適な本数を使って全データで最終モデルを学習し、`model_path` に保存する
        """
        n = len(data)
        if lgb is None or n < self.min_samples:
            log.info("学習スキップ (samples=%d, lightgbm=%s) → ルールベース", n, lgb is not None)
            self.metrics = {"samples": n, "source": self.source}
            return self.metrics
        data = data.sort_index()
        X = data[FEATURE_COLS].to_numpy(float)
        # 1時間後のリターンがプラスなら 1（上昇）、0以下なら 0（下落）の二値ラベルにする
        y = (data["fwd_ret"].to_numpy(float) > 0).astype(int)
        split = int(n * 0.8)
        dtr = lgb.Dataset(X[:split], y[:split], feature_name=FEATURE_COLS)
        dva = lgb.Dataset(X[split:], y[split:], reference=dtr)
        booster = lgb.train(LGB_PARAMS, dtr, num_boost_round=400, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(30, verbose=False)])
        auc = _auc(y[split:], booster.predict(X[split:], num_iteration=booster.best_iteration))
        # 直近の相場環境も反映させるため、最適イテレーション数（最低20本）で全データを再学習する
        rounds = max(booster.best_iteration or 50, 20)
        self.booster = lgb.train(LGB_PARAMS, lgb.Dataset(X, y, feature_name=FEATURE_COLS),
                                 num_boost_round=rounds)
        os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)
        self.booster.save_model(self.model_path)
        self.metrics = {"samples": n, "val_auc": round(auc, 4), "rounds": rounds,
                        "horizon_bars": HORIZON, "source": "lgbm"}
        log.info("学習完了 %s", self.metrics)
        return self.metrics

    def score(self, rows: pd.DataFrame) -> pd.DataFrame:
        """各通貨ペアの最新特徴量を受け取り、`prob_up`（上昇確率）と `expected_value`（期待値）列を付与して返す。"""
        if rows.empty:
            return rows.assign(prob_up=[], expected_value=[], source=[])
        X = rows[FEATURE_COLS].to_numpy(float)
        if self.booster is not None:
            p = self.booster.predict(X)
        else:
            # フォールバック: 直近1時間の通貨強弱差をボラティリティで正規化し、シグモイド関数で確率に変換
            z = rows["str_diff_12"].to_numpy(float) / (rows["atr_pct"].to_numpy(float) * np.sqrt(12) + 1e-9)
            p = _sigmoid(1.5 * z)
        out = rows.copy()
        out["prob_up"] = np.clip(p, 0, 1)
        out["expected_value"] = expected_value(out["prob_up"].to_numpy(),
                                               rows["str_diff_12"].to_numpy(float),
                                               rows["atr_pct"].to_numpy(float))
        out["source"] = self.source
        return out
