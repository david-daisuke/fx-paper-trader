"""LightGBM 方向性/期待値スコアリング (初期学習＆定期再学習、ルールベースフォールバック)。"""
from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

from features import FEATURE_COLS, HORIZON

log = logging.getLogger(__name__)

try:
    import lightgbm as lgb
except Exception:  # noqa: BLE001
    lgb = None

LGB_PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=50,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  verbose=-1, seed=7)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = pd.Series(np.r_[pos, neg]).rank().to_numpy()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def expected_value(prob_up: np.ndarray, str_diff: np.ndarray, atr_pct: np.ndarray) -> np.ndarray:
    """EV = (2p-1)·(1+0.5·min(|z|,2))·agree (SPEC §5.5)"""
    edge = 2 * prob_up - 1
    z = str_diff / (atr_pct * np.sqrt(12) + 1e-9)
    agree = np.where(np.sign(z) == np.sign(edge), 1.0, 0.5)
    return edge * (1 + 0.5 * np.minimum(np.abs(z), 2)) * agree


class Scorer:
    def __init__(self, model_path: str, min_samples: int = 2000):
        self.model_path = model_path
        self.min_samples = min_samples
        self.booster = None
        self.metrics: dict = {}

    @property
    def source(self) -> str:
        return "lgbm" if self.booster is not None else "rule"

    def load(self) -> bool:
        if lgb is not None and os.path.exists(self.model_path):
            try:
                self.booster = lgb.Booster(model_file=self.model_path)
                log.info("モデル復元: %s", self.model_path)
                return True
            except Exception as e:  # noqa: BLE001
                log.warning("モデル読込失敗: %s", e)
        return False

    def train(self, data: pd.DataFrame) -> dict:
        n = len(data)
        if lgb is None or n < self.min_samples:
            log.info("学習スキップ (samples=%d, lightgbm=%s) → ルールベース", n, lgb is not None)
            self.metrics = {"samples": n, "source": self.source}
            return self.metrics
        data = data.sort_index()
        X = data[FEATURE_COLS].to_numpy(float)
        y = (data["fwd_ret"].to_numpy(float) > 0).astype(int)
        split = int(n * 0.8)
        dtr = lgb.Dataset(X[:split], y[:split], feature_name=FEATURE_COLS)
        dva = lgb.Dataset(X[split:], y[split:], reference=dtr)
        booster = lgb.train(LGB_PARAMS, dtr, num_boost_round=400, valid_sets=[dva],
                            callbacks=[lgb.early_stopping(30, verbose=False)])
        auc = _auc(y[split:], booster.predict(X[split:], num_iteration=booster.best_iteration))
        # 全データで再学習 (best_iteration 本)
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
        if rows.empty:
            return rows.assign(prob_up=[], expected_value=[], source=[])
        X = rows[FEATURE_COLS].to_numpy(float)
        if self.booster is not None:
            p = self.booster.predict(X)
        else:
            z = rows["str_diff_12"].to_numpy(float) / (rows["atr_pct"].to_numpy(float) * np.sqrt(12) + 1e-9)
            p = _sigmoid(1.5 * z)
        out = rows.copy()
        out["prob_up"] = np.clip(p, 0, 1)
        out["expected_value"] = expected_value(out["prob_up"].to_numpy(),
                                               rows["str_diff_12"].to_numpy(float),
                                               rows["atr_pct"].to_numpy(float))
        out["source"] = self.source
        return out
