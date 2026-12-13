"""厳格バックテスト ＆ ローリング・ウォークフォワード検証エンジン（Phase 1）。

設計原則:
1. 未来参照（Look-ahead bias）の構造的遮断:
   - すべてのバーは確定時刻 `published_at` を持ち、意思決定時刻 `t` では `published_at <= t` のデータしか参照しない。
   - In-Sample 学習時も特徴量の `published_at <= is_end` だけでなく、教師ラベル確定時刻
     `target_published_at <= is_end` を強制（Horizon Purge）し、OOS 先頭バーのリークを完全排除する。
2. 実測コスト反映（`CostModel`）:
   - `data/derived/cost_profile.json` から通貨ペア別の建値決済(BE)マイナス滑り発生率・滑り幅を読み込み、
     スプレッド＋通常スリッページ＋BEマイナス滑りを自動適用する。
3. 自動棄却判定（`AcceptanceCriteria`）:
   - 未知検証期間（OOS合算）で `PF >= 1.15`、`最大DD <= 15%`、`取引数 >= 100` を1つでも満たさない戦略は
     自動的に `REJECTED`（棄却）と判定し、`reports/phase1_wf_report.md` に出力する。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import struct
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ENGINE_SRC = ROOT / "engine" / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ENGINE_SRC) not in sys.path:
    sys.path.insert(0, str(ENGINE_SRC))

from config import CURRENCIES, PAIRS, quote_to_jpy  # noqa: E402
from features import atr, rsi  # noqa: E402
from research.data_loader import (  # noqa: E402
    MAJOR_PAIRS,
    TIMEFRAME_DELTA,
    HistoricalDataLoader,
    attach_published_at,
    ensure_utc,
    slice_as_of,
)

log = logging.getLogger(__name__)

WF_FEATURE_COLS: list[str] = [
    "ret_1",
    "ret_3",
    "ret_6",
    "ret_24",
    "str_diff_6",
    "str_diff_24",
    "str_base_6",
    "str_quote_6",
    "atr_pct",
    "vol20",
    "z_sma20",
    "rsi14",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]


# ==============================================================================
# 1. 実測コストモデル（data/derived/cost_profile.json 連動）
# ==============================================================================


@dataclass(frozen=True)
class PairCost:
    """単一通貨ペアの実測取引コストパラメータ（すべて pips 単位）。"""

    pair: str
    pip_size: float
    spread_pips: float
    base_slippage_pips: float
    be_negative_slip_rate: float
    be_avg_slip_pips: float
    be_avg_neg_slip_pips: float


@dataclass
class CostModel:
    """通貨ペア別スプレッド・約定滑り・BEマイナス滑りを適用するコストモデル。"""

    pair_costs: dict[str, PairCost] = field(default_factory=dict)
    spread_multiplier: float = 1.0
    slippage_multiplier: float = 1.0
    be_slip_mode: str = "probabilistic"  # "probabilistic" | "expected"
    seed: int = 42

    @classmethod
    def from_json(
        cls,
        path: str | Path | None = None,
        spread_multiplier: float = 1.0,
        slippage_multiplier: float = 1.0,
        be_slip_mode: str = "probabilistic",
        seed: int = 42,
    ) -> "CostModel":
        """`data/derived/cost_profile.json` を読み込み、未掲載ペアは `config.PAIRS` で補完する。"""
        json_path = Path(path) if path else (ROOT / "data" / "derived" / "cost_profile.json")
        by_pair_raw: dict[str, dict] = {}
        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            by_pair_raw = payload.get("by_pair", {})

        pair_costs: dict[str, PairCost] = {}
        all_symbols = sorted(set(PAIRS.keys()) | set(by_pair_raw.keys()))
        for sym in all_symbols:
            spec = PAIRS.get(sym)
            pip_size = spec.pip_size if spec else (0.01 if sym.endswith("JPY") else 0.0001)
            spread_pips = spec.spread_pips if spec else 1.0
            rec = by_pair_raw.get(sym, {})
            be_rate = float(rec.get("be_negative_slip_rate", 0.35))
            be_avg = float(rec.get("be_avg_slip_pips", 0.30))
            be_neg = float(rec.get("be_avg_neg_slip_pips", max(be_avg, 0.50)))
            # 通常成行・逆指値の片道ベース滑り（実測BE平均滑りの25%、最低0.05pips）
            base_slip = round(max(0.05, be_avg * 0.25), 4)
            pair_costs[sym] = PairCost(
                pair=sym,
                pip_size=pip_size,
                spread_pips=spread_pips,
                base_slippage_pips=base_slip,
                be_negative_slip_rate=min(max(be_rate, 0.0), 1.0),
                be_avg_slip_pips=max(be_avg, 0.0),
                be_avg_neg_slip_pips=max(be_neg, 0.0),
            )
        return cls(
            pair_costs=pair_costs,
            spread_multiplier=spread_multiplier,
            slippage_multiplier=slippage_multiplier,
            be_slip_mode=be_slip_mode,
            seed=seed,
        )

    def get(self, pair: str) -> PairCost:
        if pair in self.pair_costs:
            return self.pair_costs[pair]
        spec = PAIRS.get(pair)
        pip_size = spec.pip_size if spec else (0.01 if pair.endswith("JPY") else 0.0001)
        spread_pips = spec.spread_pips if spec else 1.0
        return PairCost(pair, pip_size, spread_pips, 0.10, 0.35, 0.30, 0.60)

    def effective_spread_price(self, pair: str) -> float:
        pc = self.get(pair)
        return pc.spread_pips * self.spread_multiplier * pc.pip_size

    def effective_slip_price(self, pair: str) -> float:
        pc = self.get(pair)
        return pc.base_slippage_pips * self.slippage_multiplier * pc.pip_size

    def _stateless_uniform(self, pair: str, opened_at: pd.Timestamp) -> float:
        """取引固有キー `(seed, pair, opened_at)` から決定論的な [0, 1) 一様乱数を生成する。"""
        key = f"{self.seed}:{pair}:{opened_at.value}".encode("utf-8")
        digest = hashlib.blake2b(key, digest_size=8).digest()
        uint64_val = struct.unpack(">Q", digest)[0]
        return uint64_val / float(1 << 64)

    def sample_be_slip_pips(self, pair: str, opened_at: pd.Timestamp) -> float:
        """建値決済(BE)発動時のマイナス滑り量（pips）を返す。"""
        pc = self.get(pair)
        if self.be_slip_mode == "expected":
            return pc.be_avg_slip_pips * self.slippage_multiplier
        u = self._stateless_uniform(pair, opened_at)
        if u < pc.be_negative_slip_rate:
            return pc.be_avg_neg_slip_pips * self.slippage_multiplier
        return 0.0

    def entry_price(self, pair: str, side: str, mid: float) -> tuple[float, float]:
        """仲値 `mid` から実効エントリー約定価格と片道コスト（pips）を返す。"""
        pc = self.get(pair)
        half_sp = 0.5 * self.effective_spread_price(pair)
        slip = self.effective_slip_price(pair)
        cost_pips = (half_sp + slip) / pc.pip_size
        if side == "BUY":
            return mid + half_sp + slip, cost_pips
        return mid - half_sp - slip, cost_pips


# ==============================================================================
# 2. 因果特徴量パイプライン（published_at <= t 厳守）
# ==============================================================================


def _causal_currency_strength(closes: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """過去 `lookback` 本のみの対数変化率から主要通貨の相対強弱を計算する（未来参照ゼロ）。"""
    rets = np.log(closes / closes.shift(lookback))
    currencies = sorted(
        set(CURRENCIES)
        | {p[:3] for p in closes.columns}
        | {p[3:] for p in closes.columns}
    )
    out: dict[str, pd.Series] = {}
    for cur in currencies:
        parts = []
        for p in rets.columns:
            if p[:3] == cur:
                parts.append(rets[p])
            elif p[3:] == cur:
                parts.append(-rets[p])
        out[cur] = (
            pd.concat(parts, axis=1).mean(axis=1)
            if parts
            else pd.Series(0.0, index=rets.index)
        )
    return pd.DataFrame(out, index=closes.index)


def build_causal_features(bars_by_pair: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """後方演算（過去バーのみ）で特徴量を構築する。負のシフト `shift(-k)` は一切含まない。"""
    non_empty = {p: df for p, df in bars_by_pair.items() if df is not None and not df.empty}
    if not non_empty:
        return {}

    for p, df in non_empty.items():
        if "published_at" not in df.columns:
            raise KeyError(f"{p}: DataFrame に published_at 列が必要です。")

    # 各バーの確定時刻 `published_at` を基準にクロス通貨終値を整列（過去からの ffill のみ、bfill 禁止）
    close_by_pub = pd.DataFrame(
        {p: df.set_index("published_at")["close"] for p, df in non_empty.items()}
    ).sort_index().ffill()

    s6 = _causal_currency_strength(close_by_pub, 6)
    s24 = _causal_currency_strength(close_by_pub, 24)

    out: dict[str, pd.DataFrame] = {}
    for pair, df in non_empty.items():
        c = df["close"]
        lc = np.log(c)
        a = atr(df, n=14)
        pub = pd.DatetimeIndex(df["published_at"])

        f = pd.DataFrame(index=df.index)
        f["open"] = df["open"]
        f["high"] = df["high"]
        f["low"] = df["low"]
        f["close"] = c
        f["atr"] = a
        f["published_at"] = df["published_at"]

        for k in (1, 3, 6, 24):
            f[f"ret_{k}"] = lc.diff(k)

        b, q = pair[:3], pair[3:]
        s6_aligned = s6.reindex(pub).ffill()
        s24_aligned = s24.reindex(pub).ffill()
        f["str_base_6"] = s6_aligned[b].to_numpy()
        f["str_quote_6"] = s6_aligned[q].to_numpy()
        f["str_diff_6"] = (s6_aligned[b] - s6_aligned[q]).to_numpy()
        f["str_diff_24"] = (s24_aligned[b] - s24_aligned[q]).to_numpy()

        safe_atr = a.replace(0.0, np.nan)
        f["atr_pct"] = a / c
        f["vol20"] = lc.diff().rolling(20).std()
        f["z_sma20"] = (c - c.rolling(20).mean()) / safe_atr
        f["rsi14"] = rsi(c, n=14)

        # 足確定時刻 `published_at` ベースの時間・曜日周期特徴量
        hours = pub.hour + pub.minute / 60.0
        dows = pub.day_of_week.astype(float)
        f["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
        f["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
        f["dow_sin"] = np.sin(2.0 * np.pi * dows / 7.0)
        f["dow_cos"] = np.cos(2.0 * np.pi * dows / 7.0)
        f["pair"] = pair
        out[pair] = f
    return out


def features_as_of(
    bars_by_pair: dict[str, pd.DataFrame],
    as_of: datetime | pd.Timestamp,
) -> pd.DataFrame:
    """時刻 `as_of` で `published_at <= as_of` に厳格スライスしてから各ペアの最新特徴量行を返す。"""
    cutoff = ensure_utc(as_of)
    sliced = {p: slice_as_of(df, cutoff) for p, df in bars_by_pair.items()}
    feats = build_causal_features(sliced)
    rows = []
    for pair in sorted(feats.keys()):
        f = feats[pair]
        # `as_of` ちょうどに足が確定したペアのみを当該サイクルの意思決定対象とする（古い足の再約定防止）
        exact = f[f["published_at"] == cutoff].dropna(subset=WF_FEATURE_COLS + ["atr"])
        if not exact.empty:
            rows.append(exact.iloc[-1])
    return pd.DataFrame(rows)


def build_is_training_dataset(
    bars_by_pair: dict[str, pd.DataFrame],
    is_start: datetime | pd.Timestamp,
    is_end: datetime | pd.Timestamp,
    horizon: int = 4,
) -> pd.DataFrame:
    """In-Sample `[is_start, is_end]` 内で完結する学習データを構築する（Horizon Purge 付き）。

    重要:
    - まず全ペアを `published_at <= is_end` でスライスしてからラベルを作るため、
      `is_end` より未来の価格（OOS 期間）は物理的に参照不可能。
    - さらに教師ラベル確定時刻 `target_published_at <= is_end` を満たす行のみ残す。
    """
    t_start = ensure_utc(is_start)
    t_end = ensure_utc(is_end)
    sliced_is = {p: slice_as_of(df, t_end) for p, df in bars_by_pair.items()}
    feats_is = build_causal_features(sliced_is)

    frames: list[pd.DataFrame] = []
    for pair, f in feats_is.items():
        if len(f) <= horizon:
            continue
        sub = f.copy()
        lc = np.log(sub["close"])
        sub["fwd_ret"] = lc.shift(-horizon) - lc
        sub["target_published_at"] = sub["published_at"].shift(-horizon)
        sub = sub[
            (sub["published_at"] >= t_start)
            & (sub["published_at"] <= t_end)
            & (sub["target_published_at"].notna())
            & (sub["target_published_at"] <= t_end)
        ]
        sub = sub.dropna(subset=WF_FEATURE_COLS + ["fwd_ret"])
        sub = sub[sub["fwd_ret"] != 0.0]
        if not sub.empty:
            frames.append(sub)

    if not frames:
        cols = WF_FEATURE_COLS + ["fwd_ret", "published_at", "target_published_at", "pair"]
        return pd.DataFrame(columns=cols)

    dataset = pd.concat(frames).sort_values("published_at")
    # 未来リーク防止の二重アサーション
    assert (dataset["published_at"] <= t_end).all(), "IS 学習データに is_end 超の特徴量が含まれています"
    assert (dataset["target_published_at"] <= t_end).all(), "IS 学習データに is_end 超の正解ラベルが含まれています"
    return dataset


# ==============================================================================
# 3. 戦略・モデル定義（In-Sample 学習 → Out-of-Sample 推論）
# ==============================================================================


@dataclass(frozen=True)
class StrategySpec:
    """ウォークフォワード検証対象の戦略パラメータ仕様。"""

    name: str = "LGBM_SWING"
    model_type: str = "lgbm"  # "lgbm" | "rule"
    horizon: int = 6
    score_threshold: float = 0.56
    min_ev: float = 0.15
    max_spread_atr_ratio: float = 0.20
    tp_atr: float = 3.0
    sl_atr: float = 2.0
    be_trigger_atr: float = 1.4
    trail_atr: float = 0.0
    max_hold_bars: int = 24
    max_positions: int = 5
    max_loss_per_trade_jpy: float = 0.0
    min_train_samples: int = 200
    n_estimators: int = 100
    seed: int = 42


class FoldPredictor:
    """単一 Fold の In-Sample データのみで学習し、OOS で確率 `p_up` を推論するモデル。"""

    def __init__(self, spec: StrategySpec):
        self.spec = spec
        self.booster = None
        self.backend = "rule"
        self.train_samples = 0

    def fit(self, train_df: pd.DataFrame) -> None:
        """In-Sample 学習データ（Horizon Purge済み）のみで LightGBM 二値分類モデルを学習する。"""
        self.train_samples = int(len(train_df))
        if self.spec.model_type != "lgbm" or len(train_df) < self.spec.min_train_samples:
            self.booster = None
            self.backend = "rule"
            return

        import lightgbm as lgb

        X = train_df[WF_FEATURE_COLS].to_numpy(dtype=np.float64)
        y = (train_df["fwd_ret"].to_numpy(dtype=np.float64) > 0.0).astype(np.int32)
        if np.unique(y).size < 2:
            self.booster = None
            self.backend = "rule"
            return

        split = max(int(len(train_df) * 0.8), 50)
        if split >= len(train_df) - 10 or np.unique(y[:split]).size < 2 or np.unique(y[split:]).size < 2:
            split = len(train_df)

        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.05,
            "num_leaves": 15,
            "min_data_in_leaf": max(15, min(40, len(train_df) // 20)),
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
            "num_threads": 1,
            "deterministic": True,
            "seed": self.spec.seed,
            "bagging_seed": self.spec.seed + 1,
            "feature_fraction_seed": self.spec.seed + 2,
            "verbosity": -1,
        }
        if split < len(train_df):
            dtrain = lgb.Dataset(X[:split], label=y[:split], free_raw_data=False)
            dval = lgb.Dataset(X[split:], label=y[split:], reference=dtrain, free_raw_data=False)
            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=self.spec.n_estimators,
                valid_sets=[dval],
                callbacks=[lgb.early_stopping(15, verbose=False)],
            )
        else:
            dtrain = lgb.Dataset(X, label=y, free_raw_data=False)
            booster = lgb.train(params, dtrain, num_boost_round=self.spec.n_estimators)

        self.booster = booster
        self.backend = "lgbm"

    def predict_proba_up(self, rows: pd.DataFrame) -> np.ndarray:
        """特徴量行 DataFrame に対して上昇確率 `p_up` (0.0〜1.0) を返す。"""
        if rows.empty:
            return np.array([], dtype=float)
        if self.booster is not None:
            X = rows[WF_FEATURE_COLS].to_numpy(dtype=np.float64)
            return np.asarray(self.booster.predict(X), dtype=float)
        # ルールベース（通貨強弱差＋中期モメンタム＋RSI過熱抑制）
        score = (
            1.4 * np.tanh(rows["str_diff_6"].to_numpy() * 150.0)
            + 0.8 * np.tanh(rows["str_diff_24"].to_numpy() * 80.0)
            - 0.4 * np.tanh((rows["rsi14"].to_numpy() - 50.0) / 20.0)
        )
        return 1.0 / (1.0 + np.exp(-score))


# ==============================================================================
# 4. ローリング・ウォークフォワード検証エンジン
# ==============================================================================


@dataclass
class SimPosition:
    """バックテスト内の保有ポジション状態。"""

    pos_id: int
    fold_id: int
    pair: str
    strategy: str
    side: str
    units: int
    opened_at: pd.Timestamp
    entry_price: float
    sl: float
    tp: float
    sl_state: str
    be_trigger: float
    trail_dist: float
    max_hold_bars: int
    entry_cost_pips: float
    bars_held: int = 0


@dataclass
class TradeRecord:
    """決済済みトレード記録（コスト内訳つき）。"""

    pos_id: int
    fold_id: int
    pair: str
    strategy: str
    side: str
    units: int
    opened_at: pd.Timestamp
    closed_at: pd.Timestamp
    entry_price: float
    exit_price: float
    reason: str
    bars_held: int
    pips: float
    pl_jpy: float
    spread_slip_cost_pips: float
    be_slip_pips: float


@dataclass(frozen=True)
class WFFoldWindow:
    """1つのウォークフォワード Fold の期間定義。"""

    fold_id: int
    is_start: pd.Timestamp
    is_end: pd.Timestamp
    oos_start: pd.Timestamp
    oos_end: pd.Timestamp


@dataclass
class WFFoldSummary:
    """Fold ごとの IS/OOS 検証サマリー。"""

    fold_id: int
    is_start: str
    is_end: str
    oos_start: str
    oos_end: str
    is_train_samples: int
    model_backend: str
    oos_trades: int
    oos_win_rate: float
    oos_pf: float
    oos_pl_jpy: float
    oos_max_dd_pct: float


@dataclass(frozen=True)
class AcceptanceCriteria:
    """未知期間（OOS）戦略採用の合格基準。1つでも未達なら自動棄却（REJECTED）。"""

    min_pf: float = 1.15
    max_dd_pct: float = 0.15  # 15.0%
    min_trades: int = 100


@dataclass
class AcceptanceJudgment:
    """合格基準に対する判定結果。"""

    status: str  # "ACCEPTED" | "REJECTED"
    passed_pf: bool
    passed_dd: bool
    passed_trades: bool
    reasons: list[str]


@dataclass
class WFBacktestResult:
    """ローリング・ウォークフォワード全体の検証結果。"""

    strategy_name: str
    timeframe: str
    pairs: list[str]
    initial_balance: float
    final_balance: float
    total_trades: int
    win_rate: float
    profit_factor: float
    total_pl_jpy: float
    total_pips: float
    max_drawdown_jpy: float
    max_drawdown_pct: float
    total_cost_pips: float
    be_exit_count: int
    be_neg_slip_count: int
    folds: list[WFFoldSummary]
    trades: list[TradeRecord]
    equity_curve: pd.DataFrame
    judgment: AcceptanceJudgment
    by_pair: dict[str, dict]


def compute_profit_factor(pls: list[float] | np.ndarray) -> float:
    """損益配列から Profit Factor（総利益 ÷ 総損失）を算出する。"""
    arr = np.asarray(pls, dtype=float)
    if arr.size == 0:
        return 0.0
    gp = float(arr[arr > 0].sum())
    gl = float(np.abs(arr[arr < 0].sum()))
    if gl == 0.0:
        return 99.99 if gp > 0.0 else 0.0
    return gp / gl


def evaluate_acceptance(
    profit_factor: float,
    max_drawdown_pct: float,
    total_trades: int,
    criteria: AcceptanceCriteria = AcceptanceCriteria(),
) -> AcceptanceJudgment:
    """OOS 成績を合格基準に照らし、未達項目があれば自動 `REJECTED` と判定する。"""
    passed_pf = profit_factor >= criteria.min_pf
    passed_dd = max_drawdown_pct <= criteria.max_dd_pct
    passed_trades = total_trades >= criteria.min_trades

    reasons: list[str] = []
    if not passed_pf:
        reasons.append(f"OOS PF {profit_factor:.3f} < 基準 {criteria.min_pf:.2f}")
    if not passed_dd:
        reasons.append(f"OOS 最大DD {max_drawdown_pct * 100:.2f}% > 基準 {criteria.max_dd_pct * 100:.2f}%")
    if not passed_trades:
        reasons.append(f"OOS 取引数 {total_trades} < 基準 {criteria.min_trades}")

    status = "ACCEPTED" if (passed_pf and passed_dd and passed_trades) else "REJECTED"
    return AcceptanceJudgment(
        status=status,
        passed_pf=passed_pf,
        passed_dd=passed_dd,
        passed_trades=passed_trades,
        reasons=reasons,
    )


def generate_walk_forward_folds(
    timestamps: pd.DatetimeIndex,
    is_days: int = 240,
    oos_days: int = 60,
    step_days: int | None = None,
) -> list[WFFoldWindow]:
    """確定時刻列から非重複ローリング IS/OOS Fold リストを生成する。"""
    if len(timestamps) == 0:
        return []
    ts_sorted = pd.DatetimeIndex(timestamps).sort_values().unique()
    first_ts = ts_sorted[0]
    last_ts = ts_sorted[-1]

    is_delta = pd.Timedelta(days=is_days)
    oos_delta = pd.Timedelta(days=oos_days)
    step_delta = pd.Timedelta(days=step_days if step_days is not None else oos_days)

    folds: list[WFFoldWindow] = []
    k = 0
    while True:
        is_start = first_ts + k * step_delta
        is_end = is_start + is_delta
        oos_start = is_end
        if oos_start >= last_ts:
            break
        oos_end = min(oos_start + oos_delta, last_ts)
        has_is = ((ts_sorted >= is_start) & (ts_sorted <= is_end)).sum() >= 30
        has_oos = ((ts_sorted > oos_start) & (ts_sorted <= oos_end)).sum() >= 1
        if has_is and has_oos:
            folds.append(
                WFFoldWindow(
                    fold_id=len(folds) + 1,
                    is_start=is_start,
                    is_end=is_end,
                    oos_start=oos_start,
                    oos_end=oos_end,
                )
            )
        if oos_end >= last_ts:
            break
        k += 1
    return folds


class WalkForwardBacktester:
    """`published_at <= t` を厳守するローリング・ウォークフォワード検証エンジン。"""

    def __init__(
        self,
        cost_model: CostModel | None = None,
        initial_balance: float = 17_000_000.0,
        units: int = 10_000,
        criteria: AcceptanceCriteria = AcceptanceCriteria(),
    ):
        self.cost_model = cost_model or CostModel.from_json()
        self.initial_balance = float(initial_balance)
        self.units = int(units)
        self.criteria = criteria

    @staticmethod
    def _jpy_rate(pair: str, current_mids: dict[str, float]) -> float:
        quote = pair[3:]
        rates = {"USDJPY": 150.0, "EURJPY": 162.0, "GBPJPY": 190.0, "AUDJPY": 98.0, "CADJPY": 108.0}
        rates.update(current_mids)
        return quote_to_jpy(quote, rates)

    def _check_and_update_position(
        self,
        pos: SimPosition,
        bar_row: pd.Series,
        now_utc: pd.Timestamp,
        current_mids: dict[str, float],
    ) -> TradeRecord | None:
        """時刻 `now_utc` で確定したバー1本に対して既存ポジションの決済またはSL更新を行う。"""
        pc = self.cost_model.get(pos.pair)
        half_sp = 0.5 * self.cost_model.effective_spread_price(pos.pair)
        base_slip = self.cost_model.effective_slip_price(pos.pair)

        o_mid = float(bar_row["open"])
        h_mid = float(bar_row["high"])
        l_mid = float(bar_row["low"])
        c_mid = float(bar_row["close"])

        pos.bars_held += 1
        exit_price: float | None = None
        reason: str | None = None
        exit_extra_cost_pips = half_sp / pc.pip_size
        be_slip_pips = 0.0

        if pos.side == "BUY":
            bid_o, bid_h, bid_l, bid_c = o_mid - half_sp, h_mid - half_sp, l_mid - half_sp, c_mid - half_sp
            if bid_l <= pos.sl:
                if pos.sl_state == "BE":
                    be_slip_pips = self.cost_model.sample_be_slip_pips(pos.pair, pos.opened_at)
                    be_slip_px = be_slip_pips * pc.pip_size
                    exit_price = min(pos.sl - be_slip_px, bid_o)
                    reason = "BE"
                    exit_extra_cost_pips += be_slip_pips
                else:
                    exit_price = min(pos.sl, bid_o) - base_slip
                    reason = "TRAIL" if pos.sl_state == "TRAIL" else "SL"
                    exit_extra_cost_pips += base_slip / pc.pip_size
            elif bid_h >= pos.tp:
                exit_price = max(pos.tp, bid_o)
                reason = "TP"
            elif pos.bars_held >= pos.max_hold_bars:
                exit_price = bid_c - base_slip
                reason = "TIME"
                exit_extra_cost_pips += base_slip / pc.pip_size
            else:
                # 次のバー以降に有効となる建値移動・トレーリング更新
                if pos.sl_state == "INITIAL" and (bid_h - pos.entry_price) >= pos.be_trigger:
                    pos.sl = max(pos.sl, pos.entry_price)
                    pos.sl_state = "BE"
                if pos.trail_dist > 0 and (bid_h - pos.entry_price) >= pos.be_trigger:
                    new_sl = bid_h - pos.trail_dist
                    if new_sl > pos.sl:
                        pos.sl = new_sl
                        pos.sl_state = "TRAIL"
        else:
            ask_o, ask_h, ask_l, ask_c = o_mid + half_sp, h_mid + half_sp, l_mid + half_sp, c_mid + half_sp
            if ask_h >= pos.sl:
                if pos.sl_state == "BE":
                    be_slip_pips = self.cost_model.sample_be_slip_pips(pos.pair, pos.opened_at)
                    be_slip_px = be_slip_pips * pc.pip_size
                    exit_price = max(pos.sl + be_slip_px, ask_o)
                    reason = "BE"
                    exit_extra_cost_pips += be_slip_pips
                else:
                    exit_price = max(pos.sl, ask_o) + base_slip
                    reason = "TRAIL" if pos.sl_state == "TRAIL" else "SL"
                    exit_extra_cost_pips += base_slip / pc.pip_size
            elif ask_l <= pos.tp:
                exit_price = min(pos.tp, ask_o)
                reason = "TP"
            elif pos.bars_held >= pos.max_hold_bars:
                exit_price = ask_c + base_slip
                reason = "TIME"
                exit_extra_cost_pips += base_slip / pc.pip_size
            else:
                if pos.sl_state == "INITIAL" and (pos.entry_price - ask_l) >= pos.be_trigger:
                    pos.sl = min(pos.sl, pos.entry_price)
                    pos.sl_state = "BE"
                if pos.trail_dist > 0 and (pos.entry_price - ask_l) >= pos.be_trigger:
                    new_sl = ask_l + pos.trail_dist
                    if new_sl < pos.sl:
                        pos.sl = new_sl
                        pos.sl_state = "TRAIL"

        if exit_price is None or reason is None:
            return None

        diff = (exit_price - pos.entry_price) if pos.side == "BUY" else (pos.entry_price - exit_price)
        pips = diff / pc.pip_size
        pl_jpy = diff * pos.units * self._jpy_rate(pos.pair, current_mids)
        return TradeRecord(
            pos_id=pos.pos_id,
            fold_id=pos.fold_id,
            pair=pos.pair,
            strategy=pos.strategy,
            side=pos.side,
            units=pos.units,
            opened_at=pos.opened_at,
            closed_at=now_utc,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            reason=reason,
            bars_held=pos.bars_held,
            pips=float(pips),
            pl_jpy=float(pl_jpy),
            spread_slip_cost_pips=float(pos.entry_cost_pips + exit_extra_cost_pips),
            be_slip_pips=float(be_slip_pips),
        )

    def _force_close(
        self,
        pos: SimPosition,
        mid: float,
        now_utc: pd.Timestamp,
        current_mids: dict[str, float],
        reason: str = "FOLD_END",
    ) -> TradeRecord:
        pc = self.cost_model.get(pos.pair)
        half_sp = 0.5 * self.cost_model.effective_spread_price(pos.pair)
        base_slip = self.cost_model.effective_slip_price(pos.pair)
        if pos.side == "BUY":
            exit_price = mid - half_sp - base_slip
        else:
            exit_price = mid + half_sp + base_slip
        diff = (exit_price - pos.entry_price) if pos.side == "BUY" else (pos.entry_price - exit_price)
        pips = diff / pc.pip_size
        pl_jpy = diff * pos.units * self._jpy_rate(pos.pair, current_mids)
        exit_cost_pips = (half_sp + base_slip) / pc.pip_size
        return TradeRecord(
            pos_id=pos.pos_id,
            fold_id=pos.fold_id,
            pair=pos.pair,
            strategy=pos.strategy,
            side=pos.side,
            units=pos.units,
            opened_at=pos.opened_at,
            closed_at=now_utc,
            entry_price=pos.entry_price,
            exit_price=exit_price,
            reason=reason,
            bars_held=pos.bars_held,
            pips=float(pips),
            pl_jpy=float(pl_jpy),
            spread_slip_cost_pips=float(pos.entry_cost_pips + exit_cost_pips),
            be_slip_pips=0.0,
        )

    def _unrealized_pl_jpy(self, open_positions: list[SimPosition], current_mids: dict[str, float]) -> float:
        total = 0.0
        for pos in open_positions:
            mid = current_mids.get(pos.pair)
            if mid is None:
                continue
            half_sp = 0.5 * self.cost_model.effective_spread_price(pos.pair)
            mark = (mid - half_sp) if pos.side == "BUY" else (mid + half_sp)
            diff = (mark - pos.entry_price) if pos.side == "BUY" else (pos.entry_price - mark)
            total += diff * pos.units * self._jpy_rate(pos.pair, current_mids)
        return total

    def run(
        self,
        bars_by_pair: dict[str, pd.DataFrame],
        timeframe: str,
        spec: StrategySpec = StrategySpec(),
        is_days: int = 240,
        oos_days: int = 60,
        step_days: int | None = None,
        as_of_limit: datetime | pd.Timestamp | None = None,
        close_at_fold_end: bool = True,
    ) -> WFBacktestResult:
        """ローリング・ウォークフォワード検証を実行し、合否判定付き結果を返す。"""
        if timeframe not in TIMEFRAME_DELTA:
            raise ValueError(f"未対応の timeframe: {timeframe}")

        prepared: dict[str, pd.DataFrame] = {}
        for p, df in bars_by_pair.items():
            if df is None or df.empty:
                continue
            norm = df if "published_at" in df.columns else attach_published_at(df, timeframe)
            if as_of_limit is not None:
                norm = slice_as_of(norm, as_of_limit)
            if not norm.empty:
                prepared[p] = norm

        all_pub = sorted(
            {ts for df in prepared.values() for ts in pd.DatetimeIndex(df["published_at"])}
        )
        pub_index = pd.DatetimeIndex(all_pub, tz="UTC") if all_pub else pd.DatetimeIndex([], tz="UTC")
        folds = generate_walk_forward_folds(pub_index, is_days=is_days, oos_days=oos_days, step_days=step_days)

        balance = self.initial_balance
        peak_equity = self.initial_balance
        max_dd_jpy = 0.0
        max_dd_pct = 0.0

        all_trades: list[TradeRecord] = []
        fold_summaries: list[WFFoldSummary] = []
        equity_points: list[dict] = []
        open_positions: list[SimPosition] = []
        current_mids: dict[str, float] = {}
        next_pos_id = 1

        for fold in folds:
            # 1) In-Sample 学習: `published_at <= fold.is_end` かつ `target_published_at <= fold.is_end` のみ使用
            train_df = build_is_training_dataset(
                prepared,
                is_start=fold.is_start,
                is_end=fold.is_end,
                horizon=spec.horizon,
            )
            predictor = FoldPredictor(spec)
            predictor.fit(train_df)

            # 2) OOS 期間内の検証: `published_at <= fold.oos_end` にスライスした上で時刻順ステップ実行
            sliced_for_fold = {p: slice_as_of(df, fold.oos_end) for p, df in prepared.items()}
            causal_feats = build_causal_features(sliced_for_fold)
            feat_by_pub: dict[str, pd.DataFrame] = {
                p: f.set_index("published_at", drop=False) for p, f in causal_feats.items()
            }

            # IS 終了時点までの最新既知レート（`published_at <= fold.is_end`）で円換算テーブルを初期化
            for p, f in causal_feats.items():
                past = f[f["published_at"] <= fold.is_end]
                if not past.empty:
                    current_mids[p] = float(past["close"].iloc[-1])

            oos_timestamps = pub_index[(pub_index > fold.oos_start) & (pub_index <= fold.oos_end)]
            fold_trades_start_idx = len(all_trades)
            fold_peak = balance
            fold_max_dd_pct = 0.0

            for now_utc in oos_timestamps:
                # 現在時刻 `now_utc` でちょうど確定したバー（`published_at == now_utc`）のみ取得
                just_closed: dict[str, pd.Series] = {}
                for p, f_pub in feat_by_pub.items():
                    if now_utc in f_pub.index:
                        row = f_pub.loc[now_utc]
                        if isinstance(row, pd.DataFrame):
                            row = row.iloc[-1]
                        just_closed[p] = row
                        current_mids[p] = float(row["close"])

                # A. 既存ポジションのSL/TP/BE/時間決済判定（当該時刻より前に建てたポジションのみ）
                still_open: list[SimPosition] = []
                for pos in open_positions:
                    if pos.pair in just_closed and pos.opened_at < now_utc:
                        closed_rec = self._check_and_update_position(
                            pos, just_closed[pos.pair], now_utc, current_mids
                        )
                        if closed_rec is not None:
                            balance += closed_rec.pl_jpy
                            all_trades.append(closed_rec)
                            continue
                    still_open.append(pos)
                open_positions = still_open

                # B. 新規エントリー判定（当該時刻 `now_utc` に確定した特徴量行のみ使用）
                held_pairs = {pos.pair for pos in open_positions}
                slots = spec.max_positions - len(open_positions)
                if slots > 0 and just_closed:
                    cand_rows = [
                        row for p, row in sorted(just_closed.items())
                        if p not in held_pairs and not row[WF_FEATURE_COLS + ["atr"]].isna().any()
                    ]
                    if cand_rows:
                        cand_df = pd.DataFrame(cand_rows)
                        p_ups = predictor.predict_proba_up(cand_df)
                        scored: list[tuple[float, str, str, pd.Series]] = []
                        for idx_row, (_, row) in enumerate(cand_df.iterrows()):
                            pair = str(row["pair"])
                            atr_val = float(row["atr"])
                            if atr_val <= 0:
                                continue
                            eff_sp = self.cost_model.effective_spread_price(pair)
                            eff_slip = self.cost_model.effective_slip_price(pair)
                            sp_atr_ratio = (eff_sp + 2.0 * eff_slip) / atr_val
                            if sp_atr_ratio > spec.max_spread_atr_ratio:
                                continue

                            p_up = float(p_ups[idx_row])
                            side = "BUY" if p_up >= 0.5 else "SELL"
                            win_prob = p_up if side == "BUY" else (1.0 - p_up)
                            if win_prob < spec.score_threshold:
                                continue

                            rr = spec.tp_atr / max(spec.sl_atr, 1e-9)
                            ev = win_prob * rr - (1.0 - win_prob) * 1.0 - sp_atr_ratio
                            if ev < spec.min_ev:
                                continue

                            if spec.max_loss_per_trade_jpy > 0:
                                est_loss_jpy = (
                                    (spec.sl_atr * atr_val + eff_sp + 2.0 * eff_slip)
                                    * self.units
                                    * self._jpy_rate(pair, current_mids)
                                )
                                if est_loss_jpy > spec.max_loss_per_trade_jpy:
                                    continue

                            scored.append((ev, pair, side, row))

                        scored.sort(key=lambda x: x[0], reverse=True)
                        for ev, pair, side, row in scored[:slots]:
                            mid = float(row["close"])
                            atr_val = float(row["atr"])
                            entry_px, entry_cost_pips = self.cost_model.entry_price(pair, side, mid)
                            sl_dist = spec.sl_atr * atr_val
                            tp_dist = spec.tp_atr * atr_val
                            sl_px = (entry_px - sl_dist) if side == "BUY" else (entry_px + sl_dist)
                            tp_px = (entry_px + tp_dist) if side == "BUY" else (entry_px - tp_dist)
                            open_positions.append(
                                SimPosition(
                                    pos_id=next_pos_id,
                                    fold_id=fold.fold_id,
                                    pair=pair,
                                    strategy=spec.name,
                                    side=side,
                                    units=self.units,
                                    opened_at=now_utc,
                                    entry_price=entry_px,
                                    sl=sl_px,
                                    tp=tp_px,
                                    sl_state="INITIAL",
                                    be_trigger=spec.be_trigger_atr * atr_val,
                                    trail_dist=spec.trail_atr * atr_val,
                                    max_hold_bars=spec.max_hold_bars,
                                    entry_cost_pips=entry_cost_pips,
                                )
                            )
                            next_pos_id += 1

                # C. 時価評価エクイティとドローダウン更新
                eq = balance + self._unrealized_pl_jpy(open_positions, current_mids)
                peak_equity = max(peak_equity, eq)
                dd_jpy = peak_equity - eq
                dd_pct = dd_jpy / peak_equity if peak_equity > 0 else 0.0
                max_dd_jpy = max(max_dd_jpy, dd_jpy)
                max_dd_pct = max(max_dd_pct, dd_pct)

                fold_peak = max(fold_peak, eq)
                fold_dd_pct = (fold_peak - eq) / fold_peak if fold_peak > 0 else 0.0
                fold_max_dd_pct = max(fold_max_dd_pct, fold_dd_pct)
                equity_points.append(
                    {
                        "published_at": now_utc,
                        "fold_id": fold.fold_id,
                        "balance": balance,
                        "equity": eq,
                        "drawdown_pct": dd_pct,
                        "open_positions": len(open_positions),
                    }
                )

            # Fold 終端での建玉クローズ（Fold 間の損益独立性を担保）
            if close_at_fold_end and open_positions and len(oos_timestamps) > 0:
                end_ts = oos_timestamps[-1]
                for pos in open_positions:
                    mid = current_mids.get(pos.pair, pos.entry_price)
                    rec = self._force_close(pos, mid, end_ts, current_mids, reason="FOLD_END")
                    balance += rec.pl_jpy
                    all_trades.append(rec)
                open_positions = []
                peak_equity = max(peak_equity, balance)
                dd_jpy = peak_equity - balance
                dd_pct = dd_jpy / peak_equity if peak_equity > 0 else 0.0
                max_dd_jpy = max(max_dd_jpy, dd_jpy)
                max_dd_pct = max(max_dd_pct, dd_pct)

            fold_trades = all_trades[fold_trades_start_idx:]
            f_pls = [t.pl_jpy for t in fold_trades]
            f_wins = sum(1 for v in f_pls if v > 0)
            fold_summaries.append(
                WFFoldSummary(
                    fold_id=fold.fold_id,
                    is_start=str(fold.is_start),
                    is_end=str(fold.is_end),
                    oos_start=str(fold.oos_start),
                    oos_end=str(fold.oos_end),
                    is_train_samples=predictor.train_samples,
                    model_backend=predictor.backend,
                    oos_trades=len(fold_trades),
                    oos_win_rate=(f_wins / len(fold_trades)) if fold_trades else 0.0,
                    oos_pf=compute_profit_factor(f_pls),
                    oos_pl_jpy=float(sum(f_pls)),
                    oos_max_dd_pct=float(fold_max_dd_pct),
                )
            )

        pls = [t.pl_jpy for t in all_trades]
        total_trades = len(all_trades)
        wins = sum(1 for v in pls if v > 0)
        win_rate = (wins / total_trades) if total_trades > 0 else 0.0
        pf = compute_profit_factor(pls)
        total_pl_jpy = float(sum(pls))
        total_pips = float(sum(t.pips for t in all_trades))
        total_cost_pips = float(sum(t.spread_slip_cost_pips for t in all_trades))
        be_exits = [t for t in all_trades if t.reason == "BE"]
        be_neg_count = sum(1 for t in be_exits if t.be_slip_pips > 0)

        by_pair: dict[str, dict] = {}
        for p in sorted(prepared.keys()):
            pt = [t for t in all_trades if t.pair == p]
            p_pls = [t.pl_jpy for t in pt]
            by_pair[p] = {
                "trades": len(pt),
                "win_rate": round((sum(1 for v in p_pls if v > 0) / len(pt)), 4) if pt else 0.0,
                "pf": round(compute_profit_factor(p_pls), 3),
                "pl_jpy": round(float(sum(p_pls)), 1),
                "pips": round(float(sum(t.pips for t in pt)), 2),
                "cost_pips": round(float(sum(t.spread_slip_cost_pips for t in pt)), 2),
            }

        judgment = evaluate_acceptance(pf, max_dd_pct, total_trades, self.criteria)
        eq_df = pd.DataFrame(equity_points)

        return WFBacktestResult(
            strategy_name=spec.name,
            timeframe=timeframe,
            pairs=sorted(prepared.keys()),
            initial_balance=self.initial_balance,
            final_balance=balance,
            total_trades=total_trades,
            win_rate=win_rate,
            profit_factor=pf,
            total_pl_jpy=total_pl_jpy,
            total_pips=total_pips,
            max_drawdown_jpy=max_dd_jpy,
            max_drawdown_pct=max_dd_pct,
            total_cost_pips=total_cost_pips,
            be_exit_count=len(be_exits),
            be_neg_slip_count=be_neg_count,
            folds=fold_summaries,
            trades=all_trades,
            equity_curve=eq_df,
            judgment=judgment,
            by_pair=by_pair,
        )


# ==============================================================================
# 5. 自動棄却判定レポート生成（reports/phase1_wf_report.md）
# ==============================================================================


def write_phase1_report(
    results: list[WFBacktestResult],
    data_summaries: dict[str, list[dict]],
    cost_model: CostModel,
    criteria: AcceptanceCriteria = AcceptanceCriteria(),
    output_path: str | Path | None = None,
) -> Path:
    """ウォークフォワード検証結果と自動合否（ACCEPTED / REJECTED）を Markdown レポートに出力する。"""
    out_path = Path(output_path) if output_path else (ROOT / "reports" / "phase1_wf_report.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines: list[str] = [
        "# Phase 1: 複数年ウォークフォワード検証 ＆ 自動棄却判定レポート",
        "",
        f"- **生成日時:** {generated_at}",
        f"- **合格基準（未知期間 OOS 合算）:** `PF >= {criteria.min_pf:.2f}` / `最大DD <= {criteria.max_dd_pct * 100:.1f}%` / `取引数 >= {criteria.min_trades}`",
        "- **未来参照防止仕様:** 全バーに足確定時刻 `published_at = open_ts + timeframe` を付与し、時刻 `t` では `published_at <= t` のみ参照。In-Sample 学習ラベルも `target_published_at <= is_end` で Horizon Purge 済み。",
        "",
        "## 1. キャッシュ済み複数年 OHLCV データ概要（`data/raw/`）",
        "",
        "| 時間足 | 通貨ペア | バー数 | 開始時刻 (UTC) | 最終確定時刻 `published_at` (UTC) |",
        "|---|---|---:|---|---|",
    ]

    for tf, rows in data_summaries.items():
        for r in rows:
            lines.append(
                f"| `{tf}` | `{r['pair']}` | {r['bars']:,} | {r['start']} | {r['last_published_at']} |"
            )

    lines.extend([
        "",
        "## 2. 適用した実測コストプロファイル（`data/derived/cost_profile.json`）",
        "",
        "| 通貨ペア | 基本スプレッド (pips) | 片道ベース滑り (pips) | BEマイナス滑り発生率 | BE平均マイナス滑り幅 (pips) |",
        "|---|---:|---:|---:|---:|",
    ])
    for p in MAJOR_PAIRS:
        pc = cost_model.get(p)
        lines.append(
            f"| `{p}` | {pc.spread_pips:.2f} | {pc.base_slippage_pips:.3f} | {pc.be_negative_slip_rate * 100:.1f}% | {pc.be_avg_neg_slip_pips:.3f} |"
        )

    lines.extend([
        "",
        "## 3. 戦略別ウォークフォワード総合判定（OOS 未知期間）",
        "",
        "| 戦略名 | 時間足 | Fold数 | OOS取引数 | 勝率 | OOS PF | OOS純損益 (円) | 最大DD (%) | 累計コスト (pips) | 判定 | 棄却/合格理由 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ])
    for res in results:
        badge = "**ACCEPTED（合格）**" if res.judgment.status == "ACCEPTED" else "**REJECTED（棄却）**"
        reason_str = "全基準クリア" if not res.judgment.reasons else " / ".join(res.judgment.reasons)
        lines.append(
            f"| `{res.strategy_name}` | `{res.timeframe}` | {len(res.folds)} | {res.total_trades} | "
            f"{res.win_rate * 100:.1f}% | {res.profit_factor:.3f} | {res.total_pl_jpy:+,.0f} | "
            f"{res.max_drawdown_pct * 100:.2f}% | {res.total_cost_pips:,.1f} | {badge} | {reason_str} |"
        )

    for res in results:
        lines.extend([
            "",
            f"---",
            "",
            f"## 4. 詳細内訳: `{res.strategy_name}` (`{res.timeframe}`) — {res.judgment.status}",
            "",
            f"- **初期残高 → 最終残高:** {res.initial_balance:,.0f} 円 → {res.final_balance:,.0f} 円（`{res.total_pl_jpy:+,.0f} 円` / `{res.total_pips:+,.1f} pips`）",
            f"- **最大ドローダウン:** {res.max_drawdown_jpy:,.0f} 円（`{res.max_drawdown_pct * 100:.2f}%`）",
            f"- **建値決済(BE)発動:** {res.be_exit_count} 回（うちマイナス滑り発生 {res.be_neg_slip_count} 回）",
            "",
            "### Fold 別 Out-of-Sample 推移",
            "",
            "| Fold | IS 期間 (UTC) | OOS 期間 (UTC) | IS学習件数 | モデル | OOS取引数 | 勝率 | PF | 損益 (円) | Fold DD (%) |",
            "|---:|---|---|---:|---|---:|---:|---:|---:|---:|",
        ])
        for f in res.folds:
            lines.append(
                f"| {f.fold_id} | {f.is_start[:10]}〜{f.is_end[:10]} | {f.oos_start[:10]}〜{f.oos_end[:10]} | "
                f"{f.is_train_samples:,} | `{f.model_backend}` | {f.oos_trades} | {f.oos_win_rate * 100:.1f}% | "
                f"{f.oos_pf:.2f} | {f.oos_pl_jpy:+,.0f} | {f.oos_max_dd_pct * 100:.2f}% |"
            )

        lines.extend([
            "",
            "### 通貨ペア別 OOS 成績",
            "",
            "| 通貨ペア | 取引数 | 勝率 | PF | 損益 (円) | 獲得pips | 負担コスト (pips) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for p, st in res.by_pair.items():
            lines.append(
                f"| `{p}` | {st['trades']} | {st['win_rate'] * 100:.1f}% | {st['pf']:.2f} | "
                f"{st['pl_jpy']:+,.0f} | {st['pips']:+,.1f} | {st['cost_pips']:,.1f} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def run_phase1_pipeline(refresh: bool = False) -> tuple[list[WFBacktestResult], Path]:
    """主要5ペアの 1d / 1h / 4h を取得・キャッシュし、複数戦略のWF検証とレポート出力を実行する。"""
    loader = HistoricalDataLoader()
    cost_model = CostModel.from_json()
    criteria = AcceptanceCriteria(min_pf=1.15, max_dd_pct=0.15, min_trades=100)
    bt = WalkForwardBacktester(cost_model=cost_model, criteria=criteria)

    bars_1d = loader.load_many(MAJOR_PAIRS, timeframe="1d", years=10.0, refresh=refresh)
    bars_1h = loader.load_many(MAJOR_PAIRS, timeframe="1h", years=5.0, refresh=refresh)
    bars_4h = loader.load_many(MAJOR_PAIRS, timeframe="4h", years=5.0, refresh=refresh)

    data_summaries = {
        "1d": loader.summarize(bars_1d),
        "4h": loader.summarize(bars_4h),
        "1h": loader.summarize(bars_1h),
    }

    configs: list[tuple[dict[str, pd.DataFrame], str, StrategySpec, int, int]] = [
        (
            bars_1h,
            "1h",
            StrategySpec(
                name="LGBM_SCALP_1H",
                model_type="lgbm",
                horizon=3,
                score_threshold=0.55,
                min_ev=0.10,
                max_spread_atr_ratio=0.20,
                tp_atr=1.5,
                sl_atr=1.0,
                be_trigger_atr=0.7,
                trail_atr=0.0,
                max_hold_bars=12,
                max_positions=5,
            ),
            180,
            60,
        ),
        (
            bars_1h,
            "1h",
            StrategySpec(
                name="LGBM_SWING_1H",
                model_type="lgbm",
                horizon=6,
                score_threshold=0.57,
                min_ev=0.18,
                max_spread_atr_ratio=0.18,
                tp_atr=3.5,
                sl_atr=2.0,
                be_trigger_atr=1.5,
                trail_atr=1.8,
                max_hold_bars=36,
                max_positions=5,
            ),
            180,
            60,
        ),
        (
            bars_4h,
            "4h",
            StrategySpec(
                name="LGBM_SWING_4H",
                model_type="lgbm",
                horizon=6,
                score_threshold=0.56,
                min_ev=0.15,
                max_spread_atr_ratio=0.20,
                tp_atr=3.0,
                sl_atr=2.0,
                be_trigger_atr=1.4,
                trail_atr=1.6,
                max_hold_bars=24,
                max_positions=5,
                min_train_samples=150,
            ),
            240,
            60,
        ),
        (
            bars_1d,
            "1d",
            StrategySpec(
                name="LGBM_SWING_1D_10Y",
                model_type="lgbm",
                horizon=5,
                score_threshold=0.55,
                min_ev=0.10,
                max_spread_atr_ratio=0.20,
                tp_atr=2.5,
                sl_atr=1.8,
                be_trigger_atr=1.2,
                trail_atr=1.5,
                max_hold_bars=15,
                max_positions=5,
            ),
            1095,
            365,
        ),
    ]

    results: list[WFBacktestResult] = []
    for bars, tf, spec, is_d, oos_d in configs:
        res = bt.run(bars, timeframe=tf, spec=spec, is_days=is_d, oos_days=oos_d)
        results.append(res)

    report_path = write_phase1_report(results, data_summaries, cost_model, criteria)
    return results, report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1: 複数年データ取得 ＆ ローリングWF検証")
    parser.add_argument("--refresh", action="store_true", help="yfinance から再取得してキャッシュを更新する")
    args = parser.parse_args()

    results, report_path = run_phase1_pipeline(refresh=args.refresh)
    print(f"=== Phase 1 Walk-Forward Summary (report: {report_path.name}) ===")
    for r in results:
        reasons = "OK" if not r.judgment.reasons else "; ".join(r.judgment.reasons)
        print(
            f"[{r.judgment.status}] {r.strategy_name} ({r.timeframe}): "
            f"folds={len(r.folds)} trades={r.total_trades} win={r.win_rate * 100:.1f}% "
            f"PF={r.profit_factor:.3f} DD={r.max_drawdown_pct * 100:.2f}% "
            f"PL={r.total_pl_jpy:+,.0f}JPY ({reasons})"
        )


if __name__ == "__main__":
    main()
