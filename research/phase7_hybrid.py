"""Phase 7: 15通貨ペア × ルールベース戦略 ＋ トリプルバリア・メタラベリング ＋ Zスコア相対選定エンジン。

設計目的（Phase 6 の構造的課題の解決）:
1. LightGBM 単体の「1〜4本木・確率崩壊による1か月フリーズ」と「BUY 95〜100% 偏重」を解消するため、
   - 第1段階（プライマリ）: 対称なルールベース戦略（トレンド・ブレイクアウト＋トレンド押し目反転）で方向と候補を安定供給
   - 第2段階（セカンダリ）: トリプルバリア（TP/SL/TIME先着・実測コスト込み）を教師ラベルとした LightGBM メタラベリングでダマシを除去
2. モデル出力の分散が月ごとに変動しても稼働が止まらないよう、In-Sample 分布基準の **Zスコア相対ゲート** と順位選定を導入。
3. 未来参照ゼロ（`published_at <= t`、IS 学習時の `exit_published_at <= is_end` 厳格 Purge）、
   実測コスト（`CostModel`）、Phase 6 防御（`ADVERSE_ONLY` CB・`SMART_ESCAPE`・因果 `MacroRegimeFilter`）を完全統合。
4. デフォルト実行モードは `FORWARD_PAPER` とし、`LIVE` 実弾発注は `enforce_execution_mode()` でハードロック維持。
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ENGINE_SRC = ROOT / "engine" / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ENGINE_SRC) not in sys.path:
    sys.path.insert(0, str(ENGINE_SRC))

from config import PAIRS, quote_to_jpy  # noqa: E402
from macro_feed.store import MacroStore  # noqa: E402
from research.backtester import (  # noqa: E402
    WF_FEATURE_COLS,
    AcceptanceCriteria,
    AcceptanceJudgment,
    CostModel,
    TradeRecord,
    WFFoldSummary,
    build_causal_features,
    compute_profit_factor,
    evaluate_acceptance,
    generate_walk_forward_folds,
)
from research.data_loader import TIMEFRAME_DELTA, attach_published_at  # noqa: E402
from research.macro_regime_filter import MacroRegimeFilter  # noqa: E402
from risk_guard.controller import RiskGuardController  # noqa: E402
from risk_guard.schemas import (  # noqa: E402
    EXECUTION_MODE_DEFAULT,
    GuardDecision,
    enforce_execution_mode,
    evaluate_smart_escape_position,
)
from risk_guard.tier1_guard import (  # noqa: E402
    MarketAnomalyInput,
    Tier1Config,
    Tier1Guard,
    evaluate_adverse_cb_position,
)
from risk_guard.tier2_llm_judge import Tier2Config, Tier2LLMJudge  # noqa: E402

ALL_15_PAIRS: tuple[str, ...] = tuple(PAIRS.keys())

META_EXTRA_COLS: list[str] = [
    "ema_spread_atr",
    "adx14",
    "bb_z20",
    "bar_body_atr",
    "ret_12",
    "ret_48",
    "side_sign",
    "setup_type_id",
]
META_FEATURE_COLS: list[str] = WF_FEATURE_COLS + META_EXTRA_COLS


@dataclass(frozen=True)
class HybridStrategyConfig:
    """Phase 7 折衷案（ルールベース＋トリプルバリア・メタラベリング＋Zスコア選定）の固定仕様。"""

    name: str = "P7_B_hybrid_meta_z"
    primary_mode: str = "legacy_1h"     # "legacy_1h" | "trend_carry_4h" | "mean_reversion_1h" | "session_flow_1h" | "yz_portfolio_1h"
    sl_atr: float = 2.5
    tp_atr: float = 3.5
    max_hold_bars: int = 36
    max_positions: int = 6
    max_spread_atr_ratio: float = 0.22
    # 平均回帰 (Y) パラメータ
    mr_bb_z: float = 2.0
    mr_rsi_low: float = 30.0
    mr_rsi_high: float = 70.0
    mr_adx_max: float = 30.0
    # セッション実需 (Z) 窓フィルター（"tokyo", "london", "ny"）
    session_windows: tuple[str, ...] = ("tokyo", "london", "ny")
    # プライマリルール戦略パラメータ
    donchian_window: int = 20
    adx_min_breakout: float = 18.0
    pullback_z_thresh: float = 0.8
    pullback_rsi_low: float = 42.0
    pullback_rsi_high: float = 58.0
    enable_breakout: bool = True
    enable_pullback: bool = True
    # セカンダリ（トリプルバリア・メタラベリング＋Zスコア相対ゲート）
    use_meta_labeling: bool = True
    z_score_threshold: float = 0.0      # IS 分布基準 Z >= 0.0（上位約50%の有望セットアップを選抜）
    min_meta_samples: int = 80
    n_estimators: int = 80
    seed: int = 42
    # IS 動的ペア選別（15ペア対応）
    use_is_pair_selector: bool = False
    is_min_pf: float = 1.00
    is_min_trades: int = 10
    is_max_excluded: int = 4
    is_min_active: int = 5
    # 防御統合
    guard_enabled: bool = True
    use_macro_regime: bool = True


def _causal_adx(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    """純後方計算による Wilder ADX(n) を返す（未来参照ゼロ）。"""
    up = high.diff()
    down = -low.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=high.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=high.index)
    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    tr_s = tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean().replace(0.0, np.nan)
    plus_di = 100.0 * plus_dm.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean() / tr_s
    minus_di = 100.0 * minus_dm.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean() / tr_s
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan)
    return dx.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def build_hybrid_causal_features(
    bars_by_pair: dict[str, pd.DataFrame],
    cfg: HybridStrategyConfig,
) -> dict[str, pd.DataFrame]:
    """既存の因果特徴量に、プライマリルール＆メタ用特徴量・プライマリ候補シグナルを純後方で付加する。"""
    base_feats = build_causal_features(bars_by_pair)
    out: dict[str, pd.DataFrame] = {}

    for pair, f in base_feats.items():
        df = f.copy()
        c = df["close"]
        h = df["high"]
        lo = df["low"]
        o = df["open"]
        a = df["atr"].replace(0.0, np.nan)
        lc = np.log(c)

        ema20 = c.ewm(span=20, adjust=False).mean()
        ema50 = c.ewm(span=50, adjust=False).mean()
        sma20 = c.rolling(20).mean()
        std20 = c.rolling(20).std().replace(0.0, np.nan)

        # ドンチャン高安は必ず shift(1) で前バーまでを参照（現在バーを含めない）
        don_hi = h.shift(1).rolling(cfg.donchian_window).max()
        don_lo = lo.shift(1).rolling(cfg.donchian_window).min()
        adx14 = _causal_adx(h, lo, c, n=14)

        df["ema_spread_atr"] = (ema20 - ema50) / a
        df["adx14"] = adx14
        df["bb_z20"] = (c - sma20) / std20
        df["bar_body_atr"] = (c - o) / a
        df["ret_12"] = lc.diff(12)
        df["ret_48"] = lc.diff(48)

        # プライマリ候補シグナル（primary_mode に応じた買い/売り対称ルール・すべて純後方）
        if cfg.primary_mode == "trend_carry_4h":
            spec_p = PAIRS.get(pair)
            pos_carry_buy = (spec_p is not None and spec_p.swap_long > 0)
            pos_carry_sell = (spec_p is not None and spec_p.swap_short > 0)
            trend_buy = (
                (ema20 > ema50)
                & (df["str_diff_24"] > 0.0)
                & ((c > don_hi) | ((df["ret_6"] > 0.0) & (df["z_sma20"] <= 0.3) & (c > o)))
                & (pos_carry_buy | (adx14 >= 22.0))
            )
            trend_sell = (
                (ema20 < ema50)
                & (df["str_diff_24"] < 0.0)
                & ((c < don_lo) | ((df["ret_6"] < 0.0) & (df["z_sma20"] >= -0.3) & (c < o)))
                & (pos_carry_sell | (adx14 >= 22.0))
            )
            primary_side = np.where(trend_buy, "BUY", np.where(trend_sell, "SELL", ""))
            setup_type_id = np.where((c > don_hi) | (c < don_lo), 1.0, np.where(trend_buy | trend_sell, 0.0, -1.0))

        elif cfg.primary_mode == "mean_reversion_1h":
            mr_buy = (
                (df["bb_z20"] <= -cfg.mr_bb_z)
                & (df["rsi14"] <= cfg.mr_rsi_low)
                & (adx14 < cfg.mr_adx_max)
                & (c > o)
            )
            mr_sell = (
                (df["bb_z20"] >= cfg.mr_bb_z)
                & (df["rsi14"] >= cfg.mr_rsi_high)
                & (adx14 < cfg.mr_adx_max)
                & (c < o)
            )
            primary_side = np.where(mr_buy, "BUY", np.where(mr_sell, "SELL", ""))
            setup_type_id = np.where(mr_buy | mr_sell, 0.0, -1.0)

        elif cfg.primary_mode == "session_flow_1h":
            pub_hour = pd.DatetimeIndex(df["published_at"]).hour
            asia_hi = h.shift(1).rolling(8).max()
            asia_lo = lo.shift(1).rolling(8).min()
            wins = set(cfg.session_windows)

            # 1) 東京実需窓 (00-02 UTC = 09-11 JST)
            tok_win = pub_hour.isin([0, 1, 2]) if "tokyo" in wins else pd.Series(False, index=df.index)
            tok_buy = tok_win & (df["str_diff_6"] > 0.0) & (df["ret_3"] > 0.0) & (df["bar_body_atr"] > 0.25)
            tok_sell = tok_win & (df["str_diff_6"] < 0.0) & (df["ret_3"] < 0.0) & (df["bar_body_atr"] < -0.25)

            # 2) ロンドン初動窓 (07-09 UTC = 16-18 JST): 直前8時間レンジのブレイク
            ldn_win = pub_hour.isin([7, 8, 9]) if "london" in wins else pd.Series(False, index=df.index)
            ldn_buy = ldn_win & (c > asia_hi) & (df["str_diff_6"] > 0.0)
            ldn_sell = ldn_win & (c < asia_lo) & (df["str_diff_6"] < 0.0)

            # 3) NY初動窓 (13-15 UTC = 22-24 JST): 欧州モメンタム継続
            ny_win = pub_hour.isin([13, 14, 15]) if "ny" in wins else pd.Series(False, index=df.index)
            ny_buy = ny_win & (df["ret_6"] > 0.0) & (ema20 > ema50) & (df["bar_body_atr"] > 0.25)
            ny_sell = ny_win & (df["ret_6"] < 0.0) & (ema20 < ema50) & (df["bar_body_atr"] < -0.25)

            sf_buy = tok_buy | ldn_buy | ny_buy
            sf_sell = tok_sell | ldn_sell | ny_sell
            primary_side = np.where(sf_buy, "BUY", np.where(sf_sell, "SELL", ""))
            setup_type_id = np.where(
                ldn_buy | ldn_sell, 1.0,
                np.where(tok_buy | tok_sell, 2.0, np.where(ny_buy | ny_sell, 3.0, -1.0)),
            )

        elif cfg.primary_mode == "yz_portfolio_1h":
            # 改良Y（平均回帰）と Z（選択セッション窓のみ）の複合ポートフォリオ（純後方）
            mr_buy = (
                (df["bb_z20"] <= -cfg.mr_bb_z)
                & (df["rsi14"] <= cfg.mr_rsi_low)
                & (adx14 < cfg.mr_adx_max)
                & (c > o)
            )
            mr_sell = (
                (df["bb_z20"] >= cfg.mr_bb_z)
                & (df["rsi14"] >= cfg.mr_rsi_high)
                & (adx14 < cfg.mr_adx_max)
                & (c < o)
            )

            pub_hour = pd.DatetimeIndex(df["published_at"]).hour
            asia_hi = h.shift(1).rolling(8).max()
            asia_lo = lo.shift(1).rolling(8).min()
            wins = set(cfg.session_windows)

            tok_win = pub_hour.isin([0, 1, 2]) if "tokyo" in wins else pd.Series(False, index=df.index)
            tok_buy = tok_win & (df["str_diff_6"] > 0.0) & (df["ret_3"] > 0.0) & (df["bar_body_atr"] > 0.25)
            tok_sell = tok_win & (df["str_diff_6"] < 0.0) & (df["ret_3"] < 0.0) & (df["bar_body_atr"] < -0.25)

            ldn_win = pub_hour.isin([7, 8, 9]) if "london" in wins else pd.Series(False, index=df.index)
            ldn_buy = ldn_win & (c > asia_hi) & (df["str_diff_6"] > 0.0)
            ldn_sell = ldn_win & (c < asia_lo) & (df["str_diff_6"] < 0.0)

            ny_win = pub_hour.isin([13, 14, 15]) if "ny" in wins else pd.Series(False, index=df.index)
            ny_buy = ny_win & (df["ret_6"] > 0.0) & (ema20 > ema50) & (df["bar_body_atr"] > 0.25)
            ny_sell = ny_win & (df["ret_6"] < 0.0) & (ema20 < ema50) & (df["bar_body_atr"] < -0.25)

            sf_buy = tok_buy | ldn_buy | ny_buy
            sf_sell = tok_sell | ldn_sell | ny_sell

            # 平均回帰（高優位）を優先し、競合しないバーでセッション実需を採用
            buy_sig = mr_buy | (sf_buy & ~mr_sell)
            sell_sig = mr_sell | (sf_sell & ~mr_buy)
            primary_side = np.where(buy_sig, "BUY", np.where(sell_sig, "SELL", ""))
            setup_type_id = np.where(
                mr_buy | mr_sell, 0.0,
                np.where(ldn_buy | ldn_sell, 1.0,
                np.where(tok_buy | tok_sell, 2.0, np.where(ny_buy | ny_sell, 3.0, -1.0))),
            )

        else:
            bo_buy = (
                cfg.enable_breakout
                & (c > don_hi)
                & (ema20 > ema50)
                & (df["str_diff_24"] > 0.0)
                & (adx14 >= cfg.adx_min_breakout)
            )
            bo_sell = (
                cfg.enable_breakout
                & (c < don_lo)
                & (ema20 < ema50)
                & (df["str_diff_24"] < 0.0)
                & (adx14 >= cfg.adx_min_breakout)
            )
            pb_buy = (
                cfg.enable_pullback
                & (ema20 > ema50)
                & (df["str_diff_24"] > 0.0)
                & (df["z_sma20"] <= -cfg.pullback_z_thresh)
                & (df["rsi14"] <= cfg.pullback_rsi_low)
                & (c > o)
            )
            pb_sell = (
                cfg.enable_pullback
                & (ema20 < ema50)
                & (df["str_diff_24"] < 0.0)
                & (df["z_sma20"] >= cfg.pullback_z_thresh)
                & (df["rsi14"] >= cfg.pullback_rsi_high)
                & (c < o)
            )

            primary_side = np.where(
                bo_buy | pb_buy,
                "BUY",
                np.where(bo_sell | pb_sell, "SELL", ""),
            )
            setup_type_id = np.where(bo_buy | bo_sell, 1.0, np.where(pb_buy | pb_sell, 0.0, -1.0))

        side_sign = np.where(primary_side == "BUY", 1.0, np.where(primary_side == "SELL", -1.0, 0.0))

        df["primary_side"] = primary_side
        df["side_sign"] = side_sign
        df["setup_type_id"] = setup_type_id
        out[pair] = df
    return out


def build_triple_barrier_meta_dataset(
    all_causal_feats: dict[str, pd.DataFrame],
    is_start: pd.Timestamp,
    is_end: pd.Timestamp,
    cfg: HybridStrategyConfig,
    cost_model: CostModel,
) -> pd.DataFrame:
    """In-Sample 内のプライマリ候補に対し、実測コスト込みトリプルバリア（TP/SL/TIME）ラベルを生成する。

    未来リーク防止（Triple-Barrier Purge）:
    - まず各ペアを `published_at <= is_end` で切断する。
    - さらに各候補のバリア到達（決済）確定時刻 `exit_published_at <= is_end` の行のみを残す。
    """
    records: list[dict] = []

    for pair, f_all in all_causal_feats.items():
        sub = f_all[f_all["published_at"] <= is_end]
        if len(sub) < 5:
            continue

        pub_arr = pd.DatetimeIndex(sub["published_at"])
        o_arr = sub["open"].to_numpy(dtype=float)
        h_arr = sub["high"].to_numpy(dtype=float)
        l_arr = sub["low"].to_numpy(dtype=float)
        c_arr = sub["close"].to_numpy(dtype=float)
        atr_arr = sub["atr"].to_numpy(dtype=float)
        side_arr = sub["primary_side"].to_numpy()
        valid_feat_mask = ~sub[META_FEATURE_COLS].isna().any(axis=1).to_numpy()
        feat_vals = sub[META_FEATURE_COLS].to_numpy(dtype=float)

        eff_sp = cost_model.effective_spread_price(pair)
        eff_slip = cost_model.effective_slip_price(pair)
        half_sp = 0.5 * eff_sp
        n_rows = len(sub)

        for i in range(n_rows - 1):
            pub_i = pub_arr[i]
            if pub_i < is_start or pub_i > is_end:
                continue
            side = side_arr[i]
            if side not in ("BUY", "SELL") or not valid_feat_mask[i]:
                continue
            atr_v = atr_arr[i]
            if not np.isfinite(atr_v) or atr_v <= 0.0:
                continue
            if (eff_sp + 2.0 * eff_slip) / atr_v > cfg.max_spread_atr_ratio:
                continue

            entry_px, _ = cost_model.entry_price(pair, side, c_arr[i])
            if side == "BUY":
                sl_px = entry_px - cfg.sl_atr * atr_v
                tp_px = entry_px + cfg.tp_atr * atr_v
            else:
                sl_px = entry_px + cfg.sl_atr * atr_v
                tp_px = entry_px - cfg.tp_atr * atr_v

            exit_idx = -1
            meta_y = -1
            pnl_atr = 0.0
            max_j = min(i + cfg.max_hold_bars, n_rows - 1)

            for j in range(i + 1, max_j + 1):
                if side == "BUY":
                    sl_hit = (l_arr[j] - half_sp) <= sl_px
                    tp_hit = (h_arr[j] - half_sp) >= tp_px
                    if sl_hit:
                        exit_idx = j
                        meta_y = 0
                        pnl_atr = -cfg.sl_atr
                        break
                    if tp_hit:
                        exit_idx = j
                        meta_y = 1
                        pnl_atr = cfg.tp_atr
                        break
                else:
                    sl_hit = (h_arr[j] + half_sp) >= sl_px
                    tp_hit = (l_arr[j] + half_sp) <= tp_px
                    if sl_hit:
                        exit_idx = j
                        meta_y = 0
                        pnl_atr = -cfg.sl_atr
                        break
                    if tp_hit:
                        exit_idx = j
                        meta_y = 1
                        pnl_atr = cfg.tp_atr
                        break

                if j - i >= cfg.max_hold_bars:
                    exit_idx = j
                    exit_px = (c_arr[j] - half_sp - eff_slip) if side == "BUY" else (c_arr[j] + half_sp + eff_slip)
                    raw_diff = (exit_px - entry_px) if side == "BUY" else (entry_px - exit_px)
                    pnl_atr = raw_diff / atr_v
                    meta_y = 1 if raw_diff > 0.0 else 0
                    break

            # is_end までに決済が確定していない未完結トレードは Purge（除外）する
            if exit_idx < 0:
                continue
            exit_pub = pub_arr[exit_idx]
            if exit_pub > is_end:
                continue

            rec = {
                "pair": pair,
                "published_at": pub_i,
                "exit_published_at": exit_pub,
                "meta_y": int(meta_y),
                "pnl_atr": float(pnl_atr),
            }
            for col_idx, col_name in enumerate(META_FEATURE_COLS):
                rec[col_name] = float(feat_vals[i, col_idx])
            records.append(rec)

    if not records:
        return pd.DataFrame(columns=["pair", "published_at", "exit_published_at", "meta_y", "pnl_atr"] + META_FEATURE_COLS)

    out_df = pd.DataFrame(records).sort_values("published_at").reset_index(drop=True)
    # 未来リーク防止の二重アサーション
    assert (out_df["published_at"] <= is_end).all(), "IS メタ学習に is_end 超の特徴量が含まれています"
    assert (out_df["exit_published_at"] <= is_end).all(), "IS メタ学習に is_end 超のトリプルバリア決済が含まれています"
    return out_df


class MetaZScorePredictor:
    """トリプルバリア教師ラベルで勝率を予測し、IS 基準の Zスコア相対スコアを返すメタモデル。"""

    def __init__(self, cfg: HybridStrategyConfig):
        self.cfg = cfg
        self.booster = None
        self.mu_is: float = 0.5
        self.sigma_is: float = 0.05
        self.best_iteration: int = 0
        self.train_samples: int = 0

    def fit(self, meta_df: pd.DataFrame) -> None:
        self.train_samples = int(len(meta_df))
        if not self.cfg.use_meta_labeling or len(meta_df) < self.cfg.min_meta_samples:
            self.booster = None
            self.mu_is = 0.5
            self.sigma_is = 0.05
            self.best_iteration = 0
            return

        import lightgbm as lgb

        X = meta_df[META_FEATURE_COLS].to_numpy(dtype=np.float64)
        y = meta_df["meta_y"].to_numpy(dtype=np.int32)
        if np.unique(y).size < 2:
            self.booster = None
            self.mu_is = float(np.mean(y)) if len(y) else 0.5
            self.sigma_is = 0.05
            self.best_iteration = 0
            return

        split = max(int(len(meta_df) * 0.8), 40)
        if split >= len(meta_df) - 10 or np.unique(y[:split]).size < 2 or np.unique(y[split:]).size < 2:
            split = len(meta_df)

        params = {
            "objective": "binary",
            "metric": "binary_logloss",
            "learning_rate": 0.04,
            "num_leaves": 11,
            "max_depth": 4,
            "min_data_in_leaf": max(10, min(30, len(meta_df) // 15)),
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "feature_fraction": 0.8,
            "num_threads": 1,
            "deterministic": True,
            "seed": self.cfg.seed,
            "bagging_seed": self.cfg.seed + 1,
            "feature_fraction_seed": self.cfg.seed + 2,
            "verbosity": -1,
        }
        if split < len(meta_df):
            dtrain = lgb.Dataset(X[:split], label=y[:split], free_raw_data=False)
            dval = lgb.Dataset(X[split:], label=y[split:], reference=dtrain, free_raw_data=False)
            booster = lgb.train(
                params,
                dtrain,
                num_boost_round=self.cfg.n_estimators,
                valid_sets=[dval],
                callbacks=[lgb.early_stopping(15, verbose=False)],
            )
            # IS 検証セット上の予測分布で Zスコア基準（mu_is, sigma_is）を校正（過学習バイアス回避）
            cal_probs = np.asarray(booster.predict(X[split:]), dtype=float)
            self.best_iteration = int(booster.best_iteration or self.cfg.n_estimators)
        else:
            dtrain = lgb.Dataset(X, label=y, free_raw_data=False)
            booster = lgb.train(params, dtrain, num_boost_round=min(30, self.cfg.n_estimators))
            cal_probs = np.asarray(booster.predict(X), dtype=float)
            self.best_iteration = min(30, self.cfg.n_estimators)

        self.booster = booster
        self.mu_is = float(np.mean(cal_probs))
        std_val = float(np.std(cal_probs))
        self.sigma_is = std_val if std_val >= 1e-6 else 1e-6

    def predict_meta_and_z(self, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """各候補行に対して `(p_meta, z_score)` を返す。"""
        if rows.empty:
            return np.array([], dtype=float), np.array([], dtype=float)
        if self.booster is None:
            p = np.full(len(rows), 0.55, dtype=float)
            z = np.zeros(len(rows), dtype=float)
            return p, z
        X = rows[META_FEATURE_COLS].to_numpy(dtype=np.float64)
        p = np.asarray(self.booster.predict(X), dtype=float)
        z = (p - self.mu_is) / self.sigma_is
        return p, z


@dataclass
class HybridWFResult:
    """Phase 7 ハイブリッド・ウォークフォワード検証結果。"""

    config_name: str
    timeframe: str
    pairs: list[str]
    folds: list[WFFoldSummary]
    trades: list[TradeRecord]
    equity_curve: pd.DataFrame
    total_trades: int
    win_rate: float
    profit_factor: float
    total_pl_jpy: float
    max_drawdown_jpy: float
    max_drawdown_pct: float
    avg_weekly_trades: float
    zero_trade_folds: int
    buy_ratio_pct: float
    guard_blocks: int
    macro_blocks: int
    acceptance: AcceptanceJudgment
    execution_mode: str = EXECUTION_MODE_DEFAULT
    fold_excluded_pairs: dict[int, list[str]] = field(default_factory=dict)


class HybridWalkForwardBacktester:
    """Phase 7: 15ペア × ルール戦略 ＋ トリプルバリア・メタラベリング ＋ Zスコア選定 WF エンジン。"""

    def __init__(
        self,
        cfg: HybridStrategyConfig,
        cost_model: CostModel,
        tier1_config: Tier1Config | None = None,
        macro_store: MacroStore | None = None,
        macro_regime_filter: MacroRegimeFilter | None = None,
        criteria: AcceptanceCriteria | None = None,
        initial_balance: float = 17_000_000.0,
        units: int = 10_000,
        execution_mode: str = EXECUTION_MODE_DEFAULT,
    ):
        self.execution_mode = enforce_execution_mode(execution_mode)
        self.cfg = cfg
        self.cost_model = cost_model
        self.tier1_config = tier1_config or Tier1Config(
            pre_event_minutes=45,
            pre_event_policy="SMART_ESCAPE",
            surprise_action="SMART_ESCAPE",
            spread_shock_mult=3.0,
            range_atr_mult=3.2,
            breaker_cooldown_minutes=180,
            breaker_action="SMART_ESCAPE",
            breaker_direction_mode="ADVERSE_ONLY",
            max_daily_loss_jpy=18_000.0,
            max_daily_dd_pct=0.03,
            max_consecutive_losses=5,
            kill_switch_action="SMART_ESCAPE",
            smart_escape_atr_threshold=1.0,
            smart_escape_lock_atr=0.15,
            smart_escape_trail_atr=0.9,
        )
        self.macro_store = macro_store
        self.macro_regime_filter = macro_regime_filter
        self.criteria = criteria or AcceptanceCriteria()
        self.initial_balance = float(initial_balance)
        self.units = int(units)

    def _select_is_pairs(self, meta_df: pd.DataFrame, all_pairs: list[str]) -> tuple[set[str], list[str]]:
        """IS メタデータセット内のペア別期待損益（PF）から不調ペアを最大 K ペア除外する（OOS非参照）。"""
        if not self.cfg.use_is_pair_selector or meta_df.empty:
            return set(all_pairs), []
        bad_candidates: list[tuple[float, str]] = []
        for p in sorted(all_pairs):
            sub = meta_df[meta_df["pair"] == p]
            if len(sub) < self.cfg.is_min_trades:
                continue
            gp = float(sub.loc[sub["pnl_atr"] > 0, "pnl_atr"].sum())
            gl = float(-sub.loc[sub["pnl_atr"] < 0, "pnl_atr"].sum())
            pf = gp / gl if gl > 0 else (99.0 if gp > 0 else 0.0)
            if pf < self.cfg.is_min_pf:
                bad_candidates.append((pf, p))
        bad_candidates.sort(key=lambda x: x[0])
        max_drop = min(self.cfg.is_max_excluded, max(0, len(all_pairs) - self.cfg.is_min_active))
        excluded = [p for _, p in bad_candidates[:max_drop]]
        active = set(all_pairs) - set(excluded)
        return active, excluded

    def run(
        self,
        bars_by_pair: dict[str, pd.DataFrame],
        timeframe: str = "1h",
        train_days: int = 180,
        test_days: int = 30,
        step_days: int = 30,
        latency_bars: int = 0,
    ) -> HybridWFResult:
        enforce_execution_mode(self.execution_mode)
        clean_bars: dict[str, pd.DataFrame] = {}
        for p, df in bars_by_pair.items():
            if df is None or df.empty:
                continue
            clean_bars[p] = df if "published_at" in df.columns else attach_published_at(df, timeframe)

        pairs = sorted(clean_bars.keys())
        all_pub = pd.DatetimeIndex(
            sorted({ts for df in clean_bars.values() for ts in pd.DatetimeIndex(df["published_at"])})
        )
        folds = generate_walk_forward_folds(all_pub, is_days=train_days, oos_days=test_days, step_days=step_days)
        if not folds:
            raise ValueError("有効なウォークフォワード Fold を生成できませんでした。")

        # 純後方特徴量＋プライマリ候補を事前計算
        all_feats = build_hybrid_causal_features(clean_bars, self.cfg)

        balance = self.initial_balance
        equity_records: list[dict] = []
        all_trades: list[TradeRecord] = []
        fold_summaries: list[WFFoldSummary] = []
        fold_excluded: dict[int, list[str]] = {}
        next_pos_id = 1
        guard_blocks = 0
        macro_blocks = 0
        zero_trade_folds = 0
        bar_step_td = TIMEFRAME_DELTA[timeframe]

        for fold in folds:
            meta_df = build_triple_barrier_meta_dataset(
                all_feats,
                is_start=fold.is_start,
                is_end=fold.is_end,
                cfg=self.cfg,
                cost_model=self.cost_model,
            )
            active_pairs, excluded_list = self._select_is_pairs(meta_df, pairs)
            fold_excluded[fold.fold_id] = excluded_list

            predictor = MetaZScorePredictor(self.cfg)
            if self.cfg.use_meta_labeling:
                predictor.fit(meta_df)

            guard_ctrl = (
                RiskGuardController(
                    tier1=Tier1Guard(self.tier1_config),
                    tier2=Tier2LLMJudge(Tier2Config(provider="disabled")),
                    execution_mode=self.execution_mode,
                )
                if self.cfg.guard_enabled
                else None
            )

            # OOS バーのスナップショットをタイムライン構築
            oos_by_ts: dict[pd.Timestamp, list[dict]] = {}
            for p, f in all_feats.items():
                oos_f = f[(f["published_at"] > fold.is_end) & (f["published_at"] <= fold.oos_end)]
                if oos_f.empty:
                    continue
                valid_mask = ~oos_f[META_FEATURE_COLS].isna().any(axis=1)
                cand_mask = valid_mask & (oos_f["primary_side"].isin(["BUY", "SELL"]))
                p_meta_arr = np.full(len(oos_f), 0.55, dtype=float)
                z_arr = np.zeros(len(oos_f), dtype=float)
                if cand_mask.any() and self.cfg.use_meta_labeling:
                    pm, zs = predictor.predict_meta_and_z(oos_f.loc[cand_mask])
                    p_meta_arr[cand_mask.to_numpy()] = pm
                    z_arr[cand_mask.to_numpy()] = zs

                pubs = pd.DatetimeIndex(oos_f["published_at"])
                for idx_i in range(len(oos_f)):
                    row = oos_f.iloc[idx_i]
                    ts_pub = pubs[idx_i]
                    oos_by_ts.setdefault(ts_pub, []).append({
                        "pair": p,
                        "open": float(row["open"]),
                        "high": float(row["high"]),
                        "low": float(row["low"]),
                        "close": float(row["close"]),
                        "atr": 0.0 if pd.isna(row["atr"]) else float(row["atr"]),
                        "primary_side": str(row["primary_side"]),
                        "valid": bool(valid_mask.iloc[idx_i]),
                        "p_meta": float(p_meta_arr[idx_i]),
                        "z_score": float(z_arr[idx_i]),
                    })

            timeline = sorted(oos_by_ts.keys())
            open_pos: list[dict] = []
            pending_orders: list[tuple[int, str, str, float]] = []  # (exec_idx, pair, side, atr)
            fold_trades: list[TradeRecord] = []
            # Fold 開始時の円換算レートを is_end 以前の最新終値で因果初期化（OOS 先頭バーでのレート欠損防止）
            last_rates: dict[str, float] = {}
            for p_init, f_init in all_feats.items():
                past_init = f_init[f_init["published_at"] <= fold.is_end]
                if not past_init.empty:
                    last_rates[p_init] = float(past_init["close"].iloc[-1])
            current_day = ""
            day_start_equity = balance
            consecutive_losses = 0

            def _close_pos(pos: dict, exit_px: float, closed_at: pd.Timestamp, reason: str, rates: dict[str, float]) -> None:
                nonlocal balance, consecutive_losses
                pc = self.cost_model.get(pos["pair"])
                raw_diff = (exit_px - pos["entry_price"]) if pos["side"] == "BUY" else (pos["entry_price"] - exit_px)
                pips = raw_diff / pc.pip_size
                q_jpy = quote_to_jpy(pos["pair"][3:], rates)
                pl_jpy = raw_diff * self.units * q_jpy
                balance += pl_jpy
                consecutive_losses = (consecutive_losses + 1) if pl_jpy < 0 else 0
                tr = TradeRecord(
                    pos_id=pos["pos_id"],
                    fold_id=fold.fold_id,
                    pair=pos["pair"],
                    strategy=self.cfg.name,
                    side=pos["side"],
                    units=self.units,
                    opened_at=pos["opened_at"],
                    closed_at=closed_at,
                    entry_price=pos["entry_price"],
                    exit_price=exit_px,
                    reason=reason,
                    bars_held=pos["bars_held"],
                    pips=round(pips, 3),
                    pl_jpy=round(pl_jpy, 2),
                    spread_slip_cost_pips=round(pos["entry_cost_pips"], 3),
                    be_slip_pips=0.0,
                )
                fold_trades.append(tr)
                all_trades.append(tr)

            for t_idx, ts_pub in enumerate(timeline):
                snaps = oos_by_ts[ts_pub]
                snap_by_pair = {s["pair"]: s for s in snaps}
                for s in snaps:
                    last_rates[s["pair"]] = s["close"]

                # 1) 遅延エントリー消化（latency_bars > 0 用）
                if pending_orders:
                    still_pending = []
                    held_now = {p["pair"] for p in open_pos}
                    for exec_i, p_pair, p_side, p_atr in pending_orders:
                        if exec_i > t_idx:
                            still_pending.append((exec_i, p_pair, p_side, p_atr))
                            continue
                        if p_pair in held_now or len(open_pos) >= self.cfg.max_positions:
                            continue
                        sp_bar = snap_by_pair.get(p_pair)
                        if sp_bar is None:
                            continue
                        e_px, c_pips = self.cost_model.entry_price(p_pair, p_side, sp_bar["close"])
                        d = 1 if p_side == "BUY" else -1
                        open_pos.append({
                            "pos_id": next_pos_id,
                            "pair": p_pair,
                            "side": p_side,
                            "opened_at": ts_pub,
                            "entry_price": e_px,
                            "sl": e_px - d * self.cfg.sl_atr * p_atr,
                            "tp": e_px + d * self.cfg.tp_atr * p_atr,
                            "sl_state": "INITIAL",
                            "entry_cost_pips": c_pips,
                            "bars_held": 0,
                        })
                        next_pos_id += 1
                        held_now.add(p_pair)
                    pending_orders = still_pending

                # 2) 既存建玉の SL / TP / TIME 決済
                remaining: list[dict] = []
                for pos in open_pos:
                    sp_bar = snap_by_pair.get(pos["pair"])
                    if sp_bar is None:
                        remaining.append(pos)
                        continue
                    pos["bars_held"] += 1
                    half_sp = 0.5 * self.cost_model.effective_spread_price(pos["pair"])
                    slip = self.cost_model.effective_slip_price(pos["pair"])
                    closed = False
                    if pos["side"] == "BUY":
                        if (sp_bar["low"] - half_sp) <= pos["sl"]:
                            _close_pos(pos, pos["sl"] - slip, ts_pub, "SL", last_rates)
                            closed = True
                        elif (sp_bar["high"] - half_sp) >= pos["tp"]:
                            _close_pos(pos, pos["tp"], ts_pub, "TP", last_rates)
                            closed = True
                    else:
                        if (sp_bar["high"] + half_sp) >= pos["sl"]:
                            _close_pos(pos, pos["sl"] + slip, ts_pub, "SL", last_rates)
                            closed = True
                        elif (sp_bar["low"] + half_sp) <= pos["tp"]:
                            _close_pos(pos, pos["tp"], ts_pub, "TP", last_rates)
                            closed = True

                    if not closed and pos["bars_held"] >= self.cfg.max_hold_bars:
                        e_px = (sp_bar["close"] - half_sp - slip) if pos["side"] == "BUY" else (sp_bar["close"] + half_sp + slip)
                        _close_pos(pos, e_px, ts_pub, "TIME", last_rates)
                        closed = True

                    if not closed:
                        remaining.append(pos)
                open_pos = remaining

                # 3) 日次損益・RiskGuard（ADVERSE_ONLY + SMART_ESCAPE）判定
                unrealized = 0.0
                for pos in open_pos:
                    mid = last_rates.get(pos["pair"], pos["entry_price"])
                    diff = (mid - pos["entry_price"]) if pos["side"] == "BUY" else (pos["entry_price"] - mid)
                    unrealized += diff * self.units * quote_to_jpy(pos["pair"][3:], last_rates)
                equity = balance + unrealized
                day_str = ts_pub.strftime("%Y-%m-%d")
                if day_str != current_day:
                    current_day = day_str
                    day_start_equity = equity
                    consecutive_losses = 0
                daily_loss = max(0.0, day_start_equity - equity)
                daily_dd = daily_loss / max(day_start_equity, 1.0)

                decision: GuardDecision | None = None
                if guard_ctrl is not None:
                    anoms: list[MarketAnomalyInput] = []
                    range_shocked: dict[str, dict] = {}
                    for s in snaps:
                        if s["atr"] > 0:
                            rng = s["high"] - s["low"]
                            pc = self.cost_model.get(s["pair"])
                            anoms.append(
                                MarketAnomalyInput(
                                    pair=s["pair"],
                                    current_spread_pips=pc.spread_pips * self.cost_model.spread_multiplier,
                                    normal_spread_pips=pc.spread_pips,
                                    bar_range=rng,
                                    atr=s["atr"],
                                    bar_open=s["open"],
                                    bar_close=s["close"],
                                )
                            )
                            if (rng / s["atr"]) >= self.tier1_config.range_atr_mult:
                                range_shocked[s["pair"]] = s

                    decision = guard_ctrl.step(
                        now_utc=ts_pub.to_pydatetime(),
                        store=self.macro_store,
                        market_inputs=anoms,
                        daily_loss_jpy=daily_loss,
                        daily_dd_pct=daily_dd,
                        consecutive_losses=consecutive_losses,
                    )

                    if decision.action in ("SMART_ESCAPE", "ESCAPE_ALL", "TIGHTEN_SL"):
                        kept_pos: list[dict] = []
                        for pos in open_pos:
                            sp_bar = snap_by_pair.get(pos["pair"])
                            if sp_bar is None or sp_bar["atr"] <= 0:
                                kept_pos.append(pos)
                                continue
                            half_sp = 0.5 * self.cost_model.effective_spread_price(pos["pair"])
                            slip = self.cost_model.effective_slip_price(pos["pair"])
                            mark = (sp_bar["close"] - half_sp) if pos["side"] == "BUY" else (sp_bar["close"] + half_sp)

                            if decision.trigger_type == "adverse_circuit_breaker":
                                if pos["pair"] not in range_shocked:
                                    kept_pos.append(pos)
                                    continue
                                s_row = range_shocked[pos["pair"]]
                                adv = evaluate_adverse_cb_position(
                                    side=pos["side"],
                                    entry_price=pos["entry_price"],
                                    current_sl=pos["sl"],
                                    current_sl_state=pos["sl_state"],
                                    bar_open=s_row["open"],
                                    bar_close=s_row["close"],
                                    mark_price=mark,
                                    atr=s_row["atr"],
                                    profit_threshold_atr=self.tier1_config.smart_escape_atr_threshold,
                                    lock_offset_atr=self.tier1_config.smart_escape_lock_atr,
                                    tighten_trail_atr=self.tier1_config.smart_escape_trail_atr,
                                )
                                if adv.is_favorable_breakout:
                                    if adv.disposition == "FAVORABLE_LOCK":
                                        pos["sl"] = adv.new_sl
                                        pos["sl_state"] = adv.new_sl_state
                                    kept_pos.append(pos)
                                    continue
                                if adv.disposition == "ESCAPE_ALL":
                                    ex_px = (mark - slip) if pos["side"] == "BUY" else (mark + slip)
                                    _close_pos(pos, ex_px, ts_pub, "SMART_ESCAPE_ADVERSE", last_rates)
                                    continue
                                pos["sl"] = adv.new_sl
                                pos["sl_state"] = adv.new_sl_state
                                kept_pos.append(pos)
                                continue

                            if decision.action == "SMART_ESCAPE" and decision.affects_pair(pos["pair"]):
                                out_se = evaluate_smart_escape_position(
                                    side=pos["side"],
                                    entry_price=pos["entry_price"],
                                    current_sl=pos["sl"],
                                    current_sl_state=pos["sl_state"],
                                    mark_price=mark,
                                    atr=sp_bar["atr"],
                                    profit_threshold_atr=self.tier1_config.smart_escape_atr_threshold,
                                    lock_offset_atr=self.tier1_config.smart_escape_lock_atr,
                                    tighten_trail_atr=self.tier1_config.smart_escape_trail_atr,
                                )
                                if out_se.disposition == "ESCAPE_ALL":
                                    ex_px = (mark - slip) if pos["side"] == "BUY" else (mark + slip)
                                    _close_pos(pos, ex_px, ts_pub, f"SMART_ESCAPE_{decision.trigger_type.upper()}", last_rates)
                                    continue
                                pos["sl"] = out_se.new_sl
                                pos["sl_state"] = out_se.new_sl_state
                                kept_pos.append(pos)
                                continue
                            kept_pos.append(pos)
                        open_pos = kept_pos

                # 4) 新規エントリー判定（Zスコア上位から優先採用）
                held_pairs = {pos["pair"] for pos in open_pos}
                slots = self.cfg.max_positions - len(held_pairs)
                if slots > 0:
                    cands: list[tuple[float, dict]] = []
                    for s in snaps:
                        if s["pair"] not in active_pairs or s["pair"] in held_pairs:
                            continue
                        if not s["valid"] or s["primary_side"] not in ("BUY", "SELL") or s["atr"] <= 0:
                            continue
                        eff_sp = self.cost_model.effective_spread_price(s["pair"])
                        eff_slip = self.cost_model.effective_slip_price(s["pair"])
                        if (eff_sp + 2.0 * eff_slip) / s["atr"] > self.cfg.max_spread_atr_ratio:
                            continue
                        if self.cfg.use_meta_labeling and s["z_score"] < self.cfg.z_score_threshold:
                            continue
                        cands.append((s["z_score"], s))

                    # Zスコア降順（同値なら通貨ペア名順で決定論的）
                    cands.sort(key=lambda x: (-x[0], x[1]["pair"]))
                    for _, s in cands:
                        if slots <= 0:
                            break
                        pair = s["pair"]
                        side = s["primary_side"]
                        if guard_ctrl is not None and decision is not None:
                            if not guard_ctrl.can_open_position(ts_pub.to_pydatetime(), pair, side, decision):
                                guard_blocks += 1
                                continue
                        if self.cfg.use_macro_regime and self.macro_regime_filter is not None:
                            m_dec = self.macro_regime_filter.evaluate_entry(ts_pub.to_pydatetime(), pair, side)
                            if not m_dec.allowed:
                                macro_blocks += 1
                                continue
                        if latency_bars > 0:
                            pending_orders.append((t_idx + latency_bars, pair, side, s["atr"]))
                            held_pairs.add(pair)
                            slots -= 1
                        else:
                            e_px, c_pips = self.cost_model.entry_price(pair, side, s["close"])
                            d = 1 if side == "BUY" else -1
                            open_pos.append({
                                "pos_id": next_pos_id,
                                "pair": pair,
                                "side": side,
                                "opened_at": ts_pub,
                                "entry_price": e_px,
                                "sl": e_px - d * self.cfg.sl_atr * s["atr"],
                                "tp": e_px + d * self.cfg.tp_atr * s["atr"],
                                "sl_state": "INITIAL",
                                "entry_cost_pips": c_pips,
                                "bars_held": 0,
                            })
                            next_pos_id += 1
                            held_pairs.add(pair)
                            slots -= 1

                # エクイティ記録
                unrealized_after = 0.0
                for pos in open_pos:
                    mid = last_rates.get(pos["pair"], pos["entry_price"])
                    diff = (mid - pos["entry_price"]) if pos["side"] == "BUY" else (pos["entry_price"] - mid)
                    unrealized_after += diff * self.units * quote_to_jpy(pos["pair"][3:], last_rates)
                equity_records.append({
                    "ts": ts_pub,
                    "balance": balance,
                    "equity": balance + unrealized_after,
                    "open_positions": len(open_pos),
                })

            # Fold 終了時の残建玉クローズ
            if timeline and open_pos:
                end_ts = timeline[-1]
                for pos in open_pos:
                    mid = last_rates.get(pos["pair"], pos["entry_price"])
                    half_sp = 0.5 * self.cost_model.effective_spread_price(pos["pair"])
                    slip = self.cost_model.effective_slip_price(pos["pair"])
                    ex_px = (mid - half_sp - slip) if pos["side"] == "BUY" else (mid + half_sp + slip)
                    _close_pos(pos, ex_px, end_ts, "FOLD_END", last_rates)

            if len(fold_trades) == 0:
                zero_trade_folds += 1
            f_pl = [t.pl_jpy for t in fold_trades]
            f_wins = sum(1 for x in f_pl if x > 0)
            fold_summaries.append(
                WFFoldSummary(
                    fold_id=fold.fold_id,
                    is_start=fold.is_start.isoformat(),
                    is_end=fold.is_end.isoformat(),
                    oos_start=fold.oos_start.isoformat(),
                    oos_end=fold.oos_end.isoformat(),
                    is_train_samples=len(meta_df),
                    model_backend="lgbm_meta" if predictor.booster is not None else "rule",
                    oos_trades=len(fold_trades),
                    oos_win_rate=(f_wins / len(fold_trades)) if fold_trades else 0.0,
                    oos_pf=compute_profit_factor(f_pl),
                    oos_pl_jpy=round(sum(f_pl), 2),
                    oos_max_dd_pct=0.0,
                )
            )

        eq_df = pd.DataFrame(equity_records)
        if not eq_df.empty:
            eq_df = eq_df.set_index("ts")
            peak = eq_df["equity"].cummax()
            dd_jpy = peak - eq_df["equity"]
            max_dd_jpy = float(dd_jpy.max())
            max_dd_pct = float((dd_jpy / peak.replace(0.0, np.nan)).max() * 100.0)
            span_weeks = max((eq_df.index[-1] - eq_df.index[0]).total_seconds() / (7.0 * 86400.0), 1.0)
        else:
            max_dd_jpy = 0.0
            max_dd_pct = 0.0
            span_weeks = 1.0

        pls = [t.pl_jpy for t in all_trades]
        total_trades = len(all_trades)
        wins = sum(1 for x in pls if x > 0)
        win_rate = (wins / total_trades) if total_trades else 0.0
        pf = compute_profit_factor(pls)
        total_pl = float(sum(pls))
        buy_cnt = sum(1 for t in all_trades if t.side == "BUY")
        buy_ratio = (buy_cnt / total_trades * 100.0) if total_trades else 0.0

        acceptance = evaluate_acceptance(
            total_trades=total_trades,
            profit_factor=pf,
            max_drawdown_pct=max_dd_pct / 100.0,
            criteria=self.criteria,
        )

        return HybridWFResult(
            config_name=self.cfg.name,
            timeframe=timeframe,
            pairs=pairs,
            folds=fold_summaries,
            trades=all_trades,
            equity_curve=eq_df,
            total_trades=total_trades,
            win_rate=round(win_rate, 4),
            profit_factor=round(pf, 4),
            total_pl_jpy=round(total_pl, 2),
            max_drawdown_jpy=round(max_dd_jpy, 2),
            max_drawdown_pct=round(max_dd_pct, 3),
            avg_weekly_trades=round(total_trades / span_weeks, 2),
            zero_trade_folds=zero_trade_folds,
            buy_ratio_pct=round(buy_ratio, 1),
            guard_blocks=guard_blocks,
            macro_blocks=macro_blocks,
            acceptance=acceptance,
            execution_mode=self.execution_mode,
            fold_excluded_pairs=fold_excluded,
        )
