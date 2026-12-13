"""Phase 6: In-Sample（学習期間）完結型の動的通貨ペア選別器。

仕様:
- ウォークフォワードの各 Fold ごとに、`published_at <= fold.is_end`（In-Sample 期間内）のデータのみを用いて
  内部時系列クロスバリデーション（学習モデルの暗記バイアスを排除した IS 内模擬売買）を実行する。
- IS 内で `PF < 1.00` かつ `取引数 >= 15` の不振通貨ペアをワースト順（PF 昇順 → 損益昇順）に最大 2 ペアまで抽出し、
  当該 Fold の Out-of-Sample 取引対象から自動除外する。
- `fold.is_end` より未来（OOS 側）のデータは関数冒頭で物理的に切断し、一切参照しない。
"""
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ENGINE_SRC = ROOT / "engine" / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ENGINE_SRC) not in sys.path:
    sys.path.insert(0, str(ENGINE_SRC))

from config import quote_to_jpy  # noqa: E402
from research.backtester import (  # noqa: E402
    WF_FEATURE_COLS,
    CostModel,
    FoldPredictor,
    StrategySpec,
    TradeRecord,
    build_causal_features,
    compute_profit_factor,
)
from research.data_loader import ensure_utc, slice_as_of  # noqa: E402


@dataclass(frozen=True)
class ISPairSelectorConfig:
    """Fold 別 In-Sample 通貨ペア選別ルール設定（固定ルール・グリッドサーチ禁止）。"""

    min_is_pf: float = 1.00          # この PF 未満のペアを除外候補とする
    min_is_trades: int = 15          # 統計的ノイズ防止の最低 IS 取引数
    max_excluded_pairs: int = 2      # 1 Fold あたり除外する最大ワーストペア数
    min_active_pairs: int = 1        # 最低限残す稼働ペア数

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ISPairSelectionResult:
    """単一 Fold の IS 内通貨ペア評価・除外結果。"""

    fold_id: int
    is_start: str
    is_end: str
    active_pairs: list[str]
    excluded_pairs: list[str]
    pair_is_stats: dict[str, dict]


def select_pairs_from_is_trades(
    all_pairs: list[str],
    is_trades: list[TradeRecord],
    is_end: pd.Timestamp,
    fold_id: int = 1,
    is_start: pd.Timestamp | None = None,
    cfg: ISPairSelectorConfig = ISPairSelectorConfig(),
) -> ISPairSelectionResult:
    """IS 期間内で完結した約定リスト（`closed_at <= is_end` 必須）からワーストペアを特定して除外する。"""
    t_end = ensure_utc(is_end)
    for tr in is_trades:
        if ensure_utc(tr.opened_at) > t_end or ensure_utc(tr.closed_at) > t_end:
            raise AssertionError(f"OOS データ混入検知: trade closed_at={tr.closed_at} > is_end={t_end}")

    sorted_pairs = sorted(all_pairs)
    pair_stats: dict[str, dict] = {}
    failing_candidates: list[tuple[float, float, str]] = []

    for p in sorted_pairs:
        pt = [t for t in is_trades if t.pair == p]
        pls = [t.pl_jpy for t in pt]
        cnt = len(pt)
        pf = compute_profit_factor(pls)
        pl_sum = float(sum(pls))
        wr = (sum(1 for v in pls if v > 0) / cnt) if cnt > 0 else 0.0
        pair_stats[p] = {
            "trades": cnt,
            "pf": round(pf, 3),
            "pl_jpy": round(pl_sum, 1),
            "win_rate": round(wr, 4),
        }
        if cnt >= cfg.min_is_trades and pf < cfg.min_is_pf:
            failing_candidates.append((pf, pl_sum, p))

    # PF が最も低い順（同率なら純損益が低い順）に最大 max_excluded_pairs ペアまで除外
    failing_candidates.sort(key=lambda x: (x[0], x[1], x[2]))
    max_can_drop = max(0, min(cfg.max_excluded_pairs, len(sorted_pairs) - cfg.min_active_pairs))
    excluded = [p for _, _, p in failing_candidates[:max_can_drop]]
    active = [p for p in sorted_pairs if p not in set(excluded)]

    return ISPairSelectionResult(
        fold_id=fold_id,
        is_start=str(ensure_utc(is_start)) if is_start is not None else "",
        is_end=str(t_end),
        active_pairs=active,
        excluded_pairs=excluded,
        pair_is_stats=pair_stats,
    )


def _jpy_rate_simple(pair: str, mids: dict[str, float]) -> float:
    quote = pair[3:]
    rates = {"USDJPY": 150.0, "EURJPY": 162.0, "GBPJPY": 190.0, "AUDJPY": 98.0, "CADJPY": 108.0}
    rates.update(mids)
    return quote_to_jpy(quote, rates)


def select_active_pairs_for_fold(
    bars_or_feats_by_pair: dict[str, pd.DataFrame],
    is_start: pd.Timestamp,
    is_end: pd.Timestamp,
    spec: StrategySpec,
    cost_model: CostModel,
    sl_atr_eff: float | None = None,
    tp_atr_eff: float | None = None,
    disable_early_be: bool = True,
    fold_id: int = 1,
    cfg: ISPairSelectorConfig = ISPairSelectorConfig(),
    units: int = 10_000,
) -> ISPairSelectionResult:
    """`[is_start, is_end]` のデータのみを厳格切り出しし、IS 内の時系列分割検証で稼働ペアを選別する。"""
    t_start = ensure_utc(is_start)
    t_end = ensure_utc(is_end)

    # 1) OOS 側データを物理的に遮断 (`published_at <= is_end`)
    sliced_only_is = {p: slice_as_of(df, t_end) for p, df in bars_or_feats_by_pair.items() if df is not None and not df.empty}
    all_pairs = sorted(sliced_only_is.keys())
    if not all_pairs:
        return ISPairSelectionResult(fold_id, str(t_start), str(t_end), [], [], {})

    sample_df = next(iter(sliced_only_is.values()))
    if all(c in sample_df.columns for c in WF_FEATURE_COLS + ["atr"]):
        feats_is = {p: df.copy() for p, df in sliced_only_is.items()}
    else:
        feats_is = build_causal_features(sliced_only_is)

    for p, f in feats_is.items():
        assert (f["published_at"] <= t_end).all(), f"{p}: IS選別に is_end 超のデータが混入しています"
        feats_is[p] = f[f["published_at"] >= t_start].copy()

    pub_union = sorted({ts for f in feats_is.values() for ts in pd.DatetimeIndex(f["published_at"])})
    if len(pub_union) < 120:
        return select_pairs_from_is_trades(all_pairs, [], t_end, fold_id=fold_id, is_start=t_start, cfg=cfg)

    # 2) IS 内部を時系列 3 ブロック (40%→60%, 60%→80%, 80%→100%) でウォーク検証し、学習暗記バイアスを排除
    pub_idx = pd.DatetimeIndex(pub_union, tz="UTC")
    n_ts = len(pub_idx)
    sub_splits = [
        (pub_idx[int(n_ts * 0.40)], pub_idx[int(n_ts * 0.60)]),
        (pub_idx[int(n_ts * 0.60)], pub_idx[int(n_ts * 0.80)]),
        (pub_idx[int(n_ts * 0.80)], pub_idx[-1]),
    ]

    eff_sl = sl_atr_eff if sl_atr_eff is not None else spec.sl_atr
    eff_tp = tp_atr_eff if tp_atr_eff is not None else spec.tp_atr
    is_trades: list[TradeRecord] = []
    pos_seq = 1

    for sub_train_end, sub_val_end in sub_splits:
        # sub_train_end 以内で Horizon Purge 済みの学習データを構築
        train_frames: list[pd.DataFrame] = []
        for _, f in feats_is.items():
            sub_f = f[f["published_at"] <= sub_train_end].copy()
            if len(sub_f) <= spec.horizon:
                continue
            lc_arr = np.log(sub_f["close"].to_numpy(dtype=float))
            sub_f["fwd_ret"] = pd.Series(lc_arr, index=sub_f.index).shift(-spec.horizon) - lc_arr
            sub_f["target_published_at"] = sub_f["published_at"].shift(-spec.horizon)
            sub_f = sub_f[
                (sub_f["target_published_at"].notna()) & (sub_f["target_published_at"] <= sub_train_end)
            ].dropna(subset=WF_FEATURE_COLS + ["fwd_ret"])
            sub_f = sub_f[sub_f["fwd_ret"] != 0.0]
            if not sub_f.empty:
                train_frames.append(sub_f)

        if not train_frames:
            continue
        sub_train_df = pd.concat(train_frames).sort_values("published_at")
        sub_spec = StrategySpec(
            **{
                **asdict(spec),
                "min_train_samples": min(spec.min_train_samples, 100),
                "n_estimators": min(spec.n_estimators, 60),
            }
        )
        predictor = FoldPredictor(sub_spec)
        predictor.fit(sub_train_df)

        # ペアごとに独立して IS 内未学習区間のエントリー・決済を評価（他ペアとの枠競合を除き純粋なペア品質を測定）
        mids_latest: dict[str, float] = {}
        for p in all_pairs:
            f_val = feats_is[p][
                (feats_is[p]["published_at"] > sub_train_end) & (feats_is[p]["published_at"] <= sub_val_end)
            ]
            if f_val.empty:
                continue
            mids_latest[p] = float(f_val["close"].iloc[0])

        for p in all_pairs:
            f_val = feats_is[p][
                (feats_is[p]["published_at"] > sub_train_end) & (feats_is[p]["published_at"] <= sub_val_end)
            ].dropna(subset=WF_FEATURE_COLS + ["atr"])
            if f_val.empty:
                continue

            probs = predictor.predict_proba_up(f_val)
            pc = cost_model.get(p)
            half_sp = 0.5 * cost_model.effective_spread_price(p)
            base_slip = cost_model.effective_slip_price(p)

            opens = f_val["open"].to_numpy(dtype=float)
            highs = f_val["high"].to_numpy(dtype=float)
            lows = f_val["low"].to_numpy(dtype=float)
            closes = f_val["close"].to_numpy(dtype=float)
            atrs = f_val["atr"].to_numpy(dtype=float)
            pubs = f_val["published_at"].tolist()

            active_pos: dict | None = None
            for i_b in range(len(f_val)):
                now_ts = pubs[i_b]
                mids_latest[p] = float(closes[i_b])

                if active_pos is not None:
                    active_pos["bars_held"] += 1
                    o_m, h_m, l_m, c_m = opens[i_b], highs[i_b], lows[i_b], closes[i_b]
                    exit_px: float | None = None
                    reason: str | None = None
                    if active_pos["side"] == "BUY":
                        bid_o, bid_h, bid_l, bid_c = o_m - half_sp, h_m - half_sp, l_m - half_sp, c_m - half_sp
                        if bid_l <= active_pos["sl"]:
                            exit_px = min(active_pos["sl"], bid_o) - base_slip
                            reason = "SL"
                        elif bid_h >= active_pos["tp"]:
                            exit_px = max(active_pos["tp"], bid_o)
                            reason = "TP"
                        elif active_pos["bars_held"] >= spec.max_hold_bars:
                            exit_px = bid_c - base_slip
                            reason = "TIME"
                        elif not disable_early_be and active_pos["sl_state"] == "INITIAL" and (bid_h - active_pos["entry"]) >= active_pos["be_trig"]:
                            active_pos["sl"] = max(active_pos["sl"], active_pos["entry"])
                            active_pos["sl_state"] = "BE"
                    else:
                        ask_o, ask_h, ask_l, ask_c = o_m + half_sp, h_m + half_sp, l_m + half_sp, c_m + half_sp
                        if ask_h >= active_pos["sl"]:
                            exit_px = max(active_pos["sl"], ask_o) + base_slip
                            reason = "SL"
                        elif ask_l <= active_pos["tp"]:
                            exit_px = min(active_pos["tp"], ask_o)
                            reason = "TP"
                        elif active_pos["bars_held"] >= spec.max_hold_bars:
                            exit_px = ask_c + base_slip
                            reason = "TIME"
                        elif not disable_early_be and active_pos["sl_state"] == "INITIAL" and (active_pos["entry"] - ask_l) >= active_pos["be_trig"]:
                            active_pos["sl"] = min(active_pos["sl"], active_pos["entry"])
                            active_pos["sl_state"] = "BE"

                    if exit_px is not None and reason is not None:
                        diff = (exit_px - active_pos["entry"]) if active_pos["side"] == "BUY" else (active_pos["entry"] - exit_px)
                        pl = diff * units * _jpy_rate_simple(p, mids_latest)
                        is_trades.append(
                            TradeRecord(
                                pos_seq, fold_id, p, spec.name, active_pos["side"], units,
                                active_pos["opened_at"], now_ts, active_pos["entry"], exit_px,
                                reason, active_pos["bars_held"], diff / pc.pip_size, pl, 0.0, 0.0,
                            )
                        )
                        pos_seq += 1
                        active_pos = None

                if active_pos is None:
                    atr_v = float(atrs[i_b])
                    if atr_v <= 0:
                        continue
                    sp_atr = (2.0 * half_sp + 2.0 * base_slip) / atr_v
                    if sp_atr > spec.max_spread_atr_ratio:
                        continue
                    p_up = float(probs[i_b])
                    side = "BUY" if p_up >= 0.5 else "SELL"
                    win_prob = p_up if side == "BUY" else (1.0 - p_up)
                    if win_prob < spec.score_threshold:
                        continue
                    rr = spec.tp_atr / max(spec.sl_atr, 1e-9)
                    ev = win_prob * rr - (1.0 - win_prob) - sp_atr
                    if ev < spec.min_ev:
                        continue

                    entry_px, _ = cost_model.entry_price(p, side, float(closes[i_b]))
                    sl_px = (entry_px - eff_sl * atr_v) if side == "BUY" else (entry_px + eff_sl * atr_v)
                    tp_px = (entry_px + eff_tp * atr_v) if side == "BUY" else (entry_px - eff_tp * atr_v)
                    active_pos = {
                        "side": side,
                        "opened_at": now_ts,
                        "entry": entry_px,
                        "sl": sl_px,
                        "tp": tp_px,
                        "sl_state": "INITIAL",
                        "be_trig": spec.be_trigger_atr * atr_v,
                        "bars_held": 0,
                    }

            # サブ区間終端（<= sub_val_end <= t_end）で強制クローズし、未来価格参照を完全排除
            if active_pos is not None:
                end_ts = pubs[-1]
                c_end = float(closes[-1])
                exit_px = (c_end - half_sp - base_slip) if active_pos["side"] == "BUY" else (c_end + half_sp + base_slip)
                diff = (exit_px - active_pos["entry"]) if active_pos["side"] == "BUY" else (active_pos["entry"] - exit_px)
                pl = diff * units * _jpy_rate_simple(p, mids_latest)
                is_trades.append(
                    TradeRecord(
                        pos_seq, fold_id, p, spec.name, active_pos["side"], units,
                        active_pos["opened_at"], end_ts, active_pos["entry"], exit_px,
                        "IS_SUB_END", active_pos["bars_held"], diff / pc.pip_size, pl, 0.0, 0.0,
                    )
                )
                pos_seq += 1

    return select_pairs_from_is_trades(
        all_pairs=all_pairs,
        is_trades=is_trades,
        is_end=t_end,
        fold_id=fold_id,
        is_start=t_start,
        cfg=cfg,
    )
