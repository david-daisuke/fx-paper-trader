"""性格の異なる2つの売買戦略（SCALP / SWING）のエントリー判定と建玉管理（建値移動・トレーリング・時間切れ決済）を行うモジュール。

2つの戦略の違い:
1. **SCALP（短期・ブレイクイーブン型）**
   - 予測確率が 55% 以上（または 45% 以下）でエントリー。
   - 小さめの利幅（1.5 ATR）を狙い、含み益が 0.7 ATR に乗ったら素早く損切りラインを「約定価格（建値）」へ引き上げて負けをなくす。
   - 2時間（5分足24本）経っても決着しなければ時間切れで成行決済する。
2. **SWING（中期・ワイドS/L＆トレーリング型）**
   - 予測確率がより高い 60% 以上（または 40% 以下）で、かつ4時間の通貨強弱の向きも一致しているときだけ厳選エントリー。
   - 広めの損切り幅（4 ATR）でノイズに耐えながら大きな利幅（6 ATR）を狙う。
   - 含み益が 3 ATR に達したら建値へ移動し、さらに伸びたら「過去最良価格 − 3 ATR」の位置へ損切りラインを切り上げて利益を追従確保する。
   - 最大5日間まで保有する。
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from broker_sim import DIR, Bar, Broker
from config import STRATEGIES, Settings, quote_to_jpy
from database import from_iso, to_iso

log = logging.getLogger(__name__)


class StrategyEngine:
    """SCALP と SWING の両戦略について、保有中ポジションの出口管理と新規エントリー発注を担当するクラス。"""

    def __init__(self, broker: Broker, settings: Settings):
        self.b = broker
        self.s = settings

    # ------------------------------------------------------------ 戦略別パラメータ取得
    def params(self, strategy: str) -> dict:
        """戦略名（'SCALP' または 'SWING'）に応じた利確・損切り・建値移動・最大保有時間・閾値の辞書を返す。"""
        s = self.s
        if strategy == "SCALP":
            spr_ratio = s.scalp_max_spread_atr_ratio if s.scalp_max_spread_atr_ratio > 0 else s.max_spread_atr_ratio
            return dict(tp=s.scalp_tp_atr, sl=s.scalp_sl_atr, be=s.scalp_be_trigger_atr, trail=None,
                        max_hold=timedelta(minutes=5 * s.scalp_max_hold_bars), thr=s.score_threshold,
                        min_ev=s.scalp_min_ev, max_spr_ratio=spr_ratio)
        # SWING の確率閾値は SCALP より 0.05（5%ポイント）厳しくして精度重視にする
        spr_ratio = s.swing_max_spread_atr_ratio if s.swing_max_spread_atr_ratio > 0 else s.max_spread_atr_ratio
        return dict(tp=s.swing_tp_atr, sl=s.swing_sl_atr, be=s.swing_be_trigger_atr, trail=s.swing_trail_atr,
                    max_hold=timedelta(days=s.swing_max_hold_days), thr=s.score_threshold + 0.05,
                    min_ev=s.swing_min_ev, max_spr_ratio=spr_ratio)

    # ------------------------------------------------------------ 保有ポジションのSL引き上げ・決済管理
    def update_stops(self, pos: dict, bar: Bar) -> dict:
        """1本のバーが終わった時点で最良到達価格を更新し、建値移動やトレーリングストップを計算する。

        ポイント:
        - 更新された新しい SL は「次のバー」から有効になります（同じバーの中で都合よく後からSLを動かしたことにしないため）。
        - SL は常に「トレーダーにとって有利な方向（買いなら上、売りなら下）」へしか動かさず、絶対に元の広い方へは戻しません。
        """
        p = self.params(pos["strategy"])
        d = DIR[pos["side"]]  # 買いなら +1、売りなら -1
        half = self.s.pairs[pos["pair"]].spread / 2
        A = pos["atr_at_entry"]

        # 決済側価格（買いポジションならBid高値、売りポジションならAsk安値）でのこのバーの最良値
        fav = (bar.high - half) if d == 1 else (bar.low + half)
        best = pos["best_price"] if pos["best_price"] is not None else pos["entry_price"]
        best = max(best, fav) if d == 1 else min(best, fav)
        changes = {"best_price": best}

        sl, be_moved = pos["sl"], int(pos["be_moved"])
        # エントリー約定価格から最大でどれだけ含み益方向に伸びたか
        profit = (best - pos["entry_price"]) * d

        # ステップ1: 建値移動（ブレイクイーブン）。p["be"] > 0 かつ含み益がトリガー幅を超えたら SL を約定価格へ移す
        if p["be"] and p["be"] > 0 and be_moved == 0 and profit >= p["be"] * A:
            be_sl = pos["entry_price"]
            if (be_sl - sl) * d > 0:
                sl, be_moved = be_sl, 1

        # ステップ2: トレーリングストップ（SWINGのみ）。最良価格から `trail × ATR` 戻した位置へ SL を追従させる
        if be_moved >= 1 and p["trail"] and p["trail"] > 0:
            cand = best - d * p["trail"] * A
            # 現在の SL より有利で、かつエントリー価格よりも利益側にある場合のみ更新する
            if (cand - sl) * d > 0 and (cand - pos["entry_price"]) * d > 0:
                sl, be_moved = cand, 2

        if sl != pos["sl"]:
            changes.update(sl=sl, be_moved=be_moved)
            log.info("SL移動 #%d %s %s → %.5f (%s)", pos["id"], pos["strategy"], pos["pair"], sl,
                     "建値" if be_moved == 1 else "トレール")
        return changes

    def manage_positions(self, bars: dict[str, pd.DataFrame], rates: dict[str, float]) -> list[int]:
        """保有中の全ポジションについて、前回チェック以降の新しい5分足を1本ずつ順番に判定する。

        1本ごとの判定順序:
        1. その5分足の中で SL または TP に到達したか？（到達していれば決済して終了）
        2. 保有時間が上限（SCALP=2時間、SWING=5日）に達したか？（達していれば `TIME` で成行決済して終了）
        3. どちらもなければ、最良価格・建値移動・トレーリングSLを更新し、`last_bar_ts`（判定済み時刻）を進める。
        """
        closed = []
        for pos in self.b.open_positions():
            df = bars.get(pos["pair"])
            if df is None or df.empty:
                continue
            # 再起動しても同じバーを二度判定しないよう、記録済みの last_bar_ts より新しい足だけを取り出す
            last = pd.Timestamp(from_iso(pos["last_bar_ts"]))
            new = df[df.index > last]
            p = self.params(pos["strategy"])
            entry_t = from_iso(pos["entry_time"])
            for ts, r in new.iterrows():
                bar = Bar(ts.to_pydatetime(), r.open, r.high, r.low, r.close)
                hit = self.b.check_exit(pos, bar)
                if hit:
                    self.b.close_position(pos["id"], hit[0], bar.ts, hit[1], rates)
                    closed.append(pos["id"])
                    break
                # ローソク足の終値確定時刻（1時間足なら +60分、5分足なら +5分）で最大保有時間をチェック
                bar_delta = timedelta(hours=1) if self.s.yf_interval == "1h" else timedelta(minutes=5)
                bar_close_t = bar.ts + bar_delta
                if bar_close_t - entry_t >= p["max_hold"]:
                    self.b.close_market(pos["id"], bar.close, bar_close_t, "TIME", rates)
                    closed.append(pos["id"])
                    break
                changes = self.update_stops(pos, bar)
                changes["last_bar_ts"] = to_iso(bar.ts)
                pos.update(changes)
                self.b.update_position(pos["id"], **changes)
        return closed

    # ------------------------------------------------------------ 新規エントリー判定・発注
    def decide_side(self, strategy: str, row) -> str | None:
        """1銘柄のスコア行 `row` から、買い('BUY')・売り('SELL')・見送り(None)を決定する。"""
        thr = self.params(strategy)["thr"]
        p = float(row["prob_up"])
        side = "BUY" if p >= thr else "SELL" if p <= 1 - thr else None
        # SWING は中期戦略のため、4時間（48本）の通貨強弱トレンド方向と一致していない場合は見送る
        if side and strategy == "SWING":
            if np.sign(row["str_diff_48"]) != DIR[side]:
                return None
        return side

    def generate_entries(self, scored: pd.DataFrame, rates: dict[str, float], now: datetime,
                         market_open: bool = True) -> list[int]:
        """期待値（|EV|）が高い順に通貨ペアを走査し、条件を満たす銘柄へ新規エントリー注文を出す。

        安全フィルタ:
        - 市場クローズ中（週末・データ遅延時）は新規注文を一切出さない
        - 同じ戦略で同じ通貨ペアは同時に1つまでしか持たない（重複エントリー防止）
        - 各戦略の最大同時保有数（デフォルト5件）に達したら打ち切る
        - スプレッドが現在の ATR の 30% を超える（値動きが小さすぎてコスト負けする）ときは見送る
        """
        if not market_open or scored.empty:
            return []
        opened = []
        # 買い・売り問わず期待値の絶対値（|expected_value|）が大きいチャンス順に並べる
        ranked = scored.assign(_abs_ev=scored["expected_value"].abs()).sort_values("_abs_ev", ascending=False)
        active_strategies = [
            st for st in STRATEGIES
            if (st == "SCALP" and self.s.enable_scalp) or (st == "SWING" and self.s.enable_swing)
        ]
        for strategy in active_strategies:
            p = self.params(strategy)
            held = {x["pair"] for x in self.b.open_positions(strategy=strategy)}
            for _, row in ranked.iterrows():
                if len(held) >= self.s.max_positions_per_strategy:
                    break
                pair = row["pair"]
                if pair in held or pair not in rates:
                    continue
                A = float(row["atr"])
                if not np.isfinite(A) or A <= 0:
                    continue
                # スプレッド過大フィルタ（戦略別の上限比率を使用）
                if self.s.pairs[pair].spread > p["max_spr_ratio"] * A:
                    continue
                # 期待値（|EV|）の下限フィルタ
                if abs(float(row["expected_value"])) < p["min_ev"]:
                    continue
                side = self.decide_side(strategy, row)
                if side is None:
                    continue
                # 1トレードあたりの想定SL損失上限（max_loss_per_trade_jpy）に応じた数量の自動調整
                units = self.s.units
                if self.s.max_loss_per_trade_jpy > 0:
                    loss_per_unit = p["sl"] * A * quote_to_jpy(self.s.pairs[pair].quote, rates)
                    if loss_per_unit > 0:
                        max_units = int(self.s.max_loss_per_trade_jpy // loss_per_unit)
                        # 1,000通貨単位に切り下げて上限内に収める（1,000通貨未満なら見送り）
                        units = min(units, (max_units // 1000) * 1000)
                        if units < 1000:
                            log.info("SL損失上限超過で見送り %s %s (1万通貨想定損失 %.0f円)",
                                     strategy, pair, loss_per_unit * self.s.units)
                            continue
                d = DIR[side]
                mid = rates[pair]
                entry = self.b.exec_price(pair, side, mid, opening=True)
                # 約定価格を基準に、ATR倍率で初期の損切り(SL)と利確(TP)価格を決める
                sl, tp = entry - d * p["sl"] * A, entry + d * p["tp"] * A
                bar_ts = row.name.to_pydatetime() if isinstance(row.name, pd.Timestamp) else now
                pid = self.b.open_position(pair, strategy, side, mid, A, sl, tp, now, rates,
                                           score=float(row["expected_value"]), units=units, bar_ts=bar_ts)
                if pid:
                    opened.append(pid)
                    held.add(pair)
        return opened
