"""Tier 1: 決定論的・即時逃避エンジン（LLM待ちゼロ、最優先で発火）。

4つの防御ルールを同期・マイクロ秒単位で判定する:
1. Pre-Event 事前回避: 重要指標発表の X 分前に新規エントリー停止＋既存建玉処置（ESCAPE_ALL / REDUCE_HALF / TIGHTEN_SL）
2. Post-Event サプライズ検知: `|actual - forecast|` が閾値超のとき逆方向建玉を退避し Y 分間クールダウン
3. 市場異常サーキットブレーカー: スプレッド N 倍超、バー値幅 ATR×M 超、VIX 前日比 +15%超 または 絶対値閾値超で即時退避
4. 日次ドローダウン／連敗キルスイッチ: 日次損失上限または連続損失上限を超えたら当日稼働を完全停止
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from macro_feed.store import MacroEvent, MacroMarketPoint, MacroStore, to_utc_iso
from risk_guard.schemas import GuardDecision, evaluate_smart_escape_position, merge_decisions


@dataclass
class Tier1Config:
    """Tier 1 決定論的ガードの閾値・動作設定。"""

    # 1. Pre-Event 事前回避
    pre_event_minutes: int = 45
    pre_event_policy: str = "ESCAPE_ALL"  # "ESCAPE_ALL" | "SMART_ESCAPE" | "REDUCE_HALF" | "TIGHTEN_SL"

    # 2. Post-Event サプライズ数値検知
    post_event_lookback_minutes: int = 60
    surprise_sigma_threshold: float = 1.5
    default_rel_sigma: float = 0.10       # forecast の 10% を基準 1σ とみなす（下限 min_abs_sigma）
    min_abs_sigma: float = 0.05
    surprise_cooldown_minutes: int = 90
    surprise_action: str = "ESCAPE_ALL"   # "ESCAPE_ALL" | "SMART_ESCAPE" | "REDUCE_HALF" | "PAUSE_NEW"

    # 3. 市場異常サーキットブレーカー
    spread_shock_mult: float = 3.0        # 平常スプレッドの N 倍超
    range_atr_mult: float = 3.2           # 単一バー値幅が ATR の M 倍超
    vix_jump_pct_threshold: float = 15.0  # VIX 前日比 +15% 超
    vix_abs_threshold: float = 28.0       # VIX 絶対値 28 超
    breaker_cooldown_minutes: int = 120
    breaker_action: str = "ESCAPE_ALL"    # "ESCAPE_ALL" | "SMART_ESCAPE"
    breaker_direction_mode: str = "OMNIDIRECTIONAL"  # "OMNIDIRECTIONAL" | "ADVERSE_ONLY"

    # 4. 日次損失・連敗キルスイッチ
    max_daily_loss_jpy: float = 75_000.0
    max_daily_dd_pct: float = 0.03        # 日次 3.0% DD
    max_consecutive_losses: int = 5
    kill_switch_cooldown_minutes: int = 360
    kill_switch_action: str = "ESCAPE_ALL"  # "ESCAPE_ALL" | "SMART_ESCAPE"

    # 5. SMART_ESCAPE 閾値設定
    smart_escape_atr_threshold: float = 1.0
    smart_escape_lock_atr: float = 0.15
    smart_escape_trail_atr: float = 0.9


@dataclass
class MarketAnomalyInput:
    """現在サイクルの各ペア市場観測値（スプレッド倍率・バー値幅/ATR比・足方向）。"""

    pair: str
    current_spread_pips: float
    normal_spread_pips: float
    bar_range: float
    atr: float
    bar_open: float | None = None
    bar_close: float | None = None


@dataclass(frozen=True)
class AdverseCBPositionOutcome:
    """`ADVERSE_ONLY` サーキットブレーカー発火時の建玉別処置判定結果。

    - 順行ブレイク（LONG中の陽線 / SHORT中の陰線）:
      強制決済しない（`is_favorable_breakout=True`）。含み益 `>= +1.0 ATR` なら建値+0.15 ATR へロック
      (`FAVORABLE_LOCK`)、未満なら既存 SL を維持して初動を伸ばす (`FAVORABLE_HOLD`)。
    - 逆行ショック（LONG中の陰線 / SHORT中の陽線 / 十字急変）:
      `SMART_ESCAPE` を適用（`< +1.0 ATR` は即 `ESCAPE_ALL`、`>= +1.0 ATR` は `TIGHTEN_SL`）。
    """

    is_favorable_breakout: bool
    disposition: str      # "ESCAPE_ALL" | "TIGHTEN_SL" | "FAVORABLE_HOLD" | "FAVORABLE_LOCK"
    unrealized_atr: float
    new_sl: float
    new_sl_state: str


def evaluate_adverse_cb_position(
    side: str,
    entry_price: float,
    current_sl: float,
    current_sl_state: str,
    bar_open: float,
    bar_close: float,
    mark_price: float,
    atr: float,
    profit_threshold_atr: float = 1.0,
    lock_offset_atr: float = 0.15,
    tighten_trail_atr: float = 0.9,
) -> AdverseCBPositionOutcome:
    """ローソク足の方向 (`bar_close - bar_open`) と建玉方向を照合し、逆行ショックと順行ブレイクを分岐する。"""
    atr_safe = max(float(atr), 1e-9)
    side_u = side.upper()
    candle_delta = float(bar_close) - float(bar_open)
    is_favorable = (side_u == "BUY" and candle_delta > 0.0) or (side_u == "SELL" and candle_delta < 0.0)
    favorable_move = (mark_price - entry_price) if side_u == "BUY" else (entry_price - mark_price)
    unrealized_atr = favorable_move / atr_safe

    if is_favorable:
        if unrealized_atr >= profit_threshold_atr:
            if side_u == "BUY":
                lock_px = min(entry_price + lock_offset_atr * atr_safe, mark_price - 0.05 * atr_safe)
                new_sl = max(current_sl, entry_price, lock_px)
            else:
                lock_px = max(entry_price - lock_offset_atr * atr_safe, mark_price + 0.05 * atr_safe)
                new_sl = min(current_sl, entry_price, lock_px)
            new_state = "TRAIL" if current_sl_state == "INITIAL" else current_sl_state
            return AdverseCBPositionOutcome(
                is_favorable_breakout=True,
                disposition="FAVORABLE_LOCK",
                unrealized_atr=float(unrealized_atr),
                new_sl=float(new_sl),
                new_sl_state=new_state,
            )
        return AdverseCBPositionOutcome(
            is_favorable_breakout=True,
            disposition="FAVORABLE_HOLD",
            unrealized_atr=float(unrealized_atr),
            new_sl=float(current_sl),
            new_sl_state=current_sl_state,
        )

    # 逆行ショック（または同値十字急変）→ SMART_ESCAPE 適用
    smart = evaluate_smart_escape_position(
        side=side_u,
        entry_price=entry_price,
        current_sl=current_sl,
        current_sl_state=current_sl_state,
        mark_price=mark_price,
        atr=atr_safe,
        profit_threshold_atr=profit_threshold_atr,
        lock_offset_atr=lock_offset_atr,
        tighten_trail_atr=tighten_trail_atr,
    )
    return AdverseCBPositionOutcome(
        is_favorable_breakout=False,
        disposition=smart.disposition,
        unrealized_atr=smart.unrealized_atr,
        new_sl=smart.new_sl,
        new_sl_state=smart.new_sl_state,
    )


class Tier1Guard:
    """LLM を一切介さず決定論的に緊急退避を判定する Tier 1 エンジン。"""

    def __init__(self, config: Tier1Config | None = None):
        self.cfg = config or Tier1Config()
        self._processed_surprises: set[str] = set()
        self._killed_dates_utc: set[str] = set()

    def check_pre_event(
        self,
        now_utc: datetime,
        upcoming_events: list[MacroEvent],
    ) -> GuardDecision | None:
        """重要指標（High）の発表 X 分前に入っていたら新規停止＋設定ポリシーを返す（未発表イベントのみ対象）。"""
        now_iso = to_utc_iso(now_utc)
        high_evs = [
            e for e in upcoming_events
            if e.importance.lower() == "high" and e.actual is None and e.event_time > now_iso
        ]
        if not high_evs:
            return None

        policy = self.cfg.pre_event_policy.upper()
        if policy not in ("ESCAPE_ALL", "SMART_ESCAPE", "REDUCE_HALF", "TIGHTEN_SL", "PAUSE_NEW"):
            policy = "ESCAPE_ALL"

        currencies = sorted({e.currency.upper() for e in high_evs})
        titles = ", ".join(f"{e.currency}:{e.title}@{e.event_time[11:16]}" for e in high_evs[:3])
        risk_lv = "HIGH" if policy in ("ESCAPE_ALL", "SMART_ESCAPE", "REDUCE_HALF") else "MEDIUM"
        return GuardDecision(
            risk_level=risk_lv,
            action=policy,
            affected_currencies=currencies,
            directional_ban=[],
            cooldown_minutes=self.cfg.pre_event_minutes,
            reason=f"重要指標発表 {self.cfg.pre_event_minutes}分前退避 ({titles})",
            source="tier1",
            trigger_type="pre_event",
        )

    def check_post_event_surprise(
        self,
        now_utc: datetime,
        recent_events: list[MacroEvent],
    ) -> GuardDecision | None:
        """直近発表された指標の `actual` と `forecast` の乖離（サプライズ）を検知する。"""
        surprises: list[tuple[MacroEvent, float, float]] = []
        bans: list[str] = []
        currencies: set[str] = set()

        for ev in recent_events:
            if ev.importance.lower() != "high":
                continue
            if ev.actual is None or ev.forecast is None:
                continue
            if ev.event_id in self._processed_surprises:
                continue

            prev_diff = abs(ev.forecast - ev.previous) if ev.previous is not None else 0.0
            sigma = max(
                abs(ev.forecast) * self.cfg.default_rel_sigma,
                prev_diff if prev_diff > 0 else 0.0,
                self.cfg.min_abs_sigma,
            )
            diff = ev.actual - ev.forecast
            z_score = abs(diff) / sigma
            if z_score >= self.cfg.surprise_sigma_threshold:
                self._processed_surprises.add(ev.event_id)
                surprises.append((ev, diff, z_score))
                ccy = ev.currency.upper()
                currencies.add(ccy)
                # ポジティブサプライズなら当該通貨の売り（SHORT_<CCY>）を禁止、ネガティブなら買い（LONG_<CCY>）を禁止
                if diff > 0:
                    bans.append(f"SHORT_{ccy}")
                elif diff < 0:
                    bans.append(f"LONG_{ccy}")

        if not surprises:
            return None

        desc = ", ".join(
            f"{ev.currency} {ev.title} (actual={ev.actual}, forecast={ev.forecast}, {z:.1f}σ)"
            for ev, _, z in surprises[:2]
        )
        return GuardDecision(
            risk_level="CRITICAL",
            action=self.cfg.surprise_action,
            affected_currencies=sorted(currencies),
            directional_ban=sorted(set(bans)),
            cooldown_minutes=self.cfg.surprise_cooldown_minutes,
            reason=f"指標サプライズ検知: {desc}",
            source="tier1",
            trigger_type="post_surprise",
        )

    def check_circuit_breaker(
        self,
        market_inputs: list[MarketAnomalyInput],
        macro_snapshot: dict[str, MacroMarketPoint] | None = None,
    ) -> GuardDecision | None:
        """スプレッド異常拡大・短時間ATR急変・VIX急騰のサーキットブレーカー。

        - スプレッド異常拡大・VIX急騰は常に方向不問で発火。
        - 単一バー値幅 >= ATR×M のみ発火かつ `breaker_direction_mode == "ADVERSE_ONLY"` の場合は、
          逆行方向のみを退避・新規抑止する `adverse_circuit_breaker` を返す。
        """
        omni_reasons: list[str] = []
        omni_ccy: set[str] = set()
        range_reasons: list[str] = []
        range_ccy: set[str] = set()
        adverse_bans: list[str] = []

        for m in market_inputs:
            if m.normal_spread_pips > 0:
                sp_ratio = m.current_spread_pips / m.normal_spread_pips
                if sp_ratio >= self.cfg.spread_shock_mult:
                    omni_reasons.append(f"{m.pair} スプレッド急拡大 ({sp_ratio:.1f}倍)")
                    omni_ccy.update([m.pair[:3].upper(), m.pair[3:].upper()])
            if m.atr > 0:
                rng_ratio = m.bar_range / m.atr
                if rng_ratio >= self.cfg.range_atr_mult:
                    range_reasons.append(f"{m.pair} 急変バー検知 ({rng_ratio:.1f}x ATR)")
                    range_ccy.update([m.pair[:3].upper(), m.pair[3:].upper()])
                    if m.bar_open is not None and m.bar_close is not None:
                        delta = float(m.bar_close) - float(m.bar_open)
                        if delta < 0:
                            adverse_bans.append(f"LONG_{m.pair.upper()}")
                        elif delta > 0:
                            adverse_bans.append(f"SHORT_{m.pair.upper()}")
                        else:
                            adverse_bans.extend([f"LONG_{m.pair.upper()}", f"SHORT_{m.pair.upper()}"])

        if macro_snapshot and "^VIX" in macro_snapshot:
            vix = macro_snapshot["^VIX"]
            if vix.pct_change_1d >= self.cfg.vix_jump_pct_threshold or vix.close >= self.cfg.vix_abs_threshold:
                omni_reasons.append(f"VIX異常急騰 (VIX={vix.close:.2f}, 前日比={vix.pct_change_1d:+.1f}%)")
                omni_ccy.add("ALL")

        if not omni_reasons and not range_reasons:
            return None

        act = (
            self.cfg.breaker_action.upper()
            if self.cfg.breaker_action.upper() in ("ESCAPE_ALL", "SMART_ESCAPE")
            else "ESCAPE_ALL"
        )

        # スプレッド異常またはVIX急騰が含まれる場合、もしくは従来無方向モードの場合は方向不問で発火
        if omni_reasons or self.cfg.breaker_direction_mode.upper() != "ADVERSE_ONLY":
            all_reasons = omni_reasons + range_reasons
            all_ccy = omni_ccy | range_ccy
            ccy_list = ["ALL"] if "ALL" in all_ccy else sorted(all_ccy)
            return GuardDecision(
                risk_level="CRITICAL",
                action=act,
                affected_currencies=ccy_list,
                directional_ban=[],
                cooldown_minutes=self.cfg.breaker_cooldown_minutes,
                reason="市場異常サーキットブレーカー発火: " + " / ".join(all_reasons[:3]),
                source="tier1",
                trigger_type="circuit_breaker",
            )

        # ADVERSE_ONLY モード（単一バー値幅ショックのみ発火時）: 順行ブレイク玉は保持し、逆行ショックのみ退避＆逆張り新規禁止
        return GuardDecision(
            risk_level="HIGH",
            action="SMART_ESCAPE",
            affected_currencies=sorted(range_ccy),
            directional_ban=sorted(set(adverse_bans)),
            cooldown_minutes=self.cfg.breaker_cooldown_minutes,
            reason="方向考慮サーキットブレーカー発火(ADVERSE_ONLY): " + " / ".join(range_reasons[:3]),
            source="tier1",
            trigger_type="adverse_circuit_breaker",
        )

    def check_kill_switch(
        self,
        now_utc: datetime,
        daily_loss_jpy: float,
        daily_dd_pct: float,
        consecutive_losses: int,
    ) -> GuardDecision | None:
        """日次損失上限または連敗数上限に達した場合、当日稼働を完全停止する。"""
        day_key = now_utc.astimezone(timezone.utc).strftime("%Y-%m-%d")
        if day_key in self._killed_dates_utc:
            return GuardDecision(
                risk_level="CRITICAL",
                action="PAUSE_NEW",
                affected_currencies=["ALL"],
                cooldown_minutes=60,
                reason=f"当日キルスイッチ継続中 ({day_key})",
                source="tier1",
                trigger_type="kill_switch_active",
            )

        breaches: list[str] = []
        if daily_loss_jpy >= self.cfg.max_daily_loss_jpy:
            breaches.append(f"日次損失 {daily_loss_jpy:,.0f}円 >= 上限 {self.cfg.max_daily_loss_jpy:,.0f}円")
        if daily_dd_pct >= self.cfg.max_daily_dd_pct:
            breaches.append(f"日次DD {daily_dd_pct * 100:.2f}% >= 上限 {self.cfg.max_daily_dd_pct * 100:.2f}%")
        if consecutive_losses >= self.cfg.max_consecutive_losses:
            breaches.append(f"{consecutive_losses}連敗 >= 上限 {self.cfg.max_consecutive_losses}連敗")

        if not breaches:
            return None

        self._killed_dates_utc.add(day_key)
        ks_act = self.cfg.kill_switch_action.upper() if self.cfg.kill_switch_action.upper() in ("ESCAPE_ALL", "SMART_ESCAPE") else "ESCAPE_ALL"
        return GuardDecision(
            risk_level="CRITICAL",
            action=ks_act,
            affected_currencies=["ALL"],
            directional_ban=[],
            cooldown_minutes=self.cfg.kill_switch_cooldown_minutes,
            reason="キルスイッチ発火: " + " / ".join(breaches),
            source="tier1",
            trigger_type="kill_switch",
        )

    def evaluate_all(
        self,
        now_utc: datetime,
        store: MacroStore | None = None,
        market_inputs: list[MarketAnomalyInput] | None = None,
        daily_loss_jpy: float = 0.0,
        daily_dd_pct: float = 0.0,
        consecutive_losses: int = 0,
    ) -> list[GuardDecision]:
        """4種の Tier 1 防御ルールを個別評価し、発火した全ルールのリストを返す。"""
        now_dt = now_utc.astimezone(timezone.utc) if now_utc.tzinfo else now_utc.replace(tzinfo=timezone.utc)
        decisions: list[GuardDecision] = []

        ks = self.check_kill_switch(now_dt, daily_loss_jpy, daily_dd_pct, consecutive_losses)
        if ks:
            decisions.append(ks)

        macro_snap: dict[str, MacroMarketPoint] = {}
        if store is not None:
            upcoming = store.get_upcoming_events(
                now_utc=now_dt,
                within_minutes=self.cfg.pre_event_minutes,
                importance="High",
            )
            pre = self.check_pre_event(now_dt, upcoming)
            if pre:
                decisions.append(pre)

            lookback_start = to_utc_iso(now_dt - timedelta(minutes=self.cfg.post_event_lookback_minutes))
            recent = store.get_events_as_of(
                start_utc=lookback_start,
                end_utc=to_utc_iso(now_dt),
                as_of_utc=to_utc_iso(now_dt),
                importance="High",
            )
            post = self.check_post_event_surprise(now_dt, recent)
            if post:
                decisions.append(post)

            macro_snap = store.get_macro_snapshot(as_of_utc=to_utc_iso(now_dt))

        cb = self.check_circuit_breaker(market_inputs or [], macro_snap)
        if cb:
            decisions.append(cb)

        return decisions

    def evaluate(
        self,
        now_utc: datetime,
        store: MacroStore | None = None,
        market_inputs: list[MarketAnomalyInput] | None = None,
        daily_loss_jpy: float = 0.0,
        daily_dd_pct: float = 0.0,
        consecutive_losses: int = 0,
    ) -> GuardDecision:
        """4種の Tier 1 防御ルールを一括評価し、最優先アクションを返す。"""
        return merge_decisions(
            self.evaluate_all(
                now_utc=now_utc,
                store=store,
                market_inputs=market_inputs,
                daily_loss_jpy=daily_loss_jpy,
                daily_dd_pct=daily_dd_pct,
                consecutive_losses=consecutive_losses,
            )
        )
