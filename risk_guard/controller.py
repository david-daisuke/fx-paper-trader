"""Tier 1（決定論的即時退避）＋ Tier 2（LLM声明読解）統合コントローラ。

役割:
- Tier 1 と Tier 2 の判定を優先度順（`ESCAPE_ALL > REDUCE_HALF > TIGHTEN_SL > PAUSE_NEW > NORMAL`）で統合。
- 通貨別クールダウン期限および方向別エントリー禁止（`directional_ban`）期限を時系列管理。
- 発火した全逃避アクションを `EscapeLogEntry` として監査記録する。
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from macro_feed.store import MacroStore, to_utc_iso
from risk_guard.schemas import (
    EscapeLogEntry,
    GuardDecision,
    enforce_execution_mode,
    merge_decisions,
)
from risk_guard.tier1_guard import MarketAnomalyInput, Tier1Config, Tier1Guard
from risk_guard.tier2_llm_judge import Tier2Config, Tier2LLMJudge


class RiskGuardController:
    """バックテスト・イベントリプレイ・リアルタイムペーパートレード共通の 2層防御コントローラ。"""

    def __init__(
        self,
        tier1: Tier1Guard | None = None,
        tier2: Tier2LLMJudge | None = None,
        execution_mode: str | None = None,
        news_lookback_minutes: int = 90,
    ):
        self.execution_mode = enforce_execution_mode(execution_mode)
        self.tier1 = tier1 or Tier1Guard(Tier1Config())
        self.tier2 = tier2 or Tier2LLMJudge(Tier2Config.from_env())
        self.news_lookback_minutes = news_lookback_minutes

        self._seen_news_ids: set[str] = set()
        self._cooldown_until: dict[str, datetime] = {}
        self._directional_ban_until: dict[str, datetime] = {}
        self._last_step_triggers: list[GuardDecision] = []
        self.escape_logs: list[EscapeLogEntry] = []

    def _register_cooldowns_and_bans(self, now_dt: datetime, decision: GuardDecision) -> None:
        if decision.cooldown_minutes > 0:
            until = now_dt + timedelta(minutes=decision.cooldown_minutes)
            # ADVERSE_ONLY サーキットブレーカーは逆行方向の directional_ban のみを登録し、順行・他ペアは全面凍結しない
            if decision.trigger_type != "adverse_circuit_breaker":
                targets = decision.affected_currencies or ["ALL"]
                for ccy in targets:
                    prev = self._cooldown_until.get(ccy)
                    if prev is None or until > prev:
                        self._cooldown_until[ccy] = until

            for ban in decision.directional_ban:
                prev_b = self._directional_ban_until.get(ban.upper())
                if prev_b is None or until > prev_b:
                    self._directional_ban_until[ban.upper()] = until

    def _active_cooldown_decision(self, now_dt: datetime) -> GuardDecision | None:
        active_ccys = sorted(ccy for ccy, exp in self._cooldown_until.items() if exp > now_dt)
        active_bans = sorted(b for b, exp in self._directional_ban_until.items() if exp > now_dt)
        if not active_ccys and not active_bans:
            return None
        rem_min = 0
        if active_ccys:
            rem_min = max(int((self._cooldown_until[c] - now_dt).total_seconds() // 60) for c in active_ccys)
        return GuardDecision(
            risk_level="MEDIUM",
            action="PAUSE_NEW" if active_ccys else "NORMAL",
            affected_currencies=active_ccys,
            directional_ban=active_bans,
            cooldown_minutes=max(rem_min, 0),
            reason="クールダウン継続中",
            source="tier1",
            trigger_type="cooldown_active",
        )

    def can_open_position(self, now_utc: datetime, pair: str, side: str, decision: GuardDecision) -> bool:
        """新規ポジションエントリーが許可されるかを判定する。"""
        now_dt = now_utc.astimezone(timezone.utc) if now_utc.tzinfo else now_utc.replace(tzinfo=timezone.utc)
        if decision.is_direction_banned(pair, side):
            return False
        if (
            decision.action != "NORMAL"
            and decision.trigger_type != "adverse_circuit_breaker"
            and decision.affects_pair(pair)
        ):
            return False

        # 継続中のクールダウン・方向禁止チェック
        base, quote = pair[:3].upper(), pair[3:].upper()
        for ccy in ("ALL", base, quote):
            exp = self._cooldown_until.get(ccy)
            if exp and exp > now_dt:
                return False

        active_bans = [b for b, exp in self._directional_ban_until.items() if exp > now_dt]
        if active_bans:
            temp = GuardDecision(directional_ban=active_bans)
            if temp.is_direction_banned(pair, side):
                return False
        return True

    def step(
        self,
        now_utc: datetime,
        store: MacroStore | None = None,
        market_inputs: list[MarketAnomalyInput] | None = None,
        daily_loss_jpy: float = 0.0,
        daily_dd_pct: float = 0.0,
        consecutive_losses: int = 0,
    ) -> GuardDecision:
        """現在時刻 `now_utc` において Tier 1 → Tier 2 の順に評価し、最終防御アクションを返す。"""
        now_dt = now_utc.astimezone(timezone.utc) if now_utc.tzinfo else now_utc.replace(tzinfo=timezone.utc)
        candidates: list[GuardDecision] = []

        # 1. Tier 1（決定論的・即時発火・最優先）
        t1_list = self.tier1.evaluate_all(
            now_utc=now_dt,
            store=store,
            market_inputs=market_inputs,
            daily_loss_jpy=daily_loss_jpy,
            daily_dd_pct=daily_dd_pct,
            consecutive_losses=consecutive_losses,
        )
        for d_t1 in t1_list:
            if d_t1.action != "NORMAL" or d_t1.directional_ban:
                self._register_cooldowns_and_bans(now_dt, d_t1)
                candidates.append(d_t1)

        # 2. Tier 2（新着ニュース・中銀声明の LLM 構造化読解、`published_at <= now_dt` のみ参照）
        if store is not None:
            since_dt = now_dt - timedelta(minutes=self.news_lookback_minutes)
            recent_news = store.get_news_as_of(
                since_utc=to_utc_iso(since_dt),
                as_of_utc=to_utc_iso(now_dt),
            )
            for item in recent_news:
                if item.news_id in self._seen_news_ids:
                    continue
                self._seen_news_ids.add(item.news_id)
                d_t2 = self.tier2.judge_news(item)
                if d_t2.action != "NORMAL" or d_t2.directional_ban:
                    self._register_cooldowns_and_bans(now_dt, d_t2)
                    candidates.append(d_t2)

        # 3. 既存クールダウン状態の反映
        self._last_step_triggers = list(candidates)
        cd_dec = self._active_cooldown_decision(now_dt)
        if cd_dec is not None and not candidates:
            return cd_dec
        if cd_dec is not None:
            candidates.append(cd_dec)

        return merge_decisions(candidates)

    def record_escape(self, now_utc: datetime, decision: GuardDecision, affected_positions: int) -> None:
        """発火した防御アクションを監査ログ `escape_logs` に記録する（継続中状態は重複記録しない）。"""
        if decision.action == "NORMAL" and not decision.directional_ban:
            return
        if decision.trigger_type in ("cooldown_active", "kill_switch_active"):
            return
        raw_list = self._last_step_triggers if self._last_step_triggers else [decision]
        for sub in raw_list:
            if sub.trigger_type in ("cooldown_active", "kill_switch_active"):
                continue
            self.escape_logs.append(
                EscapeLogEntry(
                    timestamp_utc=to_utc_iso(now_utc),
                    source=sub.source,
                    trigger_type=sub.trigger_type,
                    risk_level=sub.risk_level,
                    action=sub.action,
                    affected_currencies=list(sub.affected_currencies),
                    directional_ban=list(sub.directional_ban),
                    cooldown_minutes=sub.cooldown_minutes,
                    affected_positions=affected_positions,
                    reason=sub.reason,
                )
            )
