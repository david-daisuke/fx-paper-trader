"""Risk Guard 共通データスキーマ・アクション優先度調停・実弾発注ロック（Fail-Safe）。"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

EXECUTION_MODE_DEFAULT = "FORWARD_PAPER"

VALID_RISK_LEVELS: tuple[str, ...] = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
VALID_ACTIONS: tuple[str, ...] = (
    "NORMAL",
    "PAUSE_NEW",
    "TIGHTEN_SL",
    "REDUCE_HALF",
    "SMART_ESCAPE",
    "ESCAPE_ALL",
)

RISK_SEVERITY: dict[str, int] = {
    "LOW": 0,
    "MEDIUM": 1,
    "HIGH": 2,
    "CRITICAL": 3,
}

ACTION_SEVERITY: dict[str, int] = {
    "NORMAL": 0,
    "PAUSE_NEW": 1,
    "TIGHTEN_SL": 2,
    "REDUCE_HALF": 3,
    "SMART_ESCAPE": 4,
    "ESCAPE_ALL": 5,
}

RiskLevel = str


class LiveExecutionLockedError(PermissionError):
    """実弾発注モード（LIVE）がロックされている状態で呼び出された場合の例外。"""


def enforce_execution_mode(mode: str | None = None) -> str:
    """実行モードを検証する。デフォルトは `FORWARD_PAPER` とし、`LIVE` は強制ロックする。"""
    resolved = (mode or os.environ.get("EXECUTION_MODE") or EXECUTION_MODE_DEFAULT).strip().upper()
    if resolved == "LIVE":
        raise LiveExecutionLockedError(
            "実弾発注モード (LIVE) は安全ロックされています。デフォルトの FORWARD_PAPER を使用してください。"
        )
    if resolved not in ("FORWARD_PAPER", "REPLAY_PAPER"):
        raise ValueError(f"未対応の EXECUTION_MODE です: {resolved}")
    return resolved


@dataclass(frozen=True)
class GuardDecision:
    """Tier 1 / Tier 2 / 統合コントローラ共通の構造化逃避判定結果。"""

    risk_level: str = "LOW"                       # LOW | MEDIUM | HIGH | CRITICAL
    action: str = "NORMAL"                        # NORMAL | PAUSE_NEW | TIGHTEN_SL | REDUCE_HALF | ESCAPE_ALL
    affected_currencies: list[str] = field(default_factory=list)
    directional_ban: list[str] = field(default_factory=list)  # 例: ["SHORT_USDJPY", "LONG_EURUSD"]
    cooldown_minutes: int = 0
    reason: str = "normal"
    source: str = "tier1"                         # tier1 | tier2_llm | fallback | merged
    trigger_type: str = "none"                    # pre_event | post_surprise | circuit_breaker | kill_switch | llm_news | llm_fallback

    def to_dict(self) -> dict:
        return asdict(self)

    def affects_pair(self, pair: str) -> bool:
        """当該判定の対象通貨（`affected_currencies`）に対象ペアが含まれるかを返す。"""
        if not self.affected_currencies or "ALL" in self.affected_currencies:
            return True
        base, quote = pair[:3].upper(), pair[3:].upper()
        return base in self.affected_currencies or quote in self.affected_currencies

    def is_direction_banned(self, pair: str, side: str) -> bool:
        """`side` ('BUY'|'SELL') と `pair` ('USDJPY') が `directional_ban` に該当するか判定する。"""
        if not self.directional_ban:
            return False
        dir_word = "LONG" if side.upper() == "BUY" else "SHORT"
        exact_token = f"{dir_word}_{pair.upper()}"
        base, quote = pair[:3].upper(), pair[3:].upper()
        # 通貨単位指定（例: SHORT_JPY → USDJPYのBUYも円売りなので該当、SHORT_USD → USDJPYのSELL）もサポート
        ccy_tokens = {
            f"{dir_word}_{base}",
            f"{'SHORT' if dir_word == 'LONG' else 'LONG'}_{quote}",
        }
        bans = {b.upper() for b in self.directional_ban}
        return exact_token in bans or bool(ccy_tokens & bans)


@dataclass
class EscapeLogEntry:
    """逃避発火イベントの監査ログレコード。"""

    timestamp_utc: str
    source: str
    trigger_type: str
    risk_level: str
    action: str
    affected_currencies: list[str]
    directional_ban: list[str]
    cooldown_minutes: int
    affected_positions: int
    reason: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class SmartEscapeOutcome:
    """`SMART_ESCAPE` 発火時の個別建玉に対する処置判定結果。

    - 含み益 < `+profit_threshold_atr` (デフォルト +1.0 ATR): `disposition="ESCAPE_ALL"`（即時全決済）
    - 含み益 >= `+profit_threshold_atr` (大きく伸びているトレンド玉): `disposition="TIGHTEN_SL"`（建値以上＋ATRトレーリング継続）
    """

    disposition: str      # "ESCAPE_ALL" | "TIGHTEN_SL"
    unrealized_atr: float
    new_sl: float
    new_sl_state: str


def evaluate_smart_escape_position(
    side: str,
    entry_price: float,
    current_sl: float,
    current_sl_state: str,
    mark_price: float,
    atr: float,
    profit_threshold_atr: float = 1.0,
    lock_offset_atr: float = 0.15,
    tighten_trail_atr: float = 0.9,
) -> SmartEscapeOutcome:
    """既存建玉の含み益（ATR倍率）に応じて「即時全決済」と「利益確保SL引き上げ継続」を分岐する。"""
    atr_safe = max(float(atr), 1e-9)
    side_u = side.upper()
    favorable_move = (mark_price - entry_price) if side_u == "BUY" else (entry_price - mark_price)
    unrealized_atr = favorable_move / atr_safe

    if unrealized_atr < profit_threshold_atr:
        return SmartEscapeOutcome(
            disposition="ESCAPE_ALL",
            unrealized_atr=float(unrealized_atr),
            new_sl=float(current_sl),
            new_sl_state=current_sl_state,
        )

    # +1.0 ATR 以上のトレンド建玉: 建値＋ロック幅以上かつ現在値からの ATR トレーリングへ SL を引き上げて保有継続
    if side_u == "BUY":
        min_locked_sl = entry_price + lock_offset_atr * atr_safe
        trail_sl = mark_price - tighten_trail_atr * atr_safe
        cand_sl = max(current_sl, entry_price, min_locked_sl, trail_sl)
        safe_cap = mark_price - 0.05 * atr_safe
        new_sl = min(cand_sl, safe_cap) if safe_cap > entry_price else max(current_sl, entry_price)
    else:
        min_locked_sl = entry_price - lock_offset_atr * atr_safe
        trail_sl = mark_price + tighten_trail_atr * atr_safe
        cand_sl = min(current_sl, entry_price, min_locked_sl, trail_sl)
        safe_cap = mark_price + 0.05 * atr_safe
        new_sl = max(cand_sl, safe_cap) if safe_cap < entry_price else min(current_sl, entry_price)

    return SmartEscapeOutcome(
        disposition="TIGHTEN_SL",
        unrealized_atr=float(unrealized_atr),
        new_sl=float(new_sl),
        new_sl_state="TRAIL",
    )


def merge_decisions(decisions: list[GuardDecision]) -> GuardDecision:
    """複数の判定結果から最も安全側（アクション優先度が最大）の統合判定を生成する。"""
    active = [d for d in decisions if d is not None and (d.action != "NORMAL" or d.directional_ban)]
    if not active:
        return GuardDecision()

    top = max(
        active,
        key=lambda d: (ACTION_SEVERITY.get(d.action, 0), RISK_SEVERITY.get(d.risk_level, 0), d.cooldown_minutes),
    )
    max_risk = max(active, key=lambda d: RISK_SEVERITY.get(d.risk_level, 0)).risk_level

    currencies: set[str] = set()
    for d in active:
        if not d.affected_currencies or "ALL" in d.affected_currencies:
            currencies.add("ALL")
        else:
            currencies.update(c.upper() for c in d.affected_currencies)
    merged_ccy = ["ALL"] if "ALL" in currencies else sorted(currencies)

    bans = sorted({b.upper() for d in active for b in d.directional_ban})
    max_cd = max(d.cooldown_minutes for d in active)
    reasons = " | ".join(dict.fromkeys(f"[{d.source}:{d.trigger_type}] {d.reason}" for d in active))
    sources = sorted({d.source for d in active})
    src_label = sources[0] if len(sources) == 1 else "merged"

    return GuardDecision(
        risk_level=max_risk,
        action=top.action,
        affected_currencies=merged_ccy,
        directional_ban=bans,
        cooldown_minutes=max_cd,
        reason=reasons,
        source=src_label,
        trigger_type=top.trigger_type,
    )
