"""Phase 4 結合・単体テスト: 実弾ロック・Tier 1 即時退避・Tier 2 LLM Fail-Closed・リプレイDD低減検証。"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from macro_feed.store import MacroEvent, MacroMarketPoint, MacroStore, NewsItem, to_utc_iso  # noqa: E402
from research.data_loader import MAJOR_PAIRS, synthetic_multiyear_bars  # noqa: E402
from risk_guard import (  # noqa: E402
    EXECUTION_MODE_DEFAULT,
    LiveExecutionLockedError,
    MarketAnomalyInput,
    RiskGuardController,
    Tier1Config,
    Tier1Guard,
    Tier2Config,
    Tier2LLMJudge,
    enforce_execution_mode,
)
from scripts.run_forward import run_replay_comparison  # noqa: E402


def test_execution_mode_defaults_to_forward_paper_and_locks_live(monkeypatch):
    """デフォルトが `FORWARD_PAPER` であり、`LIVE` 指定時は必ずロック例外が送出されることを検証する。"""
    monkeypatch.delenv("EXECUTION_MODE", raising=False)
    assert enforce_execution_mode() == "FORWARD_PAPER"
    assert EXECUTION_MODE_DEFAULT == "FORWARD_PAPER"

    with pytest.raises(LiveExecutionLockedError):
        enforce_execution_mode("LIVE")

    with pytest.raises(LiveExecutionLockedError):
        RiskGuardController(execution_mode="LIVE")


def test_tier1_pre_event_policies_and_post_event_surprise(tmp_path: Path):
    """Tier 1 の指標発表前退避（全決済/半減/SL引上げ切替）および発表後サプライズ検知を検証する。"""
    t_event = datetime(2026, 12, 11, 13, 30, tzinfo=timezone.utc)
    store = MacroStore(db_path=tmp_path / "macro.db")
    store.upsert_events([
        MacroEvent(
            event_id="ev_cpi",
            event_time=to_utc_iso(t_event),
            currency="USD",
            title="US CPI YoY",
            importance="High",
            forecast=2.5,
            previous=2.5,
            actual=3.4,
            published_at=to_utc_iso(t_event),
            source="test",
        )
    ])

    # 1) 発表 20 分前: 各ポリシー切替が機能し、まだ未発表のためサプライズは発火しない
    t_before = t_event - timedelta(minutes=20)
    for policy in ("ESCAPE_ALL", "REDUCE_HALF", "TIGHTEN_SL"):
        g = Tier1Guard(Tier1Config(pre_event_minutes=30, pre_event_policy=policy))
        dec = g.evaluate(now_utc=t_before, store=store)
        assert dec.action == policy
        assert dec.trigger_type == "pre_event"
        assert "USD" in dec.affected_currencies

    # 2) 発表直後: actual=3.4 vs forecast=2.5 の大幅上振れによりサプライズ退避＋SHORT_USD禁止が発火
    g_post = Tier1Guard(Tier1Config(surprise_sigma_threshold=1.5, surprise_cooldown_minutes=120))
    dec_post = g_post.evaluate(now_utc=t_event + timedelta(minutes=1), store=store)
    assert dec_post.risk_level == "CRITICAL"
    assert dec_post.action == "ESCAPE_ALL"
    assert dec_post.trigger_type == "post_surprise"
    assert "SHORT_USD" in dec_post.directional_ban
    assert dec_post.is_direction_banned("USDJPY", "SELL")
    assert dec_post.is_direction_banned("EURUSD", "BUY")


def test_tier1_circuit_breaker_and_daily_kill_switch(tmp_path: Path):
    """スプレッド拡大・ATR急変・VIX急騰のサーキットブレーカーと日次/連敗キルスイッチを検証する。"""
    now = datetime(2026, 12, 11, 15, 0, tzinfo=timezone.utc)
    g = Tier1Guard(Tier1Config(spread_shock_mult=3.0, range_atr_mult=3.0, vix_jump_pct_threshold=15.0))

    # スプレッド 4 倍で即発火
    d_sp = g.evaluate(
        now_utc=now,
        market_inputs=[MarketAnomalyInput("USDJPY", current_spread_pips=0.8, normal_spread_pips=0.2, bar_range=0.2, atr=0.3)],
    )
    assert d_sp.action == "ESCAPE_ALL"
    assert d_sp.trigger_type == "circuit_breaker"

    # VIX 前日比 +18% 急騰で即発火
    store = MacroStore(db_path=tmp_path / "vix.db")
    store.upsert_market_points([
        MacroMarketPoint(
            ts=to_utc_iso(now),
            symbol="^VIX",
            close=26.5,
            pct_change_1d=18.5,
            published_at=to_utc_iso(now),
            source="test",
        )
    ])
    d_vix = g.evaluate(now_utc=now, store=store)
    assert d_vix.action == "ESCAPE_ALL"
    assert "ALL" in d_vix.affected_currencies

    # 連敗キルスイッチ発火 → 同日2回目呼び出しでも PAUSE_NEW で新規停止が継続
    d_ks1 = g.evaluate(now_utc=now, consecutive_losses=5)
    assert d_ks1.action == "ESCAPE_ALL"
    assert d_ks1.trigger_type == "kill_switch"
    d_ks2 = g.evaluate(now_utc=now + timedelta(hours=1), consecutive_losses=0)
    assert d_ks2.action == "PAUSE_NEW"
    assert d_ks2.trigger_type == "kill_switch_active"


def test_tier2_llm_judge_structured_json_and_fail_closed():
    """Tier 2 LLM が正常JSON・タイムアウト・不正JSON・不正列挙値すべてで安全動作することを検証する。"""
    sample_news = NewsItem(
        news_id="n1",
        published_at="2026-12-11T10:00:00+00:00",
        source="boj",
        title="EMERGENCY: BOJ FX intervention in USDJPY",
        body="Sudden yen buying detected.",
        currencies="USD,JPY",
    )

    # 1) 正常 JSON 応答（コードフェンス付きでもパース成功）
    valid_caller = lambda n: (
        "```json\n"
        + json.dumps({
            "risk_level": "CRITICAL",
            "action": "ESCAPE_ALL",
            "affected_currencies": ["USD", "JPY"],
            "directional_ban": ["LONG_USDJPY"],
            "cooldown_minutes": 180,
            "reason": "BOJ intervention",
        })
        + "\n```"
    )
    j_ok = Tier2LLMJudge(Tier2Config(timeout_sec=2.0), custom_caller=valid_caller)
    d_ok = j_ok.judge_news(sample_news)
    assert d_ok.risk_level == "CRITICAL"
    assert d_ok.action == "ESCAPE_ALL"
    assert d_ok.source == "tier2_llm"
    assert d_ok.is_direction_banned("USDJPY", "BUY")

    # 2) タイムアウト超過 → 必ず Fail-Closed の PAUSE_NEW に倒れること
    def slow_caller(_n: NewsItem) -> str:
        time.sleep(0.35)
        return "{}"

    j_slow = Tier2LLMJudge(Tier2Config(timeout_sec=0.08, fail_closed_cooldown_minutes=45), custom_caller=slow_caller)
    d_timeout = j_slow.judge_news(sample_news)
    assert d_timeout.action == "PAUSE_NEW"
    assert d_timeout.source == "fallback"
    assert d_timeout.cooldown_minutes == 45

    # 3) JSON パース失敗 / スキーマ違反 → 必ず PAUSE_NEW に倒れること
    j_bad_json = Tier2LLMJudge(Tier2Config(timeout_sec=1.0), custom_caller=lambda _n: "broken {{{ json")
    d_bad1 = j_bad_json.judge_news(sample_news)
    assert d_bad1.action == "PAUSE_NEW"
    assert d_bad1.source == "fallback"

    j_bad_enum = Tier2LLMJudge(
        Tier2Config(timeout_sec=1.0),
        custom_caller=lambda _n: json.dumps({
            "risk_level": "CRITICAL",
            "action": "ALL_IN_LONG",
            "affected_currencies": ["USD"],
            "directional_ban": [],
            "cooldown_minutes": 10,
            "reason": "invalid enum",
        }),
    )
    d_bad2 = j_bad_enum.judge_news(sample_news)
    assert d_bad2.action == "PAUSE_NEW"
    assert d_bad2.source == "fallback"


def test_end_to_end_forward_replay_fires_escapes_and_improves_dd(tmp_path: Path):
    """`--mode replay` 結合テスト: 急変＋指標＋速報ニュースに対し Tier1/Tier2 が発火し最大DDを抑制する。"""
    bars = synthetic_multiyear_bars(pairs=MAJOR_PAIRS, timeframe="1h", n_bars=750, seed=77)
    off, on, rep_path = run_replay_comparison(
        bars,
        timeframe="1h",
        db_path=tmp_path / "macro_replay.db",
        execution_mode="FORWARD_PAPER",
        save_perturbed=False,
        report_path=tmp_path / "phase4_forward_replay_report.md",
    )

    assert on.execution_mode == "FORWARD_PAPER"
    assert on.escape_count >= 3
    # 事前回避・サプライズ/サーキットブレーカー・LLM読解が発火していること
    assert any(k in on.escape_by_trigger for k in ("pre_event", "circuit_breaker", "llm_news", "post_surprise"))
    # Guard ON によって最大ドローダウンが Guard OFF 以下に抑制されること
    assert on.max_drawdown_jpy <= off.max_drawdown_jpy
    assert rep_path.exists()
    md = rep_path.read_text(encoding="utf-8")
    assert "Guard OFF（通常）" in md
    assert "Guard ON（Tier 1 + Tier 2）" in md
