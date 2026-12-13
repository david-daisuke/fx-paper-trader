"""Tier 2: LLM による中央銀行声明・速報ニュース即時読解エンジン（Fail-Closed 設計）。

仕様:
- ローカル Ollama（例: `qwen2.5:7b`）および外部 LLM API（OpenAI互換 / Gemini）を `.env` で切替可能。
- 固定 JSON スキーマのみを受け付け、厳格バリデーションを行う:
  `{"risk_level": "LOW|MEDIUM|HIGH|CRITICAL", "action": "NORMAL|PAUSE_NEW|REDUCE_HALF|ESCAPE_ALL",
    "affected_currencies": ["USD","JPY"], "directional_ban": ["SHORT_USDJPY"],
    "cooldown_minutes": 120, "reason": "..."}`
- タイムアウト（デフォルト10秒）・通信エラー・JSONパース失敗・スキーマ違反時は、
  必ず安全側 `action="PAUSE_NEW"`（Fail-Closed）へ倒し、ログと通知を送出する。
"""
from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Callable

import requests

from macro_feed.store import NewsItem
from risk_guard.schemas import GuardDecision, VALID_RISK_LEVELS

log = logging.getLogger(__name__)

TIER2_VALID_ACTIONS: tuple[str, ...] = (
    "NORMAL",
    "PAUSE_NEW",
    "REDUCE_HALF",
    "SMART_ESCAPE",
    "ESCAPE_ALL",
)

SYSTEM_PROMPT = (
    "You are an institutional FX risk-guard judge. Read the central bank statement or breaking macro headline "
    "and respond ONLY with a single JSON object matching this exact schema:\n"
    '{"risk_level": "LOW|MEDIUM|HIGH|CRITICAL", '
    '"action": "NORMAL|PAUSE_NEW|REDUCE_HALF|ESCAPE_ALL", '
    '"affected_currencies": ["USD","JPY"], '
    '"directional_ban": ["SHORT_USDJPY"], '
    '"cooldown_minutes": 120, '
    '"reason": "concise explanation"}\n'
    "Do not include markdown prose outside JSON."
)


@dataclass
class Tier2Config:
    """Tier 2 LLM 読解エンジンの設定（`.env` から自動読込可能）。"""

    provider: str = "mock"                # "mock" | "ollama" | "openai" | "gemini"
    timeout_sec: float = 10.0             # ハードタイムアウト秒数（超過時は PAUSE_NEW）
    fail_closed_cooldown_minutes: int = 30
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"
    openai_base_url: str = "https://api.openai.com/v1"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    webhook_url: str = ""                 # DISCORD_WEBHOOK_URL または SLACK_WEBHOOK_URL

    @classmethod
    def from_env(cls) -> "Tier2Config":
        """環境変数（`.env`）から Tier 2 LLM プロバイダ・タイムアウト・Webhook 設定を読み込む。"""
        return cls(
            provider=os.environ.get("LLM_PROVIDER", "mock").strip().lower(),
            timeout_sec=float(os.environ.get("LLM_TIMEOUT_SEC", "10.0")),
            fail_closed_cooldown_minutes=int(os.environ.get("LLM_FAIL_COOLDOWN_MIN", "30")),
            ollama_base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            ollama_model=os.environ.get("OLLAMA_MODEL", "qwen2.5:7b"),
            openai_base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            openai_api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
            openai_model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
            gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip(),
            gemini_model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
            webhook_url=(
                os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
                or os.environ.get("SLACK_WEBHOOK_URL", "").strip()
            ),
        )


def _extract_json_block(raw_text: str) -> dict:
    """LLM 応答から JSON オブジェクトを抽出・パースする（コードフェンス除去対応）。"""
    if not raw_text or not raw_text.strip():
        raise ValueError("Empty LLM response")
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    payload = json.loads(cleaned)
    if not isinstance(payload, dict):
        raise ValueError("LLM JSON root must be an object")
    return payload


def validate_tier2_payload(payload: dict) -> GuardDecision:
    """固定 JSON スキーマの必須キー・列挙値・型を厳格検証して `GuardDecision` に変換する。"""
    required = {"risk_level", "action", "affected_currencies", "directional_ban", "cooldown_minutes", "reason"}
    missing = required - set(payload.keys())
    if missing:
        raise ValueError(f"Missing required JSON keys: {sorted(missing)}")

    risk_level = str(payload["risk_level"]).strip().upper()
    action = str(payload["action"]).strip().upper()
    if risk_level not in VALID_RISK_LEVELS:
        raise ValueError(f"Invalid risk_level: {risk_level}")
    if action not in TIER2_VALID_ACTIONS:
        raise ValueError(f"Invalid action: {action}")

    ccys = payload["affected_currencies"]
    bans = payload["directional_ban"]
    if not isinstance(ccys, list) or not all(isinstance(c, str) for c in ccys):
        raise ValueError("affected_currencies must be list[str]")
    if not isinstance(bans, list) or not all(isinstance(b, str) for b in bans):
        raise ValueError("directional_ban must be list[str]")

    cooldown = int(payload["cooldown_minutes"])
    if cooldown < 0:
        raise ValueError("cooldown_minutes must be >= 0")

    reason = str(payload["reason"]).strip() or "llm_judgment"
    return GuardDecision(
        risk_level=risk_level,
        action=action,
        affected_currencies=[c.strip().upper() for c in ccys if c.strip()],
        directional_ban=[b.strip().upper() for b in bans if b.strip()],
        cooldown_minutes=cooldown,
        reason=reason,
        source="tier2_llm",
        trigger_type="llm_news",
    )


def _mock_llm_json(news: NewsItem) -> str:
    """オフライン検証・モックモード用の決定論的ニュース構造化判定。"""
    text = f"{news.title} {news.body}".upper()
    ccys = [c.strip().upper() for c in news.currencies.split(",") if c.strip()] or ["USD", "JPY"]

    if any(k in text for k in ("INTERVENTION", "EMERGENCY", "FLASH CRASH", "SURPRISE HIKE", "UNEXPECTED RATE")):
        bans: list[str] = []
        if "BOJ" in text or "YEN" in text or "JPY" in text:
            bans.append("LONG_USDJPY")
        if "FED" in text or "FOMC" in text:
            bans.append("SHORT_USDJPY")
        return json.dumps({
            "risk_level": "CRITICAL",
            "action": "ESCAPE_ALL",
            "affected_currencies": ccys,
            "directional_ban": bans,
            "cooldown_minutes": 180,
            "reason": f"緊急中銀・介入リスク検知: {news.title[:60]}",
        }, ensure_ascii=False)

    if any(k in text for k in ("HAWKISH", "INFLATION SURGE", "TARIFF SHOCK", "GEOPOLITICAL")):
        return json.dumps({
            "risk_level": "HIGH",
            "action": "REDUCE_HALF",
            "affected_currencies": ccys,
            "directional_ban": [],
            "cooldown_minutes": 90,
            "reason": f"タカ派・インフレ急変警戒: {news.title[:60]}",
        }, ensure_ascii=False)

    if any(k in text for k in ("STATEMENT", "PRESS CONFERENCE", "MINUTES")):
        return json.dumps({
            "risk_level": "MEDIUM",
            "action": "PAUSE_NEW",
            "affected_currencies": ccys,
            "directional_ban": [],
            "cooldown_minutes": 30,
            "reason": f"声明・会見発表直後の様子見: {news.title[:60]}",
        }, ensure_ascii=False)

    return json.dumps({
        "risk_level": "LOW",
        "action": "NORMAL",
        "affected_currencies": ccys,
        "directional_ban": [],
        "cooldown_minutes": 0,
        "reason": "平常ニュース",
    }, ensure_ascii=False)


class Tier2LLMJudge:
    """声明・速報ニュースを非同期/タイムアウト保護付きで読解し、失敗時は `PAUSE_NEW` に倒すエンジン。"""

    def __init__(
        self,
        config: Tier2Config | None = None,
        custom_caller: Callable[[NewsItem], str] | None = None,
    ):
        self.cfg = config or Tier2Config.from_env()
        self.custom_caller = custom_caller
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="tier2-llm")

    def _build_user_prompt(self, news: NewsItem) -> str:
        return (
            f"PublishedAt: {news.published_at}\n"
            f"Source: {news.source}\n"
            f"Currencies: {news.currencies}\n"
            f"Headline: {news.title}\n"
            f"Body: {news.body}\n"
        )

    def _call_provider(self, news: NewsItem) -> str:
        if self.custom_caller is not None:
            return self.custom_caller(news)

        provider = self.cfg.provider.lower()
        if provider == "mock":
            return _mock_llm_json(news)

        user_prompt = self._build_user_prompt(news)
        req_timeout = max(1.0, self.cfg.timeout_sec)

        if provider == "ollama":
            resp = requests.post(
                f"{self.cfg.ollama_base_url}/api/generate",
                json={
                    "model": self.cfg.ollama_model,
                    "system": SYSTEM_PROMPT,
                    "prompt": user_prompt,
                    "format": "json",
                    "stream": False,
                    "options": {"temperature": 0.0},
                },
                timeout=req_timeout,
            )
            resp.raise_for_status()
            return str(resp.json().get("response", ""))

        if provider == "openai":
            if not self.cfg.openai_api_key:
                raise RuntimeError("OPENAI_API_KEY is not set")
            resp = requests.post(
                f"{self.cfg.openai_base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.cfg.openai_api_key}"},
                json={
                    "model": self.cfg.openai_model,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                },
                timeout=req_timeout,
            )
            resp.raise_for_status()
            return str(resp.json()["choices"][0]["message"]["content"])

        if provider == "gemini":
            if not self.cfg.gemini_api_key:
                raise RuntimeError("GEMINI_API_KEY is not set")
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self.cfg.gemini_model}:generateContent?key={self.cfg.gemini_api_key}"
            )
            resp = requests.post(
                url,
                json={
                    "contents": [{"parts": [{"text": f"{SYSTEM_PROMPT}\n\n{user_prompt}"}]}],
                    "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
                },
                timeout=req_timeout,
            )
            resp.raise_for_status()
            return str(resp.json()["candidates"][0]["content"]["parts"][0]["text"])

        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")

    def _notify_fallback(self, news: NewsItem, err_msg: str) -> None:
        msg = f"[RiskGuard Tier2 Fail-Closed -> PAUSE_NEW] news='{news.title[:50]}' error={err_msg}"
        log.warning(msg)
        if self.cfg.webhook_url:
            try:
                requests.post(
                    self.cfg.webhook_url,
                    json={"content": msg, "text": msg},
                    timeout=3.0,
                )
            except Exception:  # noqa: BLE001
                pass

    def _fail_closed_decision(self, news: NewsItem, err_msg: str) -> GuardDecision:
        self._notify_fallback(news, err_msg)
        ccys = [c.strip().upper() for c in news.currencies.split(",") if c.strip()] or ["ALL"]
        return GuardDecision(
            risk_level="HIGH",
            action="PAUSE_NEW",
            affected_currencies=ccys,
            directional_ban=[],
            cooldown_minutes=self.cfg.fail_closed_cooldown_minutes,
            reason=f"LLM読解失敗のため安全側PAUSE_NEWへフォールバック ({err_msg})",
            source="fallback",
            trigger_type="llm_fallback",
        )

    def judge_news(self, news: NewsItem) -> GuardDecision:
        """単一ニュースをタイムアウト保護付きで評価し、異常時は必ず `PAUSE_NEW` を返す。"""
        fut = self._executor.submit(self._call_provider, news)
        try:
            raw_text = fut.result(timeout=self.cfg.timeout_sec)
            payload = _extract_json_block(raw_text)
            return validate_tier2_payload(payload)
        except concurrent.futures.TimeoutError:
            fut.cancel()
            return self._fail_closed_decision(news, f"timeout>{self.cfg.timeout_sec}s")
        except Exception as exc:  # noqa: BLE001
            return self._fail_closed_decision(news, f"{type(exc).__name__}: {exc}")

    def submit_async(self, news: NewsItem) -> concurrent.futures.Future[GuardDecision]:
        """メインループをブロックせずに非同期で `judge_news` を実行する Future を返す。"""
        return self._executor.submit(self.judge_news, news)
