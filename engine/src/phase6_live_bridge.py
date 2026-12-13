"""Phase 6 合格モデル `P6_D_is_pair_filter` のライブペーパートレード接続ブリッジ。

特徴:
- `configs/phase6_candidate.yaml` を読み込み、必ず `EXECUTION_MODE="FORWARD_PAPER"`（`LIVE` ロック維持）で稼働する。
- SCALP を無効化し、1時間足確定バー（`published_at <= now_utc`）のみで以下を実行する:
  1. `LGBM_SWING_1H`（Horizon Purge 付き学習、確率閾値 0.57、最小EV 0.18、SL 2.5 ATR / TP 3.5 ATR / 早期BE無効 / 最大36時間）
  2. 方向考慮サーキットブレーカー `ADVERSE_ONLY` ＋ `SMART_ESCAPE`（順行ブレイクは HOLD 継続、逆行ショックのみ退避）＋ Tier 2 LLM Fail-Closed
  3. 因果マクロレジームフィルター（`^VIX >= 25.0` または前日比 `>= +15%` 遮断、日米金利差5日急落 `<= -0.25` クロス円ロング抑制）
  4. In-Sample 動的通貨ペア選別（直近180日 IS 内で `PF < 1.00` かつ `取引 >= 15` のワースト最大2ペアを自動除外）
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yaml

ENGINE_SRC = Path(__file__).resolve().parent
APP_ROOT = ENGINE_SRC.parent
REPO_ROOT = APP_ROOT.parent if (APP_ROOT.parent / "research").exists() else APP_ROOT
for p_cand in (REPO_ROOT, APP_ROOT, ENGINE_SRC):
    if str(p_cand) not in sys.path:
        sys.path.insert(0, str(p_cand))

from broker_sim import DIR, Bar, Broker  # noqa: E402
from config import PAIRS, Settings  # noqa: E402
from database import Database, from_iso, to_iso  # noqa: E402
from macro_feed.calendar_feed import (  # noqa: E402
    fetch_calendar_events,
    import_calendar_csv,
    mock_calendar_events,
)
from macro_feed.market_macro import fetch_macro_market, mock_macro_points  # noqa: E402
from macro_feed.news_feed import fetch_news_feeds, mock_news_items  # noqa: E402
from macro_feed.store import MacroStore  # noqa: E402
from research.backtester import (  # noqa: E402
    WF_FEATURE_COLS,
    CostModel,
    FoldPredictor,
    StrategySpec,
    build_causal_features,
    build_is_training_dataset,
)
from research.data_loader import MAJOR_PAIRS, attach_published_at, slice_as_of  # noqa: E402
from research.is_pair_selector import ISPairSelectorConfig, select_active_pairs_for_fold  # noqa: E402
from research.macro_regime_filter import MacroRegimeConfig, MacroRegimeFilter  # noqa: E402
from risk_guard.controller import RiskGuardController  # noqa: E402
from risk_guard.schemas import (  # noqa: E402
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

log = logging.getLogger("engine.phase6")


def resolve_candidate_yaml(configured_path: str = "") -> Path:
    """コンテナ内 (`/app/configs/...`) またはホスト側 (`configs/...`) の候補設定パスを解決する。"""
    candidates = []
    if configured_path:
        candidates.append(Path(configured_path))
    candidates.extend([
        Path("/app/configs/phase6_candidate.yaml"),
        REPO_ROOT / "configs" / "phase6_candidate.yaml",
        APP_ROOT / "configs" / "phase6_candidate.yaml",
    ])
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"phase6_candidate.yaml が見つかりません: {[str(x) for x in candidates]}")


class Phase6LiveBridge:
    """`P6_D_is_pair_filter` を既存の `Database` / `Broker`（ダッシュボード・レポート互換）上で稼働させるブリッジ。"""

    def __init__(self, settings: Settings, db: Database, broker: Broker, synthetic: bool = False):
        self.s = settings
        self.db = db
        self.broker = broker
        self.synthetic = synthetic

        # 1. 実弾ロック強制確認（LIVE なら即座に例外送出）
        self.execution_mode = enforce_execution_mode(settings.execution_mode)

        # 2. phase6_candidate.yaml の読み込み
        self.yaml_path = resolve_candidate_yaml(settings.phase6_candidate_config)
        with open(self.yaml_path, "r", encoding="utf-8") as fh:
            raw_cfg = yaml.safe_load(fh) or {}

        yaml_mode = enforce_execution_mode(raw_cfg.get("execution_mode", self.execution_mode))
        if not raw_cfg.get("live_execution_locked", True):
            raise PermissionError("live_execution_locked=False の設定は許可されていません。")
        self.execution_mode = yaml_mode
        self.pattern_name = str(raw_cfg.get("selected_pattern", "P6_D_is_pair_filter"))
        self.target_pairs: list[str] = [p for p in raw_cfg.get("pairs", list(MAJOR_PAIRS)) if p in PAIRS]

        st_dict = dict(raw_cfg.get("strategy_spec", {}))
        self.spec = StrategySpec(**st_dict) if st_dict else StrategySpec(name="LGBM_SWING_1H")

        wick_dict = dict(raw_cfg.get("wick_protection", {}))
        self.sl_buffer_mult = float(wick_dict.get("sl_buffer_mult", 1.25))
        self.min_sl_atr = float(wick_dict.get("min_sl_atr", 2.5))
        self.disable_early_be = bool(wick_dict.get("disable_early_be", True))
        self.eff_sl_atr = max(self.spec.sl_atr * self.sl_buffer_mult, self.min_sl_atr)
        self.eff_tp_atr = float(wick_dict.get("tp_atr_override") or self.spec.tp_atr)
        self.max_hold_td = timedelta(hours=self.spec.max_hold_bars)

        t1_dict = dict(raw_cfg.get("risk_guard", {}).get("tier1", {}))
        self.t1_cfg = Tier1Config(**t1_dict) if t1_dict else Tier1Config(
            breaker_action="SMART_ESCAPE",
            breaker_direction_mode="ADVERSE_ONLY",
            pre_event_policy="SMART_ESCAPE",
            surprise_action="SMART_ESCAPE",
            kill_switch_action="SMART_ESCAPE",
        )
        self.guard = RiskGuardController(
            tier1=Tier1Guard(self.t1_cfg),
            tier2=Tier2LLMJudge(Tier2Config.from_env()),
            execution_mode=self.execution_mode,
        )

        m_dict = dict(raw_cfg.get("macro_regime_filter", {}).get("config", {}))
        self.macro_cfg = MacroRegimeConfig(**m_dict) if m_dict else MacroRegimeConfig()
        self.macro_store = MacroStore(db_path=self.s.macro_db_path)

        sel_dict = dict(raw_cfg.get("is_pair_selector", {}).get("config", {}))
        self.selector_cfg = ISPairSelectorConfig(**sel_dict) if sel_dict else ISPairSelectorConfig()

        cost_json = REPO_ROOT / "data" / "derived" / "cost_profile.json"
        if not cost_json.exists():
            cost_json = Path("/app/data/derived/cost_profile.json")
        self.cost_model = CostModel.from_json(cost_json if cost_json.exists() else None)

        self.predictor = FoldPredictor(self.spec)
        self.active_pairs: list[str] = list(self.target_pairs)
        self.excluded_pairs: list[str] = []
        self._last_macro_sync: datetime | None = None
        self._current_day_utc: str = ""
        self._day_start_equity: float = float(self.s.initial_balance)
        self._consecutive_losses: int = 0

        self.db.set_state("execution_mode", self.execution_mode)
        self.db.set_state("phase6_pattern", self.pattern_name)
        log.info(
            "Phase6LiveBridge 初期化完了: mode=%s (LIVE=LOCKED) pattern=%s pairs=%s SL=%.2fA TP=%.2fA early_BE=%s CB=%s",
            self.execution_mode,
            self.pattern_name,
            self.target_pairs,
            self.eff_sl_atr,
            self.eff_tp_atr,
            "OFF" if self.disable_early_be else "ON",
            self.t1_cfg.breaker_direction_mode,
        )

    def refresh_macro_feeds(self, now_utc: datetime, force: bool = False) -> None:
        """経済指標カレンダー・VIX/金利差・中銀RSSニュースを `MacroStore` へ同期する（60分間隔）。"""
        if (
            not force
            and self._last_macro_sync is not None
            and (now_utc - self._last_macro_sync) < timedelta(minutes=60)
        ):
            return
        if self.synthetic:
            self.macro_store.upsert_events(mock_calendar_events(anchor_utc=now_utc))
            self.macro_store.upsert_market_points(mock_macro_points(days=20, anchor_utc=now_utc))
            self.macro_store.upsert_news(mock_news_items(anchor_utc=now_utc))
        else:
            # 実稼働ペーパートレードでは架空モック指標を注入せず、実データ（yfinance ^VIX/^TNX・中銀公式RSS・任意CSV/API）のみ同期
            fetch_calendar_events(store=self.macro_store, use_mock_fallback=False, anchor_utc=now_utc)
            cal_csv = Path(self.s.db_path).parent / "calendar.csv"
            if cal_csv.exists():
                import_calendar_csv(cal_csv, store=self.macro_store)
            pts = fetch_macro_market(store=self.macro_store, period="3mo", use_mock_fallback=False, anchor_utc=now_utc)
            if not pts and self.s.allow_synthetic:
                self.macro_store.upsert_market_points(mock_macro_points(days=20, anchor_utc=now_utc))
            fetch_news_feeds(store=self.macro_store, use_mock_fallback=False, anchor_utc=now_utc)
        self._last_macro_sync = now_utc

    def closed_1h_bars(self, raw_bars: dict[str, pd.DataFrame], now_utc: datetime) -> dict[str, pd.DataFrame]:
        """`published_at <= now_utc`（足確定済み）の1時間足のみを厳格抽出する（未確定の形成中バーを遮断）。"""
        out: dict[str, pd.DataFrame] = {}
        for p in self.target_pairs:
            df = raw_bars.get(p)
            if df is None or df.empty:
                continue
            with_pub = attach_published_at(df, "1h")
            settled = slice_as_of(with_pub, now_utc)
            if not settled.empty:
                out[p] = settled
        return out

    def train_and_select_pairs(self, raw_bars: dict[str, pd.DataFrame], now_utc: datetime) -> dict:
        """直近 180 日の確定 1H バーのみで IS ペア選別と Horizon Purge 付きモデル再学習を実行する。"""
        enforce_execution_mode(self.execution_mode)
        self.refresh_macro_feeds(now_utc, force=True)
        settled = self.closed_1h_bars(raw_bars, now_utc)
        if not settled:
            return {"samples": 0, "source": "rule_p6d", "active_pairs": self.active_pairs}

        all_pub = sorted({ts for df in settled.values() for ts in pd.DatetimeIndex(df["published_at"])})
        is_end = pd.Timestamp(all_pub[-1])
        is_start = max(pd.Timestamp(all_pub[0]), is_end - pd.Timedelta(days=180))

        # 1) In-Sample 動的通貨ペア選別（IS PF < 1.00 & 取引 >= 15 を最大 2 ペア除外）
        sel_res = select_active_pairs_for_fold(
            bars_or_feats_by_pair=settled,
            is_start=is_start,
            is_end=is_end,
            spec=self.spec,
            cost_model=self.cost_model,
            sl_atr_eff=self.eff_sl_atr,
            tp_atr_eff=self.eff_tp_atr,
            disable_early_be=self.disable_early_be,
            fold_id=1,
            cfg=self.selector_cfg,
            units=self.s.units,
        )
        self.active_pairs = list(sel_res.active_pairs) if sel_res.active_pairs else list(self.target_pairs)
        self.excluded_pairs = list(sel_res.excluded_pairs)

        # 2) Horizon Purge 付き In-Sample 学習
        train_df = build_is_training_dataset(
            settled,
            is_start=is_start,
            is_end=is_end,
            horizon=self.spec.horizon,
        )
        self.predictor.fit(train_df)
        src_name = f"{self.predictor.backend}_p6d"
        metrics = {
            "samples": self.predictor.train_samples,
            "source": src_name,
            "is_start": str(is_start),
            "is_end": str(is_end),
            "active_pairs": self.active_pairs,
            "excluded_pairs": self.excluded_pairs,
        }
        self.db.set_state("last_train_at", to_iso(now_utc))
        self.db.set_state("model_source", src_name)
        self.db.set_state("model_metrics", json.dumps(metrics, ensure_ascii=False))
        self.db.set_state("phase6_active_pairs", ",".join(self.active_pairs))
        self.db.set_state("phase6_excluded_pairs", ",".join(self.excluded_pairs))
        self.db.set_state("phase6_pair_is_stats", json.dumps(sel_res.pair_is_stats, ensure_ascii=False))
        log.info(
            "Phase6 再学習＆ISペア選別完了: model=%s samples=%d active=%s excluded=%s",
            src_name,
            self.predictor.train_samples,
            self.active_pairs,
            self.excluded_pairs,
        )
        return metrics

    def _manage_settled_exits(
        self,
        settled: dict[str, pd.DataFrame],
        rates: dict[str, float],
    ) -> list[int]:
        """確定済み 1H バーに対して既存 SWING 建玉の SL / TP / 36時間 TIME 決済を処理する（早期BEは無効）。"""
        closed_ids: list[int] = []
        for pos in self.broker.open_positions():
            df = settled.get(pos["pair"])
            if df is None or df.empty:
                continue
            last_checked = pd.Timestamp(from_iso(pos["last_bar_ts"]))
            new_bars = df[df.index > last_checked]
            entry_t = from_iso(pos["entry_time"])
            for ts, r in new_bars.iterrows():
                bar = Bar(ts.to_pydatetime(), float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]))
                hit = self.broker.check_exit(pos, bar)
                if hit:
                    pl = self.broker.close_position(pos["id"], hit[0], bar.ts, hit[1], rates)
                    self._consecutive_losses = (self._consecutive_losses + 1) if pl < 0 else 0
                    closed_ids.append(pos["id"])
                    break
                bar_close_t = bar.ts + timedelta(hours=1)
                if bar_close_t - entry_t >= self.max_hold_td:
                    pl = self.broker.close_market(pos["id"], bar.close, bar_close_t, "TIME", rates)
                    self._consecutive_losses = (self._consecutive_losses + 1) if pl < 0 else 0
                    closed_ids.append(pos["id"])
                    break
                half = self.s.pairs[pos["pair"]].spread / 2.0
                d = DIR[pos["side"]]
                fav = (bar.high - half) if d == 1 else (bar.low + half)
                best = pos["best_price"] if pos["best_price"] is not None else pos["entry_price"]
                best = max(best, fav) if d == 1 else min(best, fav)
                self.broker.update_position(pos["id"], best_price=best, last_bar_ts=to_iso(bar.ts))
                pos["best_price"] = best
                pos["last_bar_ts"] = to_iso(bar.ts)
        return closed_ids

    def run_cycle(
        self,
        raw_bars: dict[str, pd.DataFrame],
        rates: dict[str, float],
        now_utc: datetime,
        market_open: bool,
        retrain_needed: bool,
    ) -> dict:
        """1サイクル分の `P6_D_is_pair_filter` 決済・防御・マクロ判定・新規仮想発注を実行する。"""
        enforce_execution_mode(self.execution_mode)
        self.refresh_macro_feeds(now_utc, force=False)

        settled = self.closed_1h_bars(raw_bars, now_utc)
        closed_ids = self._manage_settled_exits(settled, rates)
        swap_cnt = self.broker.apply_daily_swap(now_utc)
        losscut_ids = self.broker.check_losscut(rates, now_utc)

        if retrain_needed or (self.predictor.booster is None and self.predictor.train_samples == 0):
            self.train_and_select_pairs(raw_bars, now_utc)

        # 日次損失・連敗カウンタ更新
        acct_pre = self.broker.account_summary(rates)
        day_str = now_utc.astimezone(timezone.utc).strftime("%Y-%m-%d")
        if day_str != self._current_day_utc:
            self._current_day_utc = day_str
            self._day_start_equity = float(acct_pre["equity"])
            self._consecutive_losses = 0
        daily_loss = max(0.0, self._day_start_equity - float(acct_pre["equity"]))
        daily_dd = daily_loss / max(self._day_start_equity, 1.0)

        # 確定 1H バーから因果特徴量を構築
        causal_feats = build_causal_features(settled)
        anomaly_inputs: list[MarketAnomalyInput] = []
        range_shocked: dict[str, pd.Series] = {}
        latest_rows: list[pd.Series] = []
        latest_atrs: dict[str, float] = {}

        # 同一1時間足に対するサーキットブレーカーの二重発火を防ぐため、新規確定足がある場合のみバー値幅異常を渡す
        last_cb_bar_iso = self.db.get_state("phase6_last_cb_bar_pub", "")
        newest_pub_ts = max(
            (pd.Timestamp(f["published_at"].iloc[-1]) for f in causal_feats.values() if not f.empty),
            default=None,
        )
        is_new_1h_bar = newest_pub_ts is not None and to_iso(newest_pub_ts.to_pydatetime()) > last_cb_bar_iso

        for p, f in sorted(causal_feats.items()):
            if f.empty:
                continue
            row = f.iloc[-1]
            atr_v = 0.0 if pd.isna(row["atr"]) else float(row["atr"])
            if atr_v > 0:
                latest_atrs[p] = atr_v
            if not row[WF_FEATURE_COLS + ["atr"]].isna().any():
                latest_rows.append(row)
            if is_new_1h_bar and atr_v > 0:
                rng = float(row["high"] - row["low"])
                sp = PAIRS[p].spread_pips
                anomaly_inputs.append(
                    MarketAnomalyInput(
                        pair=p,
                        current_spread_pips=sp,
                        normal_spread_pips=sp,
                        bar_range=rng,
                        atr=atr_v,
                        bar_open=float(row["open"]),
                        bar_close=float(row["close"]),
                    )
                )
                if (rng / atr_v) >= self.t1_cfg.range_atr_mult:
                    range_shocked[p] = row

        if is_new_1h_bar and newest_pub_ts is not None:
            self.db.set_state("phase6_last_cb_bar_pub", to_iso(newest_pub_ts.to_pydatetime()))

        # RiskGuard (Tier 1 ADVERSE_ONLY + SMART_ESCAPE + Tier 2 LLM Fail-Closed) 評価
        decision: GuardDecision = self.guard.step(
            now_utc=now_utc,
            store=self.macro_store,
            market_inputs=anomaly_inputs,
            daily_loss_jpy=daily_loss,
            daily_dd_pct=daily_dd,
            consecutive_losses=self._consecutive_losses,
        )

        # 既存建玉への防御アクション適用
        guard_affected = 0
        if decision.action in ("SMART_ESCAPE", "ESCAPE_ALL", "TIGHTEN_SL") or decision.directional_ban:
            for pos in self.broker.open_positions():
                pair = pos["pair"]
                mid = rates.get(pair, pos["entry_price"])
                half_sp = self.s.pairs[pair].spread / 2.0
                mark = (mid - half_sp) if pos["side"] == "BUY" else (mid + half_sp)
                atr_ref = latest_atrs.get(pair, float(pos["atr_at_entry"]))

                if decision.trigger_type == "adverse_circuit_breaker":
                    if pair not in range_shocked:
                        continue
                    s_row = range_shocked[pair]
                    adv = evaluate_adverse_cb_position(
                        side=pos["side"],
                        entry_price=float(pos["entry_price"]),
                        current_sl=float(pos["sl"]),
                        current_sl_state="TRAIL" if int(pos["be_moved"]) >= 2 else "INITIAL",
                        bar_open=float(s_row["open"]),
                        bar_close=float(s_row["close"]),
                        mark_price=mark,
                        atr=atr_ref,
                        profit_threshold_atr=self.t1_cfg.smart_escape_atr_threshold,
                        lock_offset_atr=self.t1_cfg.smart_escape_lock_atr,
                        tighten_trail_atr=self.t1_cfg.smart_escape_trail_atr,
                    )
                    if adv.is_favorable_breakout:
                        if adv.disposition == "FAVORABLE_LOCK":
                            self.broker.update_position(pos["id"], sl=adv.new_sl, be_moved=2)
                        continue
                    guard_affected += 1
                    if adv.disposition == "ESCAPE_ALL":
                        pl = self.broker.close_market(pos["id"], mid, now_utc, "SMART_ESCAPE_ADVERSE", rates)
                        self._consecutive_losses = (self._consecutive_losses + 1) if pl < 0 else 0
                        closed_ids.append(pos["id"])
                    else:
                        self.broker.update_position(pos["id"], sl=adv.new_sl, be_moved=2)
                    continue

                if decision.is_direction_banned(pair, pos["side"]) or (
                    decision.action == "ESCAPE_ALL" and decision.affects_pair(pair)
                ):
                    pl = self.broker.close_market(pos["id"], mid, now_utc, f"ESCAPE_{decision.trigger_type.upper()}", rates)
                    self._consecutive_losses = (self._consecutive_losses + 1) if pl < 0 else 0
                    closed_ids.append(pos["id"])
                    guard_affected += 1
                    continue

                if decision.action == "SMART_ESCAPE" and decision.affects_pair(pair):
                    out = evaluate_smart_escape_position(
                        side=pos["side"],
                        entry_price=float(pos["entry_price"]),
                        current_sl=float(pos["sl"]),
                        current_sl_state="TRAIL" if int(pos["be_moved"]) >= 2 else "INITIAL",
                        mark_price=mark,
                        atr=atr_ref,
                        profit_threshold_atr=self.t1_cfg.smart_escape_atr_threshold,
                        lock_offset_atr=self.t1_cfg.smart_escape_lock_atr,
                        tighten_trail_atr=self.t1_cfg.smart_escape_trail_atr,
                    )
                    guard_affected += 1
                    if out.disposition == "ESCAPE_ALL":
                        pl = self.broker.close_market(pos["id"], mid, now_utc, f"SMART_ESCAPE_{decision.trigger_type.upper()}", rates)
                        self._consecutive_losses = (self._consecutive_losses + 1) if pl < 0 else 0
                        closed_ids.append(pos["id"])
                    else:
                        self.broker.update_position(pos["id"], sl=out.new_sl, be_moved=2)

        self.guard.record_escape(now_utc, decision, guard_affected)
        self.db.set_state(
            "phase6_guard_status",
            json.dumps(decision.to_dict(), ensure_ascii=False),
        )

        # 最新シグナルのスコアリング＆ダッシュボード用 signals テーブル保存
        opened_ids: list[int] = []
        macro_filter = MacroRegimeFilter.from_store(
            self.macro_store, config=self.macro_cfg, as_of_limit=now_utc
        )

        if latest_rows:
            cand_df = pd.DataFrame(latest_rows)
            p_ups = self.predictor.predict_proba_up(cand_df)
            sig_records = []
            entry_candidates: list[tuple[float, str, str, float, pd.Timestamp]] = []

            for idx_r, (_, row) in enumerate(cand_df.iterrows()):
                pair = str(row["pair"])
                atr_v = float(row["atr"])
                p_up = float(p_ups[idx_r])
                side = "BUY" if p_up >= 0.5 else "SELL"
                win_prob = p_up if side == "BUY" else (1.0 - p_up)
                eff_sp = self.cost_model.effective_spread_price(pair)
                eff_slip = self.cost_model.effective_slip_price(pair)
                sp_atr = (eff_sp + 2.0 * eff_slip) / max(atr_v, 1e-9)
                rr = self.spec.tp_atr / max(self.spec.sl_atr, 1e-9)
                ev = win_prob * rr - (1.0 - win_prob) - sp_atr
                signed_ev = ev if side == "BUY" else -ev
                pub_ts = pd.Timestamp(row["published_at"])

                sig_records.append((
                    to_iso(pub_ts.to_pydatetime()),
                    pair,
                    p_up,
                    float(signed_ev),
                    float(row["str_diff_6"]),
                    atr_v,
                    f"{self.predictor.backend}_p6d",
                ))
                entry_candidates.append((ev, pair, side, atr_v, pub_ts))

            with self.db.transaction() as conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO signals VALUES (?,?,?,?,?,?,?)",
                    sig_records,
                )

            # 新しい 1H 確定バーが到来しており市場オープン中であれば新規エントリー判定
            last_entry_pub = self.db.get_state("phase6_last_entry_bar_pub", "")
            can_eval_new_bar = (
                market_open
                and newest_pub_ts is not None
                and to_iso(newest_pub_ts.to_pydatetime()) > last_entry_pub
            )
            if can_eval_new_bar and newest_pub_ts is not None:
                self.db.set_state("phase6_last_entry_bar_pub", to_iso(newest_pub_ts.to_pydatetime()))
                held_pairs = {x["pair"] for x in self.broker.open_positions()}
                slots = self.spec.max_positions - len(held_pairs)
                active_set = set(self.active_pairs)

                entry_candidates.sort(key=lambda x: x[0], reverse=True)
                for ev, pair, side, atr_v, pub_ts in entry_candidates:
                    if slots <= 0:
                        break
                    if pair not in active_set or pair in held_pairs or pair not in rates:
                        continue
                    if atr_v <= 0:
                        continue
                    eff_sp = self.cost_model.effective_spread_price(pair)
                    eff_slip = self.cost_model.effective_slip_price(pair)
                    sp_atr = (eff_sp + 2.0 * eff_slip) / atr_v
                    if sp_atr > self.spec.max_spread_atr_ratio:
                        continue

                    # 勝率閾値と最小EV判定
                    p_row = sig_records[[r[1] for r in sig_records].index(pair)]
                    p_up_val = float(p_row[2])
                    win_prob = p_up_val if side == "BUY" else (1.0 - p_up_val)
                    if win_prob < self.spec.score_threshold or ev < self.spec.min_ev:
                        continue

                    if not self.guard.can_open_position(now_utc, pair, side, decision):
                        continue

                    m_dec = macro_filter.evaluate_entry(now_utc, pair, side)
                    if not m_dec.allowed:
                        log.info("マクロレジームフィルター遮断 %s %s: %s", pair, side, m_dec.reason)
                        continue

                    mid = rates[pair]
                    entry_px = self.broker.exec_price(pair, side, mid, opening=True)
                    d = DIR[side]
                    sl_px = entry_px - d * self.eff_sl_atr * atr_v
                    tp_px = entry_px + d * self.eff_tp_atr * atr_v
                    bar_open_dt = (pub_ts - pd.Timedelta(hours=1)).to_pydatetime()
                    pid = self.broker.open_position(
                        pair=pair,
                        strategy="SWING",
                        side=side,
                        mid=mid,
                        atr_value=atr_v,
                        sl=sl_px,
                        tp=tp_px,
                        ts=now_utc,
                        rates=rates,
                        score=float(ev if side == "BUY" else -ev),
                        units=self.s.units,
                        bar_ts=bar_open_dt,
                    )
                    if pid:
                        opened_ids.append(pid)
                        held_pairs.add(pair)
                        slots -= 1

        return {
            "closed": closed_ids,
            "opened": opened_ids,
            "swap": swap_cnt,
            "losscut": losscut_ids,
            "guard_action": decision.action,
            "guard_trigger": decision.trigger_type,
            "active_pairs": list(self.active_pairs),
            "excluded_pairs": list(self.excluded_pairs),
            "execution_mode": self.execution_mode,
        }
