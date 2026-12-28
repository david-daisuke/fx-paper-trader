"""Phase 7 本番ペーパートレード統合テスト: Engine + Phase7LiveBridge (`Z2_win_session_meta_is`) ＆ 実弾ロック検証。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ENGINE_SRC = ROOT / "engine" / "src"
for p in (ROOT, ENGINE_SRC):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from config import Settings  # noqa: E402
from main import Engine  # noqa: E402
from report_generator import generate_report  # noqa: E402


def test_engine_phase7_live_bridge_bootstrap_cycle_and_report(tmp_path: Path):
    """`Engine` が `phase7_candidate.yaml` を読み込んで `FORWARD_PAPER` 稼働し、10ペア・ロンドン窓・レポート生成が完結する。"""
    cand_yaml = ROOT / "configs" / "phase7_candidate.yaml"
    assert cand_yaml.exists()

    cfg = Settings(
        db_path=str(tmp_path / "fx.db"),
        macro_db_path=str(tmp_path / "macro_live.db"),
        report_dir=str(tmp_path / "reports"),
        yf_interval="1h",
        yf_period="730d",
        stale_minutes=180,
        execution_mode="FORWARD_PAPER",
        phase7_mode=True,
        phase7_candidate_config=str(cand_yaml),
        enable_scalp=False,
        enable_swing=True,
    )

    eng = Engine(cfg, synthetic=True, ignore_market_hours=True, daily_reports=False)
    assert eng.phase6_bridge is not None
    assert eng.phase6_bridge.execution_mode == "FORWARD_PAPER"
    assert eng.phase6_bridge.pattern_name == "Z2_win_session_meta_is"
    assert eng.phase6_bridge.h_cfg.session_windows == ("london",)
    assert eng.phase6_bridge.eff_sl_atr == pytest.approx(2.5)
    assert eng.phase6_bridge.eff_tp_atr == pytest.approx(3.5)
    assert eng.phase6_bridge.t1_cfg.breaker_direction_mode == "ADVERSE_ONLY"
    assert len(eng.phase6_bridge.target_pairs) == 10

    eng.bootstrap()
    res = eng.cycle(fetch=False)

    assert res["execution_mode"] == "FORWARD_PAPER"
    assert eng.db.get_state("execution_mode") == "FORWARD_PAPER"
    assert eng.db.get_state("phase6_pattern") == "Z2_win_session_meta_is"
    assert eng.db.get_state("model_source") in ("lgbm_p7z", "rule_p7z")
    assert len(res["active_pairs"]) >= 4

    rep = generate_report(eng.db, cfg, prefix="deploy_check_p7", out_dir=cfg.report_dir, update_latest=False)
    assert Path(rep["paths"]["html"]).exists()
    eng.db.close()
