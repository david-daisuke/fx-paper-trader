"""Phase 6 本番ペーパートレード統合テスト: Engine + Phase6LiveBridge (`P6_D_is_pair_filter`) ＆ 実弾ロック検証。"""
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


def test_settings_live_mode_hard_locked(tmp_path: Path):
    """Settings に LIVE を渡すと即座に PermissionError でハードロックされることを検証する。"""
    with pytest.raises(PermissionError):
        Settings(
            db_path=str(tmp_path / "fx.db"),
            report_dir=str(tmp_path / "reports"),
            execution_mode="LIVE",
        )


def test_engine_phase6_live_bridge_bootstrap_cycle_and_report(tmp_path: Path):
    """`Engine` が `phase6_candidate.yaml` を読み込んで `FORWARD_PAPER` 稼働し、SCALP 無効・ISペア選別・レポート生成が完結する。"""
    cand_yaml = ROOT / "configs" / "phase6_candidate.yaml"
    assert cand_yaml.exists()

    cfg = Settings(
        db_path=str(tmp_path / "fx.db"),
        macro_db_path=str(tmp_path / "macro_live.db"),
        report_dir=str(tmp_path / "reports"),
        yf_interval="1h",
        yf_period="730d",
        stale_minutes=180,
        execution_mode="FORWARD_PAPER",
        phase6_mode=True,
        phase6_candidate_config=str(cand_yaml),
        enable_scalp=False,
        enable_swing=True,
    )

    eng = Engine(cfg, synthetic=True, ignore_market_hours=True, daily_reports=False)
    assert eng.phase6_bridge is not None
    assert eng.phase6_bridge.execution_mode == "FORWARD_PAPER"
    assert eng.phase6_bridge.pattern_name == "P6_D_is_pair_filter"
    assert eng.phase6_bridge.eff_sl_atr == pytest.approx(2.5)
    assert eng.phase6_bridge.eff_tp_atr == pytest.approx(3.5)
    assert eng.phase6_bridge.disable_early_be is True
    assert eng.phase6_bridge.t1_cfg.breaker_direction_mode == "ADVERSE_ONLY"

    eng.bootstrap()
    res = eng.cycle(fetch=False)

    assert res["execution_mode"] == "FORWARD_PAPER"
    assert eng.db.get_state("execution_mode") == "FORWARD_PAPER"
    assert eng.db.get_state("phase6_pattern") == "P6_D_is_pair_filter"
    assert eng.db.get_state("heartbeat") is not None
    assert eng.db.get_state("model_source") in ("lgbm_p6d", "rule_p6d")
    assert len(res["active_pairs"]) >= 1

    # SCALP ポジションは 0 件であること（SWING のみ稼働）
    all_open = eng.broker.open_positions()
    assert all(p["strategy"] == "SWING" for p in all_open)

    rep = generate_report(eng.db, cfg, prefix="deploy_check", out_dir=cfg.report_dir, update_latest=False)
    assert Path(rep["paths"]["html"]).exists()
    eng.db.close()
