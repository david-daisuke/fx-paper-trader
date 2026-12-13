"""Phase 1 単体検証テスト: Look-ahead bias（未来参照）ゼロ保証・実測コスト反映・自動棄却判定。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.backtester import (  # noqa: E402
    WF_FEATURE_COLS,
    AcceptanceCriteria,
    CostModel,
    FoldPredictor,
    StrategySpec,
    WalkForwardBacktester,
    build_causal_features,
    build_is_training_dataset,
    evaluate_acceptance,
    features_as_of,
    write_phase1_report,
)
from research.data_loader import (  # noqa: E402
    MAJOR_PAIRS,
    HistoricalDataLoader,
    resample_ohlcv,
    slice_as_of,
    synthetic_multiyear_bars,
)


def _tamper_future_bars(
    bars_by_pair: dict[str, pd.DataFrame],
    cutoff_utc: pd.Timestamp,
) -> dict[str, pd.DataFrame]:
    """`published_at > cutoff_utc` の未来バーおよび未確定バーを極端に改ざんしたコピーを返す。"""
    mutated: dict[str, pd.DataFrame] = {}
    for pair, df in bars_by_pair.items():
        copy_df = df.copy()
        future_mask = copy_df["published_at"] > cutoff_utc
        for col in ("open", "high", "low", "close"):
            copy_df.loc[future_mask, col] = copy_df.loc[future_mask, col] * 25.0 + 123.45
        copy_df.loc[future_mask, "high"] = copy_df.loc[future_mask, ["open", "high", "low", "close"]].max(axis=1)
        copy_df.loc[future_mask, "low"] = copy_df.loc[future_mask, ["open", "high", "low", "close"]].min(axis=1)
        mutated[pair] = copy_df
    return mutated


def test_published_at_and_slice_as_of_blocks_unclosed_bars():
    """未確定バー（開始済みだが終了時刻前の足）が `slice_as_of` で厳格に遮断されることを検証する。"""
    bars_1h = synthetic_multiyear_bars(pairs=("USDJPY", "EURUSD"), timeframe="1h", n_bars=48, seed=7)
    df_1h = bars_1h["USDJPY"]

    # 例: 10:00 開始の1時間足は 11:00 に確定する
    bar_open = df_1h.index[10]
    expected_pub = bar_open + pd.Timedelta(hours=1)
    assert df_1h.loc[bar_open, "published_at"] == expected_pub

    # 10:59:59 時点では 10:00 開始バーはまだ未確定なので見えてはならない
    before_close = slice_as_of(df_1h, expected_pub - pd.Timedelta(seconds=1))
    assert bar_open not in before_close.index
    assert (before_close["published_at"] < expected_pub).all()

    # 11:00:00 ちょうどに確定して参照可能になる
    at_close = slice_as_of(df_1h, expected_pub)
    assert bar_open in at_close.index
    assert at_close.index[-1] == bar_open

    # 4時間足リサンプルでも 4時間経過するまで参照不可であることを検証
    df_4h = resample_ohlcv(df_1h, "4h")
    first_4h_open = df_4h.index[0]
    first_4h_pub = first_4h_open + pd.Timedelta(hours=4)
    assert df_4h.loc[first_4h_open, "published_at"] == first_4h_pub
    assert slice_as_of(df_4h, first_4h_open + pd.Timedelta(hours=3)).empty
    assert len(slice_as_of(df_4h, first_4h_pub)) == 1


def test_causal_features_invariant_to_future_tampering():
    """時刻 `t` より後に確定するバーを25倍に改ざんしても、時刻 `t` 以前の特徴量がビット単位で一致する。"""
    bars_a = synthetic_multiyear_bars(pairs=MAJOR_PAIRS, timeframe="1h", n_bars=320, seed=101)
    cutoff = bars_a["USDJPY"]["published_at"].iloc[200]
    bars_b = _tamper_future_bars(bars_a, cutoff)

    snap_a = features_as_of(bars_a, cutoff)
    snap_b = features_as_of(bars_b, cutoff)
    assert not snap_a.empty
    pd.testing.assert_frame_equal(snap_a, snap_b, check_exact=True)

    full_a = build_causal_features(bars_a)
    full_b = build_causal_features(bars_b)
    for pair in MAJOR_PAIRS:
        sub_a = full_a[pair][full_a[pair]["published_at"] <= cutoff][WF_FEATURE_COLS + ["atr"]]
        sub_b = full_b[pair][full_b[pair]["published_at"] <= cutoff][WF_FEATURE_COLS + ["atr"]]
        pd.testing.assert_frame_equal(sub_a, sub_b, check_exact=True)


def test_is_training_horizon_purge_prevents_oos_label_leakage():
    """IS 学習データ構築時に Horizon Purge が働き、OOS 期間の価格改ざんが学習済みモデルに一切影響しない。"""
    bars_a = synthetic_multiyear_bars(pairs=MAJOR_PAIRS, timeframe="1h", n_bars=600, seed=202)
    pub_series = bars_a["USDJPY"]["published_at"]
    is_start = pub_series.iloc[0]
    is_end = pub_series.iloc[400]
    horizon = 6

    bars_b = _tamper_future_bars(bars_a, is_end)

    train_a = build_is_training_dataset(bars_a, is_start=is_start, is_end=is_end, horizon=horizon)
    train_b = build_is_training_dataset(bars_b, is_start=is_start, is_end=is_end, horizon=horizon)

    assert not train_a.empty
    assert (train_a["published_at"] <= is_end).all()
    assert (train_a["target_published_at"] <= is_end).all()
    pd.testing.assert_frame_equal(train_a, train_b, check_exact=True)

    spec = StrategySpec(name="TEST_LGBM", model_type="lgbm", horizon=horizon, n_estimators=40, min_train_samples=100)
    pred_a = FoldPredictor(spec)
    pred_b = FoldPredictor(spec)
    pred_a.fit(train_a)
    pred_b.fit(train_b)
    assert pred_a.backend == "lgbm"

    probe_rows = features_as_of(bars_a, is_end)
    probs_a = pred_a.predict_proba_up(probe_rows)
    probs_b = pred_b.predict_proba_up(probe_rows)
    np.testing.assert_array_equal(probs_a, probs_b)


def test_walk_forward_backtester_invariant_to_future_bar_mutation():
    """OOS 期間途中の時刻 `t_cut` 以降を大改ざんしても、`t_cut` までの約定・残高・資産推移が完全一致する。"""
    bars_a = synthetic_multiyear_bars(pairs=MAJOR_PAIRS, timeframe="4h", n_bars=900, seed=303)
    # Fold 1: IS=80日(480本), OOS=30日(180本) → OOS 途中の 570 本目を cutoff に設定
    cutoff = bars_a["USDJPY"]["published_at"].iloc[570]
    bars_b = _tamper_future_bars(bars_a, cutoff)

    spec = StrategySpec(
        name="WF_CAUSAL_CHECK",
        model_type="lgbm",
        horizon=4,
        score_threshold=0.52,
        min_ev=-0.20,
        max_spread_atr_ratio=0.90,
        tp_atr=1.6,
        sl_atr=1.0,
        be_trigger_atr=0.6,
        max_hold_bars=8,
        n_estimators=40,
        min_train_samples=100,
    )
    cost = CostModel.from_json()
    bt = WalkForwardBacktester(cost_model=cost)

    res_a = bt.run(bars_a, timeframe="4h", spec=spec, is_days=80, oos_days=30, close_at_fold_end=False)
    res_b = bt.run(bars_b, timeframe="4h", spec=spec, is_days=80, oos_days=30, close_at_fold_end=False)

    eq_a = res_a.equity_curve[res_a.equity_curve["published_at"] <= cutoff].reset_index(drop=True)
    eq_b = res_b.equity_curve[res_b.equity_curve["published_at"] <= cutoff].reset_index(drop=True)
    assert len(eq_a) > 20
    pd.testing.assert_frame_equal(eq_a, eq_b, check_exact=True)

    closed_a = [t for t in res_a.trades if t.closed_at <= cutoff]
    closed_b = [t for t in res_b.trades if t.closed_at <= cutoff]
    assert len(closed_a) > 0
    assert closed_a == closed_b

    entries_a = sorted(
        [(t.pos_id, t.pair, t.side, t.opened_at, t.entry_price) for t in res_a.trades if t.opened_at <= cutoff],
        key=lambda x: x[0],
    )
    entries_b = sorted(
        [(t.pos_id, t.pair, t.side, t.opened_at, t.entry_price) for t in res_b.trades if t.opened_at <= cutoff],
        key=lambda x: x[0],
    )
    assert entries_a == entries_b


def test_parquet_cache_and_measured_cost_model_impact(tmp_path: Path):
    """Parquet キャッシュ往復と、`cost_profile.json` の実測コスト（スプレッド・BE滑り）反映を検証する。"""
    loader = HistoricalDataLoader(cache_dir=tmp_path / "raw")
    synth = synthetic_multiyear_bars(pairs=("USDJPY", "EURUSD"), timeframe="1h", n_bars=500, seed=404)
    for p, df in synth.items():
        loader._write_cache(df, loader.cache_path(p, "1h"))

    loaded = loader.load_many(pairs=("USDJPY", "EURUSD"), timeframe="1h", refresh=False)
    assert set(loaded.keys()) == {"USDJPY", "EURUSD"}
    pd.testing.assert_frame_equal(loaded["USDJPY"], synth["USDJPY"])

    real_cost = CostModel.from_json(be_slip_mode="expected")
    zero_cost = CostModel.from_json(spread_multiplier=0.0, slippage_multiplier=0.0, be_slip_mode="expected")

    # data/derived/cost_profile.json の実測 BE 滑りパラメータが読み込まれていることを確認
    assert real_cost.get("USDJPY").be_negative_slip_rate == pytest.approx(0.4074, abs=1e-3)
    assert real_cost.get("EURUSD").be_negative_slip_rate == pytest.approx(0.6111, abs=1e-3)

    spec = StrategySpec(
        name="COST_CHECK",
        model_type="rule",
        score_threshold=0.51,
        min_ev=-0.50,
        max_spread_atr_ratio=0.95,
        tp_atr=2.0,
        sl_atr=1.2,
        be_trigger_atr=0.4,
        max_hold_bars=10,
    )
    res_zero = WalkForwardBacktester(cost_model=zero_cost).run(loaded, "1h", spec=spec, is_days=8, oos_days=5)
    res_real = WalkForwardBacktester(cost_model=real_cost).run(loaded, "1h", spec=spec, is_days=8, oos_days=5)

    assert res_real.total_trades > 0
    assert res_real.total_cost_pips > 0.0
    assert res_zero.total_cost_pips == 0.0
    assert res_real.total_pl_jpy < res_zero.total_pl_jpy


def test_auto_rejection_criteria_and_markdown_report(tmp_path: Path):
    """合格基準（PF >= 1.15, MaxDD <= 15%, 取引数 >= 100）の自動合否判定とレポート出力を検証する。"""
    crit = AcceptanceCriteria(min_pf=1.15, max_dd_pct=0.15, min_trades=100)

    ok = evaluate_acceptance(profit_factor=1.22, max_drawdown_pct=0.09, total_trades=145, criteria=crit)
    assert ok.status == "ACCEPTED"
    assert ok.reasons == []

    low_pf = evaluate_acceptance(profit_factor=1.14, max_drawdown_pct=0.05, total_trades=150, criteria=crit)
    assert low_pf.status == "REJECTED"
    assert not low_pf.passed_pf

    high_dd = evaluate_acceptance(profit_factor=1.40, max_drawdown_pct=0.151, total_trades=150, criteria=crit)
    assert high_dd.status == "REJECTED"
    assert not high_dd.passed_dd

    few_trades = evaluate_acceptance(profit_factor=1.40, max_drawdown_pct=0.05, total_trades=99, criteria=crit)
    assert few_trades.status == "REJECTED"
    assert not few_trades.passed_trades

    bars = synthetic_multiyear_bars(pairs=("USDJPY", "EURUSD"), timeframe="4h", n_bars=400, seed=55)
    cost = CostModel.from_json()
    res = WalkForwardBacktester(cost_model=cost, criteria=crit).run(
        bars,
        timeframe="4h",
        spec=StrategySpec(name="SYNTH_REJECT_DEMO", model_type="rule"),
        is_days=30,
        oos_days=15,
    )
    out_md = write_phase1_report(
        [res],
        {"4h": HistoricalDataLoader(tmp_path).summarize(bars)},
        cost,
        crit,
        output_path=tmp_path / "phase1_wf_report.md",
    )
    text = out_md.read_text(encoding="utf-8")
    assert "Phase 1: 複数年ウォークフォワード検証" in text
    assert "SYNTH_REJECT_DEMO" in text
    assert res.judgment.status in text
