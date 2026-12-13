# Handoff State (Phase 6 完了 — `P6_D_is_pair_filter` 厳格基準 PASSED)

- **現在フェーズ:** Phase 6 完了。既存本番コード（`engine/src/`, `dashboard/`）および元データ（`data/raw/`, `約定履歴.csv`）は一切不変。デフォルト `EXECUTION_MODE="FORWARD_PAPER"`、`LIVE` ハードロック維持。グリッドサーチ・事後ペア固定除外は一切不使用。
- **Phase 6 追加・更新モジュール:**
  - `risk_guard/tier1_guard.py`, `risk_guard/controller.py`: `ADVERSE_ONLY` サーキットブレーカー＆ `evaluate_adverse_cb_position`（逆行大陰陽線のみ `SMART_ESCAPE`、順行ブレイクは `FAVORABLE_HOLD` / `FAVORABLE_LOCK` で継続）。
  - `research/macro_regime_filter.py`: `MacroRegimeFilter`・`ensure_macro_history_cached`（`published_at <= t` 前営業日確定値のみ参照：VIX>=25/+15%遮断・クロス円ロングに対する日米金利差5日急落 `<= -0.25` 抑制・VIX欠損時 Fail-Closed）。
  - `research/is_pair_selector.py`: `select_active_pairs_for_fold`（各FoldのIS期間内のみを時系列3分割検証し、`PF<1.00` & `取引>=15` のワースト最大2ペアを当該OOSから自動除外、OOS情報ゼロ）。
  - `research/guarded_backtester.py`, `scripts/run_phase6_ablation.py`: `V0`＋固定4パターン（`P6_A`〜`P6_D`）一括検証。
  - `reports/phase6_ablation_report.md`, `configs/phase6_candidate.yaml`: 比較表・誤爆削減表・Fold別除外推移・採用候補設定。
  - `tests/test_phase6_adverse_cb_macro.py`: 順行/逆行CB分岐・マクロ因果性・IS選別OOS非参照テスト（4件）。
- **Phase 6 比較結果（基準: 通常OOS `PF>=1.15`, `DD<=15%`, `取引>=100` かつ `Noise PF>=1.00`, `Comb PF>=1.00`）:**
  - `V0_baseline`: 1,220件, 通常PF `1.123` (`+302,737円`), DD `1.65%` | Noise `0.901`, Slip `1.090`, Top5 `0.922`, Comb `0.944` → **REJECTED**
  - `P6_A_wick_only`: 846件, 通常PF `1.148` (`+360,260円`), DD `1.63%` | Noise `1.057`, Slip `1.134`, Top5 `1.006`, Comb `1.070` → **REJECTED**
  - `P6_B_wick_adverse_cb`: 767件, 通常PF `1.098` (`+188,863円`), DD `1.24%` | Noise `1.056`, Comb `1.136` | `<1A`強制決済 `198→142件(-56)` → **REJECTED**
  - `P6_C_macro_regime`: 709件, 通常PF `1.090` (`+163,648円`), DD `1.25%` | Noise `1.058`, Comb `1.119` | `<1A`強制決済 `198→114件(-84)` → **REJECTED**
  - **`P6_D_is_pair_filter`**: 449件, **通常PF `1.294` (`+362,332円`), DD `0.84%`** | **Noise `1.274`, Slip `1.268`, Top5 `1.135`, Comb `1.143`**, MC DD95% `1.11%` | `<1A`強制決済 **`198→35件(-163件 / 82.3%削減)`** → **`PASSED`**
- **実行コマンド ＆ テスト結果:**
  - 全テスト: `pytest -q` → **66 passed in 28.72s**（既存62＋Phase6 4、全件PASS）
  - アブレーション再実行: `python scripts/run_phase6_ablation.py`
- **次ステップ:** `configs/phase6_candidate.yaml`（`P6_D_is_pair_filter`, `FORWARD_PAPER`, `live_execution_locked: true`）を用いた長期 `live-paper` フォワード監視へ移行可能。
