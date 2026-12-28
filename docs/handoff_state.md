# Handoff State (Phase 7.5 候補 X/Y/Z 一斉比較完了・平均回帰Y2が黒字PF 1.111達成)

- **現在フェーズ:** Phase 7.5 として、Phase 7 メタラベリング＋Zスコア選定＋IS選別基盤上に 3 つの新しい土台（X: 4Hトレンド＋キャリー / Y: 1H平均回帰逆張り / Z: 1Hセッション実需特化）を実装し、過去2年超（28 Fold）WF＋4種ストレステスト＋MC1,000回を一斉比較完了。
- **本番ペーパートレード影響:** 既存ライブ稼働コード（`engine/src/`, `dashboard/`）および元データは**一切変更なし**（`EXECUTION_MODE="FORWARD_PAPER"`、`LIVE` ロック維持）。
- **追加・更新ファイル:**
  - `research/phase7_hybrid.py`: `primary_mode`（`trend_carry_4h`, `mean_reversion_1h`, `session_flow_1h`）追加。
  - `scripts/run_phase7_xyz_eval.py`: 候補 X/Y/Z（各 raw vs meta_is の計6パターン）一斉検証ランナー。
  - `tests/test_phase7_hybrid.py`: 全4モードの未来参照ゼロ・ビット一致検証（計5件）。
  - `reports/phase7_xyz_report.md`: Phase 7.5 比較レポート。
- **検証結果サマリー（28 Fold・実測コスト込み・厳格基準 `PF>=1.15` & ストレス `PF>=1.00`）:**
  - `X1_4H_trend_carry_raw`: 15ペア 4H, 取引 `1130` (`9.6/w`), OOS PF `0.849`, combo `0.826` → REJECTED
  - `X2_4H_trend_carry_meta_is`: 15ペア 4H, 取引 `704` (`6.0/w`), OOS PF `0.769`, combo `0.677` → REJECTED
  - `Y1_1H_mean_rev_raw`: 低スプレッド10ペア 1H, 取引 `194` (`1.6/w`), OOS PF `0.988`, DD `0.33%` → REJECTED
  - **`Y2_1H_mean_rev_meta_is`**: 低スプレッド10ペア 1H, 取引 `126` (`1.1/w`, BUY `50.8%`), **OOS PF `1.111` (`+26,217円`, 最大DD `0.20%`)**, slip `0.962`, drop5 `0.950`, combo `0.906` → **黒字達成・合格目前**
  - `Z1_1H_session_flow_raw`: 低スプレッド10ペア 1H, 取引 `4427` (`37.6/w`, 0F `0/28`), OOS PF `0.930`, combo `0.868` → REJECTED
  - `Z2_1H_session_flow_meta_is`: 低スプレッド10ペア 1H, 取引 `2828` (`24.0/w`, 0F `0/28`), **OOS PF `0.981`**, **combo `0.945`** → REJECTED（ストレス耐性最高クラス）
- **核心的知見 ＆ 次の一手:**
  - FX 2024〜2026 では順張りブレイク系（P7_A/X）は全滅する一方、**1H 平均回帰逆張り（Y2）が唯一黒字（PF 1.111）** かつ **1H セッション実需（Z2）が週24回・0回Foldゼロ・combo 0.945** と極めて優秀。
  - 次は **Y2 の頻度・SL改善（`bb_z` 1.75 / SL 2.5A）＋ Z2 の3セッション窓別分解（黒字窓のみ抽出）の複合ポートフォリオ** で `PF >= 1.15` & 週 5〜15 回 & 全ストレス黒字を狙う。
- **テスト結果:** `pytest -q` 全件 PASS 確認済み。
