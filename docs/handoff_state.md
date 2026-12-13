# Handoff State (STEP 0 完了)

- **現在フェーズ:** STEP 0 完了（設計承認待ち）。既存ライブコード（`engine/src/` 等）は未変更。
- **完了済み成果物:**
  - `scripts/analyze_history_cost.py`: 約定履歴CSVから実測コスト・保有時間/時間帯別損益を集計（`resolve_input_csv`, `analyze`, `main`）
  - `data/derived/cost_profile.json`: `reports/manual_trades_20261213_081147.csv`（1,118件）の集計結果
  - `docs/upgrade_design.md`: Phase 1〜4 の非破壊モジュール分離設計書（`research/`, `stress_test/`, `macro_feed/`, `risk_guard/`）
- **実測コスト要点:**
  - 全体 1,118件 `-33,106.9円`（SCALP: 1,063件 PF 0.879 `-43,845円` / SWING: 55件 PF 1.216 `+10,738円`）
  - SCALPは15分以内決済（`-104,690円`）が赤字主因、16分以上保有は `+60,844円`
  - BEマイナス滑り実測: EURUSD 61.1%(0.45p), AUDUSD 62.5%(1.12p), USDJPY 40.7%(0.53p), GBPJPY 33.3%(0.66p)
- **実行コマンド:**
  - コスト再集計: `python scripts/analyze_history_cost.py`（任意CSVは `--input <path>`）
- **テスト・確認結果:**
  - `scripts/analyze_history_cost.py` 正常終了（終了コード0、要約出力20行）
  - 生CSVの直接閲覧なし、`docs/` の既存 GitHub Pages ファイル（`index.html`, `latest.csv`, `.nojekyll`）維持
- **未解決・次のアクション:**
  - ユーザーによる `docs/upgrade_design.md` の承認後、Phase 1（`research/` 複数年データローダー＋WF検証＋Look-aheadテスト）へ着手
  - ホストPython 3.11に `pandas` / `pytest` / `tzdata` が未導入のため、テスト実行は Docker または専用 `.venv` を利用予定
  - `GEMINI.md` がリポジトリ直下に未配置（必要なら配置）
