# Handoff State (Phase 7.6 合格モデル `Z2_win_session_meta_is` 統合完了・Docker起動待ち)

- **現在フェーズ:** Phase 7.6 にて **`Z2_win_session_meta_is`**（ロンドン初動窓アジアレンジ・ブレイク ＋ トリプルバリア・メタML ＋ Zスコア選定 ＋ ISペア選別）が全厳格基準を完全クリアして **PASSED**。本番ペーパートレード（`engine/src/`）への統合・`pytest` 全75件PASS完了。
- **実弾ロック・安全性:** `EXECUTION_MODE="FORWARD_PAPER"` 維持、`LIVE` 実弾発注はハードロック維持（`Settings.__post_init__` / `enforce_execution_mode`）。
- **検証成績（低スプレッド10ペア・28 Fold・実測コスト込み）:**
  - `Z2_win_session_meta_is`: 取引 **`1,124` 回**（**`9.6/週`**, 0回Fold **`0/28`**, BUY `62.4%`）, 勝率 `48.9%`, **OOS PF `1.168` (`+358,921円`, 最大DD `0.71%`)**
  - 4種ストレス全黒字: `price_noise=1.000` / `slippage_shock=1.054` / `drop_top5=1.008` / `combined_worst=1.071` / MC95 DD `1.51%` / 破産確率 `0.0%` → **PASSED**
  - 参考（他候補）: `Z_tokyo` PF `0.991` / `Z_ny` PF `0.881` / `Y2_tuned_mr` PF `0.984` / `YZ_portfolio` PF `1.046`
- **統合済みファイル:**
  - `configs/phase7_candidate.yaml`: 合格設定（`session_windows: [london]`, `SL=2.5A`, `TP=3.5A`, `max_hold=18h`, `ADVERSE_ONLY` CB + `SMART_ESCAPE`, 因果マクロフィルター）
  - `engine/src/phase7_live_bridge.py`: `Phase7LiveBridge`（`Database`/`Broker`/ダッシュボード完全互換）
  - `engine/src/config.py`, `engine/src/main.py`, `.env`, `.env.example`: `PHASE7_MODE=1` 切替
  - `tests/test_phase7_live_deploy.py`: 起動〜サイクル〜レポート生成の結合テスト追加
  - `reports/phase7_yz_portfolio_report.md`: Phase 7.6 比較レポート
- **テスト結果:** `pytest -q` → **75 passed in 28.57s**
- **残作業（Docker デーモン停止中のため手動起動後 1 コマンド）:**
  - Docker Desktop 起動後に実行: `docker compose -f C:\Users\david\fx-paper-trader\docker-compose.yml up -d --build engine`
