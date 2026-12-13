# Handoff State (Phase 6 本番ペーパートレード統合・デプロイ完了)

- **現在フェーズ:** Phase 6 合格モデル `P6_D_is_pair_filter` の本番ペーパートレード環境（Docker `fx-engine` / `fx-dashboard`）統合・再デプロイ・ヘルスチェック完了。
- **実弾ロック・安全性確認:**
  - `EXECUTION_MODE="FORWARD_PAPER"` 稼働確認済み。`LIVE` 指定時は `Settings.__post_init__` および `enforce_execution_mode` が即座に例外送出しハードロック維持。
  - 旧5分足DBは `data/backup_pre_phase6_20261213/` へ完全退避し、クリーンな1時間足DB（5ペア計 `86,382` 本取得済み）で起動。
- **本番反映済み構成（`configs/phase6_candidate.yaml` 連動）:**
  - `engine/src/phase6_live_bridge.py`: `Phase6LiveBridge`（SCALP 無効化、`LGBM_SWING_1H` 確定足運用、SL `2.5 ATR` / TP `3.5 ATR` / 早期BE無効 / 最大36h）
  - 防御・フィルター: `ADVERSE_ONLY` 方向考慮CB ＋ `SMART_ESCAPE` ＋ Tier 2 LLM Fail-Closed、実 `^VIX`/`^TNX` 因果マクロレジームフィルター、直近180日 IS 動的ペア選別（初回選出: 稼働 `EURUSD,GBPJPY,USDJPY` / 除外 `AUDJPY,CADJPY`）
  - `engine/src/config.py`, `engine/src/strategy.py`, `engine/src/main.py`, `dashboard/app.py`, `engine/Dockerfile`, `docker-compose.yml`, `.env`: 後方互換を維持して最小差分で接続。
  - `tests/test_phase6_live_deploy.py`: `LIVE` ロック・`Phase6LiveBridge` 起動〜サイクル〜レポート出力の結合テスト（2件）追加。
- **テスト ＆ デプロイ後ヘルスチェック結果:**
  - `pytest -q` → **68 passed in 33.65s**（既存66＋デプロイ検証2、全件PASS）
  - Docker 稼働状態: `fx-engine` **Up (healthy)** / `fx-dashboard` **Up (healthy)** (`0.0.0.0:8501->8501/tcp`)
  - 起動ログ確認: `mode=FORWARD_PAPER (LIVE=LOCKED) pattern=P6_D_is_pair_filter`, `model=lgbm_p6d samples=15277`, `guard=NORMAL(none)`, エラー・警告 0件、日次/最新HTMLレポート生成確認済み。
- **運用コマンド:**
  - 状態・ログ確認: `docker ps` / `docker logs -f fx-engine`
  - 全テスト実行: `pytest -q`
