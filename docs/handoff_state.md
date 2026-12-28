# Handoff State (Phase 7.6 `Z2_win_session_meta_is` 本番 K8s `fx.cosicosilife.com` デプロイ完了)

- **現在フェーズ:** Phase 7.6 合格モデル **`Z2_win_session_meta_is`** を **`https://fx.cosicosilife.com`**（Kubernetes クラスタ `k8s-control` `192.168.2.13` / `fx-paper-trader` ns / `k8s-worker2`）へ本番デプロイ完了。
- **実弾ロック・安全性:** `EXECUTION_MODE="FORWARD_PAPER"` 稼働確認済み、`LIVE` 実弾発注はハードロック維持。切替前 DB バックアップ `/app/data/backup_pre_phase7_20261228.db` ＆ 旧 Deployment YAML `/tmp/fx-p7-deploy/deploy_backup_pre_p7.yaml` 保存済み。
- **採用モデル成績（低スプレッド10ペア・28 Fold・実測コスト込み）:**
  - `Z2_win_session_meta_is`: 取引 **`1,124` 回**（**`9.6/週`**, 0回Fold **`0/28`**, BUY `62.4%`）, 勝率 `48.9%`, **OOS PF `1.168` (`+358,921円`, 最大DD `0.71%`)**
  - 4種ストレス全黒字: `noise=1.000` / `slip=1.054` / `drop_top5=1.008` / `combo=1.071` / MC95 DD `1.51%` / 破産確率 `0.0%` → **PASSED**
- **K8s 反映構成（イメージ破壊ゼロ・ConfigMap subPath マウント）:**
  - `configmap/fx-configs`: `phase6_candidate.yaml` + `phase7_candidate.yaml`
  - `configmap/fx-phase7-code`: `config.py`, `main.py`, `phase7_live_bridge.py`, `phase7_hybrid.py`（readOnly subPath マウント）
  - `secret/fx-env`: `EXECUTION_MODE=FORWARD_PAPER`, `PHASE6_MODE=0`, `PHASE7_MODE=1`, `PHASE7_CANDIDATE_CONFIG=/app/configs/phase7_candidate.yaml`, `MAX_POSITIONS_PER_STRATEGY=6`, `SWING_MAX_HOLD_DAYS=0.75`
- **GitHub 同期:** `main` 最新コミット `db012c5`（`8a7370b` ＋ 新規ペア730日履歴自動取得修正）
- **テスト結果:** `pytest -q` → **75 passed**
- **運用コマンド（`k8s-control` `192.168.2.13`）:**
  - ログ確認: `kubectl -n fx-paper-trader logs -f deploy/fx-paper-trader -c engine`
  - 稼働確認: `kubectl -n fx-paper-trader get pods -o wide`
