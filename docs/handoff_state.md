# Handoff State (Phase 6 本番ペーパートレード・方針B閾値緩和デプロイ完了)

- **現在フェーズ:** Phase 6 合格モデル `P6_D_is_pair_filter` に対し、実運用1週間の約定ゼロ診断を踏まえた **方針B（閾値1%緩和＋ISペア除外適正化）** を反映・再デプロイ完了。
- **実弾ロック・安全性確認:**
  - `EXECUTION_MODE="FORWARD_PAPER"` 稼働確認済み。`LIVE` 指定時は `Settings.__post_init__` および `enforce_execution_mode` が即座に例外送出しハードロック維持。
- **方針B 変更パラメータ（`configs/phase6_candidate.yaml` / `.env` / `.env.example`）:**
  - `strategy_spec.score_threshold`: `0.57` → **`0.56`**（上昇確率 56% 以上で買い / 44% 以下で売り）
  - `strategy_spec.min_ev`: `0.18` → **`0.15`**（`max_spread_atr_ratio=0.18` は厳格維持）
  - `is_pair_selector.config.min_is_trades`: `15` → **`12`**（閾値 0.56 との相乗効果で直近180日 IS 取引数が 40〜52 回確保され、不調ペアの自動除外が正常機能）
  - 防御機構（SL `2.5 ATR` / TP `3.5 ATR` / 早期BE無効 / `ADVERSE_ONLY` CB ＋ `SMART_ESCAPE` / 因果 VIX・金利差マクロフィルター）は一切緩めず完全維持。
- **2年14-Fold OOS 検証値（方針B）:**
  - 取引数 `584` 回（週平均約 `5.1` 回）、`PF = 1.105`、純利益 `+160,421 円`、最大DD `0.83%`（先週の VIX=25.4 荒れ相場でも無駄な損失 `0 円` を確認）。
- **テスト ＆ 再デプロイ後ヘルスチェック結果（2026-12-21 JST）:**
  - `pytest -q` → **68 passed**（全単体・結合テスト PASS）
  - Docker 稼働状態: `fx-engine` **Up (healthy)** / `fx-dashboard` **Up (healthy)** (`0.0.0.0:8501->8501/tcp`)
  - 起動ログ: `mode=FORWARD_PAPER (LIVE=LOCKED) pattern=P6_D_is_pair_filter`, `model=lgbm_p6d samples=15038`, **`active=['CADJPY', 'GBPJPY', 'USDJPY']` / `excluded=['AUDJPY', 'EURUSD']`**, `guard=NORMAL(none)`, エラー 0件。
- **運用コマンド:**
  - 状態・ログ確認: `docker ps` / `docker logs -f fx-engine`
  - 全テスト実行: `pytest -q`
