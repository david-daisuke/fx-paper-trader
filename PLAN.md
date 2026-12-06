# PLAN — 実装・テスト・起動検証計画

## 1. 実装タスク

| # | タスク | 成果物 | 状態 |
|---|---|---|---|
| 0 | ホスト環境の確認（docker / compose / python / pytest）、ディレクトリ・`.env`・`.gitignore` の作成 | `.env.example`, `.env`, `.gitignore`, `data/`, `reports/` | ✅ |
| 1 | 設計書の作成 | `SPEC.md`, `PLAN.md` | ✅ |
| 2 | 設定（ペア・スプレッド・スワップ・環境変数） | `engine/src/config.py` | ✅ |
| 3 | DB層（WAL、トランザクション、state KV） | `engine/src/database.py` | ✅ |
| 4 | 価格取得・スパイク除去・クローズ判定・合成データ | `engine/src/market_data.py` | ✅ |
| 5 | 特徴量（通貨強弱、ATR、ボラティリティ） | `engine/src/features.py` | ✅ |
| 6 | LightGBMスコアリングとルールベース代替 | `engine/src/model.py` | ✅ |
| 7 | 仮想ブローカー（証拠金、約定、スワップ、ロスカット） | `engine/src/broker_sim.py` | ✅ |
| 8 | 2戦略（SCALP / SWING）、建値移動、トレール | `engine/src/strategy.py` | ✅ |
| 9 | HTML/CSVレポート | `engine/src/report_generator.py` | ✅ |
| 10 | スケジューラ、状態復元、`--once` / `--dry-run` | `engine/src/main.py` | ✅ |
| 11 | Streamlitダッシュボード | `dashboard/app.py` | ✅ |
| 12 | Docker化 | `engine/Dockerfile`, `dashboard/Dockerfile`, `docker-compose.yml`, `.dockerignore` | ✅ |
| 13 | テスト | `tests/*.py` | ✅ |
| 14 | README | `README.md` | ✅ |

## 2. テスト項目

### tests/test_broker_sim.py
- BUYは ask、SELLは bid で建つ（スプレッドが反映される）
- 必要証拠金 = units × mid × Q2JPY / leverage
- TPに達したときの円換算損益（JPYクロス、EURUSDのUSDJPY換算）
- SLとTPが同じバーで成立したら SL を優先する
- 窓開け（ギャップ）時は始値で約定する
- 証拠金が足りない新規注文を拒否する
- スワップが1日1回だけ付与される（冪等）、木曜は3倍、日月は付与なし、付与時刻以降に建てた建玉は対象外
- 決済時にスワップが残高へ反映される
- 証拠金維持率がロスカット水準を下回ると全決済される
- `last_bar_ts` によって同じバーを二重判定しない

### tests/test_strategy.py
- SCALP: トリガーに達すると SL が建値（スプレッド込みの約定価格）へ移り、その後SLにかかると `BE` で決済される
- SWING: 建値移動のあとトレーリングでSLが有利な方向へだけ動き、`TRAIL` で決済される
- 閾値未満のシグナルでは建てない。同じペア・同じ戦略で重複して建てない。戦略ごとの上限を守る
- SWINGは長期の強弱差の向きが一致しないと建てない
- 保有時間を超えると `TIME` で決済される
- 特徴量: 円が一律に下落すると S_JPY = −ln(1.01) になり他通貨は正になる、ATRが手計算と一致する、合成データのクロスレートが整合している
- スパイク除去と市場クローズ判定

### tests/test_report.py
- 取引のないDBでもHTML/CSVを生成できる
- 決済済みの取引がHTMLとCSVに出力される（列名、損益合計、スワップ列）
- サマリ（勝率、PF、実現損益）が手計算と一致する
- CSVがUTF-8 BOM付きである

## 3. Docker起動・検証手順

```bash
cd ~/fx-paper-trader
python -m pytest -q                        # 1. 単体・結合テスト
docker compose build                       # 2. イメージのビルド
docker compose up -d                       # 3. 起動
docker compose ps                          # 4. engine / dashboard が Up(healthy) か確認
docker compose logs -f engine              # 5. 価格取得 → 学習 → サイクルのログを確認
docker compose exec engine python main.py --dry-run   # 6. ドライラン（DBの一時コピーで1サイクル + レポート生成。本番DBは変更しない）
# 週末など市場クローズ中に発注判定まで確認する場合: --ignore-market-hours を付ける
ls reports/                                # 7. report_*.html / trades_*.csv が生成されたか確認
curl -I http://localhost:8501              # 8. ダッシュボードの応答（HTTP 200）を確認
```

- 停止: `docker compose down`（`./data` に状態が残るので、再起動後に復元される）
- 初期化: `docker compose down && rm -rf data/*`
