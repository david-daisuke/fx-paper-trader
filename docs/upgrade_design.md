# FX Paper Trader 次世代トレード基盤 改造設計書（STEP 0）

## 1. 現行システム分析サマリー

### 1.1 ディレクトリ構成と役割
- `engine/src/`: ライブペーパートレード本体（Docker常駐 `fx-engine`）
  - `config.py`: 15通貨ペア定義（`PAIRS`）、スプレッド/スワップ定数、`Settings.from_env()`、`quote_to_jpy()`
  - `database.py`: SQLite（WALモード・ネスト対応トランザクション）6テーブル（`prices`, `account`, `positions`, `equity_history`, `signals`, `state`）
  - `market_data.py`: `yfinance` 5分足取得、MADスパイク除去、NY時間週末クローズ判定、合成データ生成
  - `features.py`: 8通貨相対強弱（12/48本）・Wilder ATR(14)・RSI(14) 等 14特徴量（`FEATURE_COLS`）
  - `model.py`: LightGBM 1時間先二値分類（24時間再学習・80:20時系列分割＋Early Stopping）、EV算出、ルールベース縮退
  - `broker_sim.py`: 仮想口座（Bid/Ask約定、SL優先、窓開け始値約定、木曜3倍スワップ、維持率50%ロスカット）
  - `strategy.py`: `SCALP`（TP 1.5A / SL 1.0A / BE 0.7A / 24本）と `SWING`（TP 6A / SL 4A / BE 3A / TRAIL 3A / 5日）、戦略別 `min_ev`・`max_spread_atr_ratio`・`max_loss_per_trade_jpy`
  - `report_generator.py`: 単体HTML（インラインSVG）＆ UTF-8 BOM付きCSV出力
  - `main.py`: 5分サイクル常駐ループ、`--once` / `--dry-run`
- `dashboard/app.py`: Streamlit 監視UI（`fx-dashboard`, 60秒自動更新）
- `scripts/publish_report.ps1`: `docs/index.html` / `docs/latest.csv` の毎時05分 GitHub Pages 自動Push
- `tests/`: `pytest` 単体テスト（39件）

### 1.2 実測コスト分析（`data/derived/cost_profile.json` 要約）
対象: `reports/manual_trades_20261213_081147.csv`（1,118件、2026/12/07 09:01 〜 12/12 07:00 JST、合計 `-33,106.9円`）
- **SCALP（1,063件）:** 勝率 30.1%、PF 0.879、合計 `-43,845円`
  - 15分以内決済（`<=5m`: `-68,273円`、`6-15m`: `-36,417円`）が赤字の主因。16分以上保有は合計 `+60,844円`。
  - 時間帯別では東京（`-32,092円`）・ロンドン（`-14,721円`）・NY（`-18,536円`）でコスト負け。
- **SWING（55件）:** 勝率 60.0%、PF 1.216、平均 `+2.38p`、合計 `+10,738円`（ロンドン `+6,966円`、NY `+10,390円`）
- **建値決済(BE)のマイナス滑り実測:** 始値ギャップにより `EURUSD` 61.1%（平均 `0.45p`）、`AUDUSD` 62.5%（`1.12p`）、`USDJPY` 40.7%（`0.53p`）、`GBPJPY` 33.3%（`0.66p`）でマイナス滑りが発生。

---

## 2. 非破壊モジュール分離アーキテクチャ

### 基本原則
1. **既存本番コード不干渉:** `engine/src/`・`dashboard/`・`docker-compose.yml`・`scripts/publish_report.ps1` は現行ライブ稼働のまま維持し、Phase 1〜3 では原則一切変更しない。Phase 4 統合時も、既存の `Engine` に対しオプショナルなフック（`risk_guard=None` 時は従来動作と完全一致）として疎結合に接続する。
2. **独立パッケージ構成:** リポジトリ直下に検証・防御基盤パッケージを分離配置する。

```text
fx-paper-trader/
├── engine/src/                 # 既存ライブ稼働コード（維持）
├── research/                   # [Phase 1] 複数年データ取得・キャッシュ・WFバックテスト
│   ├── data_loader.py          # 5〜10年 OHLCV (1h/4h/1d/15m) 取得＆Parquet/SQLiteキャッシュ
│   ├── cost_model.py           # data/derived/cost_profile.json を読み込む実測コスト適用器
│   ├── walk_forward.py         # ローリング Walk-Forward 検証エンジン（IS/OOS分割・棄却判定）
│   └── report.py               # 合格/棄却判定レポート出力
├── stress_test/                # [Phase 2] 市場データ・約定履歴の改ざんストレステスト
│   ├── mutators.py             # 6種の改ざんモード（純粋関数＋シード固定で再現可能）
│   ├── runner.py               # CLI / YAML設定による一括実行・劣化比較表＋グラフ出力
│   └── configs/default.yaml    # 改ざんシナリオ定義
├── macro_feed/                 # [Phase 3] 過去＆未来マクロ・経済指標・ニュース統一基盤
│   ├── schemas.py              # MacroEvent / MacroMarketPoint / NewsItem データクラス
│   ├── store.py                # SQLite/Parquet 統一ストア（published_at 厳格管理）
│   ├── providers/              # calendar.py / market_macro.py / news_rss.py / mock.py
│   └── pipeline.py             # 過去取得・リアルタイム取得の統一ファサード
├── risk_guard/                 # [Phase 4] 2層リアルタイム逃避（Escape / Kill-Switch）
│   ├── tier1_rules.py          # 決定論的即時逃避（事前回避・サプライズ・異常検知・DD停止）
│   ├── tier2_llm.py            # 非同期LLM読解（Ollama / 外部API切替・固定JSON・失敗時PAUSE_NEW）
│   ├── guard.py                # Tier1＋Tier2統合コントローラ（アクション調停・通知）
│   └── forward_runner.py       # イベントリプレイ＆リアルタイム・ペーパートレード実行器
├── data/
│   ├── derived/cost_profile.json
│   ├── history_cache/          # 複数年OHLCVキャッシュ（.gitignore対象）
│   └── macro.db                # マクロ・指標・ニュースDB（.gitignore対象）
└── tests/
    ├── test_walk_forward.py    # Look-ahead bias アサーション含む
    ├── test_stress_test.py     # 6種改ざんモード単体検証
    ├── test_macro_feed.py      # モック・無料ソース統合テスト
    └── test_risk_guard.py      # Tier1/Tier2・タイムアウト安全側・リプレイ検証
```

---

## 3. 各フェーズの入出力スキーマと共通インターフェース

### 3.1 Phase 1: 複数年データ ＆ ウォークフォワード（`research/`）
- **OHLCV スキーマ（UTC DatetimeIndex）:** `open, high, low, close, volume`（float64）
  - 対象時間足: `1d`（10年）、`4h`（1hからリサンプルで2〜5年）、`1h`（yfinance上限約730日＋追加ソース対応）、`15m`（上限60日）。キャッシュキー: `data/history_cache/{pair}_{tf}.parquet`
- **共通インターフェース:**
  - `HistoricalDataLoader.load(pairs, timeframe, years) -> dict[str, pd.DataFrame]`
  - `CostModel.from_json(path) -> CostModel`（ペア別スプレッド・スリッページ・BEマイナス滑り確率/幅を適用）
  - `WalkForwardEngine.run(bars, strategy_factory, is_days, oos_days, step_days, cost_model) -> WFResult`
- **自動棄却基準（`AcceptanceCriteria`）:**
  - 未知期間（OOS合算）`PF >= 1.15`、`最大DD <= 15%`、`総取引数 >= 100` を1つでも満たさない場合は `status = "REJECTED"`。

### 3.2 Phase 2: 改ざんストレステスト（`stress_test/`）
- **統一シグネチャ:**
  - 市場データ系（`flash_crash_gap`, `price_noise`, `latency_delay`）: `mutate_bars(bars: dict[str, pd.DataFrame], cfg: dict, rng) -> dict[str, pd.DataFrame]`
  - コスト/約定系（`slippage_shock`, `drop_top_wins`, `monte_carlo`）: `mutate_trades(trades: pd.DataFrame, cfg: dict, rng) -> StressMetric`
- **出力:** `reports/stress_test_report.md`（通常 vs 6改ざんモードのPF・純損益・最大DD・95%/99%タイルDD・破産確率の比較表と埋め込みSVG/PNGグラフ）

### 3.3 Phase 3: マクロ・指標・ニュース統一パイプライン（`macro_feed/`）
- **統一データクラス（すべてUTCタイムスタンプ、`published_at` 必須＝未来リーク防止）:**
  - `MacroEvent(event_id, event_time, currency, title, importance, forecast, previous, actual, published_at, source)`
  - `MacroMarketPoint(ts, symbol, close, pct_change_1d)`（`^TNX`, `^VIX`, `DX-Y.NYB`, 金利差指標等）
  - `NewsItem(news_id, published_at, source, title, body, currencies)`
- **統一インターフェース:**
  - `MacroFeed.get_events(start_utc, end_utc, as_of_utc) -> list[MacroEvent]`（バックテスト時は `published_at <= as_of_utc` で未来実績値を厳格マスク）
  - `MacroFeed.get_upcoming_events(now_utc, within_minutes) -> list[MacroEvent]`
  - `MacroFeed.get_news(since_utc, as_of_utc) -> list[NewsItem]`
  - `MacroFeed.get_macro_snapshot(as_of_utc) -> dict[str, float]`
- **外部API切替:** `.env` にキー未設定時は無料ソース（`yfinance`・FRED公開CSV・中銀RSS）＋ローカルモックプロバイダで完結。

### 3.4 Phase 4: リアルタイム即時逃避 ＆ フォワードテスト（`risk_guard/`）
- **統一判定結果（`GuardDecision`）:**
  ```json
  {
    "risk_level": "LOW|MEDIUM|HIGH|CRITICAL",
    "action": "NORMAL|PAUSE_NEW|REDUCE_HALF|ESCAPE_ALL",
    "affected_currencies": ["USD", "JPY"],
    "directional_ban": ["SHORT_USDJPY"],
    "cooldown_minutes": 120,
    "reason": "...",
    "source": "tier1|tier2_llm|fallback"
  }
  ```
- **Tier 1（決定論的・同期・最優先）:**
  1. Pre-Event 事前回避（発表 X 分前に新規停止＋既存建玉の全決済/半減/SL引き上げ）
  2. Post-Event サプライズ検知（`|actual - forecast| / sigma >= k` で逆方向建玉を即時決済＋クールダウン）
  3. 市場異常サーキットブレーカー（スプレッド N 倍超 / バー値幅 ATR×M 超 / VIX 前日比 +15%超 or 25超）
  4. 日次損失上限・連敗キルスイッチ
- **Tier 2（LLM非同期読解）:**
  - プロバイダ切替（`LLM_PROVIDER=ollama|openai|gemini|mock`）、タイムアウト 10秒、JSONパース失敗・通信障害時は必ず `action="PAUSE_NEW"` の安全側へフォールバック。
- **フォワードランナー（`forward_runner.py`）:**
  - `--mode replay`: 過去OHLCV＋過去イベント＋ニュースを時刻 `as_of_utc` を進めながら疑似リアルタイム実行。
  - `--mode live-paper`: 実レート・未来カレンダー・RSS速報を監視し仮想口座で売買＋逃避ログを記録。

---

## 4. テスト方針（`pytest`）
- 既存テスト（39件）は毎回回帰実行し全件パスを維持する。
- **Look-ahead bias 自動検証（Phase 1）:** 時点 `t` の特徴量・シグナル・イベント参照結果が、`t+1` 以降のデータを改変してもビット単位で不変であることを自動アサートするテストを実装する。
- **オフライン完結:** 全テストは一時ディレクトリDBとモックプロバイダを使い、ネットワーク・外部APIキー無しで `-q` 実行可能にする。
