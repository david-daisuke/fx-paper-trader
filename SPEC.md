# SPEC — 15通貨ペア自動FXペーパートレード＆自動レポートシステム

## 1. システム概要

| 項目 | 内容 |
|---|---|
| 目的 | 実資金を使わずに15通貨ペアを自動売買し、その成績をOANDA取引報告書風のレポートで自動出力する |
| 価格ソース | yfinance（`USDJPY=X` 形式、5分足）。取得できないときは `ALLOW_SYNTHETIC=1` の場合に限り合成データを使う |
| 口座 | 円建て仮想口座。初期残高 `INITIAL_BALANCE`（既定 17,000,000円）、レバレッジ `LEVERAGE`（既定25倍） |
| 取引単位 | `LOT_SIZE`（既定0.10ロット）× `LOT_UNITS`（1ロット=100,000通貨）＝ 10,000通貨/回 |
| 実行形態 | `docker compose` で `engine`（売買・レポート）と `dashboard`（Streamlit :8501）の2コンテナを起動 |
| 永続化 | SQLite（WALモード）`./data/fx.db`。再起動時は口座・建玉・スワップ付与日・モデルをDBから復元する |

### 対象通貨ペア（15）と通貨（8）
- 円クロス: USDJPY, EURJPY, GBPJPY, AUDJPY, NZDJPY, CADJPY, CHFJPY
- ドルストレート: EURUSD, GBPUSD, AUDUSD, NZDUSD, USDCAD, USDCHF
- その他クロス: EURGBP, EURAUD
- 通貨: USD, EUR, JPY, GBP, AUD, NZD, CAD, CHF

## 2. コンポーネント

| モジュール | 役割 |
|---|---|
| `config.py` | 環境変数の読み込み、通貨ペア定義（pipサイズ・疑似スプレッド・スワップ定数） |
| `database.py` | SQLiteの初期化（WAL）、`transaction()` コンテキスト、state KV |
| `market_data.py` | yfinanceからの取得、スパイク除去、市場クローズ判定、合成データ生成 |
| `features.py` | 8通貨の相対強弱、ATR(14)、ボラティリティ、モデルに渡す特徴量 |
| `model.py` | LightGBMで方向確率と期待値スコアを計算。初回学習のあとは定期的に再学習し、データ不足時はルールベースで代替 |
| `broker_sim.py` | 証拠金・スプレッド・約定・SL/TP・スワップ・ロスカットの処理 |
| `strategy.py` | SCALP / SWING の2戦略によるエントリー、建値移動、トレーリング、時間切れ決済 |
| `report_generator.py` | HTML/CSVレポートの生成（CLIからも実行可） |
| `main.py` | スケジューラ、状態復元、`--once` / `--dry-run` |
| `dashboard/app.py` | 建玉、資産推移、ペア別成績、レポート即時生成・ダウンロード |

## 3. SQLiteスキーマ

```sql
PRAGMA journal_mode=WAL;

CREATE TABLE prices (
  pair TEXT NOT NULL, ts TEXT NOT NULL,          -- ts: UTC ISO8601 (バー開始時刻)
  open REAL NOT NULL, high REAL NOT NULL, low REAL NOT NULL, close REAL NOT NULL,
  PRIMARY KEY (pair, ts));

CREATE TABLE account (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  initial_balance REAL NOT NULL,
  balance REAL NOT NULL,                         -- 確定残高 (実現損益+実現スワップ込み)
  updated_at TEXT NOT NULL);

CREATE TABLE positions (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  pair TEXT NOT NULL, strategy TEXT NOT NULL,    -- SCALP / SWING
  side TEXT NOT NULL,                            -- BUY / SELL
  units INTEGER NOT NULL,
  entry_price REAL NOT NULL, entry_time TEXT NOT NULL,
  sl REAL NOT NULL, tp REAL NOT NULL, initial_sl REAL NOT NULL,
  atr_at_entry REAL NOT NULL,
  be_moved INTEGER NOT NULL DEFAULT 0,           -- 建値移動済みフラグ
  swap_jpy REAL NOT NULL DEFAULT 0,              -- 未実現(累積)スワップ
  margin_jpy REAL NOT NULL,
  score REAL, status TEXT NOT NULL DEFAULT 'OPEN',  -- OPEN / CLOSED
  exit_price REAL, exit_time TEXT, exit_reason TEXT, -- TP/SL/BE/TRAIL/TIME/LOSSCUT/MANUAL
  pips REAL, realized_pl_jpy REAL,               -- 為替差損益(円)。スワップは swap_jpy に別計上
  last_bar_ts TEXT);                              -- 判定済み最終バー

CREATE TABLE equity_history (
  ts TEXT PRIMARY KEY, balance REAL, unrealized_jpy REAL, equity REAL,
  margin_used REAL, margin_level REAL, open_positions INTEGER);

CREATE TABLE signals (
  ts TEXT NOT NULL, pair TEXT NOT NULL, prob_up REAL, expected_value REAL,
  strength_diff REAL, atr REAL, source TEXT,     -- lgbm / rule
  PRIMARY KEY (ts, pair));

CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT);
-- 主なキー: last_swap_date, last_train_at, last_daily_report_date, heartbeat, model_source
```

## 4. 市場データ

- 取得: `yf.download([...], period=YF_PERIOD, interval=YF_INTERVAL, group_by="ticker", auto_adjust=False, threads=False)`。yfinance内部のtzキャッシュ(SQLite)がロック競合するため逐次取得とし、欠落したペアは最大2回まで再試行する。起動時は `YF_PERIOD`（1mo）、2回目以降は `5d` を取得して `INSERT OR REPLACE` で反映する。
- 異常値フィルタ（`clean_bars`）
  1. NaN を含むバーや価格が0以下のバーは捨てる。high/low は `high=max(o,h,l,c)`、`low=min(o,h,l,c)` に補正する。
  2. `r_t = ln(C_t / C_{t-1})` について、直近50本のrolling MAD（中央絶対偏差）から `σ̂ = 1.4826·MAD` を求める。`|r_t| > max(10·σ̂, 0.5%)` を満たし、かつ次のバーで逆方向に半分以上戻る（または `|r_t| > 3%`）バーをスパイクとして捨てる。スパイク直後の「戻り」バーは残す。
- 市場クローズ判定（`is_market_closed`）: ニューヨーク時間の金曜17:00から日曜17:00まではクローズとみなす（`zoneinfo` でDSTに追随）。さらに、最新バーが現在時刻より `STALE_MINUTES`（30分）以上古い場合も実質クローズとして新規エントリーしない。

## 5. 特徴量・スコアリング数式

`C_{p,t}` はペア p の終値。L本のログリターンを `R^L_{p,t} = ln(C_{p,t}/C_{p,t-L})` とする。

### 5.1 8通貨相対強弱
通貨 c を含むペアの集合を P(c) とし、c が基軸なら +1、決済通貨なら −1 の符号 `s_{c,p}` を付ける。

```
S^L_{c,t} = (1/|P(c)|) · Σ_{p∈P(c)} s_{c,p} · R^L_{p,t}
```
ペア B/Q の強弱差は `D^L_{p,t} = S^L_{B,t} − S^L_{Q,t}`。L ∈ {12（1時間）, 48（4時間）} を使う。
例: 円だけが一律に1%下落した場合、S_JPY = −ln(1.01) となり、他の通貨はすべて正になる。

### 5.2 ATR(14)（Wilder平滑）
```
TR_t  = max(H_t − L_t, |H_t − C_{t−1}|, |L_t − C_{t−1}|)
ATR_t = ATR_{t−1} + (TR_t − ATR_{t−1}) / 14     (初期値は最初の14本のTR単純平均)
```
### 5.3 ボラティリティ
`vol20_t = std(r_{t−19..t})`（1本あたりのログリターン標準偏差）、`atr_pct = ATR/C`。

### 5.4 モデル入力特徴量
`ret_1, ret_3, ret_12, ret_48, str_diff_12, str_diff_48, str_base_12, str_quote_12, atr_pct, vol20, z_sma20 = (C − SMA20)/ATR, rsi14, hour_sin, hour_cos`

### 5.5 LightGBMスコア
- ラベル: `y = 1[ C_{t+H} > C_t ]`（H = 12本 = 1時間先）。全ペアを1つのモデルにまとめて学習する（特徴量はペアに依存しない正規化値のみ）。
- 学習: 時系列順に末尾20%を検証用に残し、AUCを記録する。サンプル数が `MIN_TRAIN_SAMPLES`（2000）未満の場合や lightgbm が使えない場合は、ルールベースで代替する。
- 再学習: `RETRAIN_INTERVAL_HOURS` ごとに行う。モデルは `data/model.txt` に保存し、再起動時に読み込む。
- ルールベースの代替: `p_up = σ(k · D^{12}/ (ATR_pct·√12 + ε))`、k = 1.5（σ はシグモイド）。
- 期待値スコア: 確率の偏りに、強弱差の大きさと向きの一致度を掛け合わせる。
  ```
  z    = D^{12} / (atr_pct·√12 + ε)
  EV   = (2·p_up − 1) · (1 + 0.5·min(|z|, 2)) · agree
  agree = 1   (sign(D^{12}) が (2p_up−1) の符号と一致)
        = 0.5 (不一致)
  ```
  EV > 0 は買い優位、EV < 0 は売り優位を表す。候補の優先順位には |EV| を使う。

## 6. 2戦略ロジック

共通ルール:
- 1ペアにつき1戦略1建玉まで。戦略ごとの同時建玉数の上限は `MAX_POSITIONS_PER_STRATEGY`。
- 市場クローズ中、データが古いとき、スプレッドがATRの30%を超えるときは新規エントリーしない。
- 方向は `p_up ≥ θ` なら BUY、`p_up ≤ 1−θ` なら SELL。候補は |EV| の大きい順に処理する。
- SL/TP はエントリー時点のATR（価格単位）`A` を基準に置く。

| 項目 | SCALP（短期ブレイクイーブン型） | SWING（ワイドS/Lスイング型） |
|---|---|---|
| エントリー閾値 θ | `SCORE_THRESHOLD`（0.55） | `SCORE_THRESHOLD + 0.05`、かつ `D^{48}` の符号が方向と一致 |
| TP | entry ± `SCALP_TP_ATR`·A（1.5A） | entry ± `SWING_TP_ATR`·A（6A） |
| SL | entry ∓ `SCALP_SL_ATR`·A（1.0A） | entry ∓ `SWING_SL_ATR`·A（4A） |
| 建値移動 | 含み益（決済側価格基準）が `SCALP_BE_TRIGGER_ATR`·A（0.7A）に達したら、SLを約定価格（スプレッド込み＝実質建値）へ移す。移動は次のバーから有効 | 含み益が 3A に達したら建値へ移す |
| トレーリング | なし | 建値移動のあとは `SL = max(SL, 最良価格 − 3A)` で追従（SELLの場合は逆向き） |
| 時間切れ | 保有が `SCALP_MAX_HOLD_BARS`（24本＝2時間）を超えたら成行決済 | 保有が `SWING_MAX_HOLD_DAYS`（5日）を超えたら成行決済 |

決済理由: `TP` / `SL` / `BE`（建値移動後のSLにかかった） / `TRAIL`（トレール後のSLにかかった） / `TIME` / `LOSSCUT`

## 7. 約定・円換算・スワップ仕様

### 7.1 疑似スプレッド
`config.PAIRS[p].spread_pips`（例: USDJPY 0.2pips、EURUSD 0.3pips、EURAUD 1.4pips）を使う。
`bid = mid − spread/2`、`ask = mid + spread/2`、`spread = spread_pips × pip_size`（JPYを含むペアは pip=0.01、それ以外は0.0001）。
- BUY は ask で建てて bid で決済する。SELL は bid で建てて ask で決済する。

### 7.2 約定判定（各5分足OHLC）
- BUY: 判定には bid 系列（mid − s/2）を使う。`bid_open ≤ SL` ならギャップとして bid_open で約定する。そうでなく `bid_low ≤ SL` なら SL で約定する。`bid_high ≥ TP` なら TP で約定する。SLとTPが同じバーで両方成立したときは SL を優先する（保守的）。
- SELL: 判定には ask 系列を使い、向きを逆にして同じように判定する。
- 判定は建玉の `last_bar_ts` より新しいバーだけを古い順に行う。こうすることで再起動しても二重判定しない。

### 7.3 円換算
```
損益(決済通貨) = (exit − entry) × units × dir        (dir: BUY=+1, SELL=−1)
円換算損益     = 損益(決済通貨) × Q2JPY
Q2JPY = 1 (決済通貨=JPY) / mid(QJPY) (例: EURUSD→USDJPY, EURGBP→GBPJPY, EURAUD→AUDJPY, USDCAD→CADJPY, USDCHF→CHFJPY)
pips           = (exit − entry) × dir / pip_size
必要証拠金(円) = units × mid × Q2JPY / LEVERAGE
```
### 7.4 スワップ
- `config.PAIRS[p].swap_long/swap_short` は1万通貨・1日あたりの円額（参考値の定数で、ペアごとに正負がある）。
- 付与は JST の `SWAP_HOUR_JST`（7時）に行う。対象は火〜土曜で、木曜は3日分（水曜NYクローズ時に週末分をまとめて付与する慣行に合わせる）、日・月は付与しない。
- `state.last_swap_date` で1日1回だけ付与する（冪等）。付与時刻より前に建てた建玉だけが対象。
- スワップは建玉の `swap_jpy` に積み上げ、有効証拠金に含める。決済時に残高へ反映し、取引報告書には「スワップ損益」として別の列で出す。

### 7.5 口座指標
```
評価損益   = Σ open (為替評価損益(円, 決済側価格) + swap_jpy)
有効証拠金 = 残高 + 評価損益
必要証拠金 = Σ margin_jpy
証拠金維持率 = 有効証拠金 / 必要証拠金
```
新規の建玉は、`有効証拠金 − (必要証拠金 + 新規必要証拠金) ≥ 0` を満たさなければ拒否する。
証拠金維持率が `LOSSCUT_LEVEL`（50%）を下回ったら、全建玉を成行でロスカットする。

## 8. レポート出力仕様

- 出力先: `./reports/`
  - `report_YYYYMMDD_HHMM.html`: OANDA取引報告書風（A4横を想定した表形式）
  - `trades_YYYYMMDD_HHMM.csv`: 約定履歴（UTF-8 BOM付き、Excel互換）
  - `positions_YYYYMMDD_HHMM.csv`: 建玉明細
  - `latest.html` / `latest_trades.csv`: 最新版のコピー
- 生成タイミング: 毎日 `DAILY_REPORT_HOUR_JST`（7時、スワップ付与の後）、ダッシュボードのボタン、`python main.py --dry-run`、`python report_generator.py`
- HTMLの構成
  1. ヘッダ: 「取引報告書 兼 残高報告書（ペーパートレード）」、口座番号（仮想）、作成日時(JST)、対象期間
  2. 口座状況: 期首残高、現在残高、実現損益、スワップ損益、評価損益、有効証拠金、必要証拠金、証拠金維持率、総損益率
  3. 成績サマリ: 取引回数、勝率、プロフィットファクター、平均損益、最大ドローダウン
  4. 資産推移（インラインSVG、単一系列）
  5. 戦略別成績・通貨ペア別成績
  6. 約定履歴（決済済み）: 約定日時、取引番号、通貨ペア、戦略、売買、数量、新規約定価格、決済約定価格、pips、売買損益、スワップ損益、合計損益、決済理由
  7. 建玉明細（未決済）: 新規約定日時、通貨ペア、売買、数量、約定価格、現在値、SL、TP、評価損益、未実現スワップ、必要証拠金
- 時刻はすべて JST（`TZ=Asia/Tokyo`）で表示する。DBにはUTCで保存する。
