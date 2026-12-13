# 💹 FX Paper Trader（次世代リスク防御・検証統合ペーパートレード基盤）

**未来参照（Look-ahead bias）ゼロの複数年ウォークフォワード検証、市場データ改ざんストレステスト、マクロ・経済指標連動、および 2 層リアルタイム即時逃避（`RiskGuard`）を備えた FX 自動ペーパートレード（仮想売買）基盤です。**

2026年12月の実測コスト分析および Phase 1〜6 の厳格検証を経て、**短期売買（`SCALP`）を停止**し、厳格合格基準（OOS `PF >= 1.15` ＆ ストレス耐性全黒字）を達成した **`P6_D_is_pair_filter`（1時間足 SWING ＋ ヒゲ耐性 ＋ 方向考慮サーキットブレーカー ＋ マクロ連動 ＋ IS動的ペア選別）** を仮想口座で運用しています。

> ⚠️ **免責事項**  
> 本システムは**研究・検証・学習用のペーパートレード専用基盤**です。デフォルト実行モードは `EXECUTION_MODE="FORWARD_PAPER"` に固定されており、**実弾発注（`LIVE`）はコードレベルでハードロック**されています。実際の金融商品取引・投資助言を目的としたものではありません。

---

## 目次

1. [安全設計と主要機能](#安全設計と主要機能)
2. [採用戦略 `P6_D_is_pair_filter` と検証結果](#採用戦略-p6_d_is_pair_filter-と検証結果)
3. [ディレクトリ構成](#ディレクトリ構成)
4. [セットアップ・起動方法（Docker）](#セットアップ起動方法docker)
5. [検証・研究・フォワードコマンド](#検証研究フォワードコマンド)
6. [環境変数（`.env`）の主な設定項目](#環境変数envの主な設定項目)
7. [テスト（`pytest`）](#テストpytest)

---

## 安全設計と主要機能

| 分類 | 機能・仕様 |
|---|---|
| 🔒 **実弾発注ハードロック** | `EXECUTION_MODE` のデフォルトは `FORWARD_PAPER`。`LIVE` を指定すると `PermissionError` / `LiveExecutionLockedError` で即座に起動を拒否します。 |
| 🛡️ **Tier 1 即時逃避（LLM待ちゼロ）** | ① 重要指標前の事前回避、② 発表サプライズ検知＋方向禁止、③ **方向考慮サーキットブレーカー（`ADVERSE_ONLY`）**＋ **`SMART_ESCAPE`**（含み損/微益 `< +1.0 ATR` は即決済、伸長玉 `>= +1.0 ATR` は利益ロック継続）、④ 日次損失・連敗キルスイッチ。 |
| 🤖 **Tier 2 LLM 声明読解（Fail-Closed）** | ローカル Ollama（`qwen2.5:7b` 等）または外部 API で中銀声明・速報ニュースを固定 JSON 判定。10秒タイムアウト・JSON異常時は必ず安全側 `PAUSE_NEW` に倒れます。 |
| 🌍 **因果マクロレジーム連動** | `published_at <= t`（前営業日確定値）のみを参照し、`^VIX >= 25.0` / 前日比 `+15%` 以上で新規停止、日米金利差5日急落（`<= -0.25`）でクロス円ロングを抑制します。 |
| 🎯 **In-Sample 動的ペア選別** | 各 Fold の学習期間（180日）内のみを評価し、`PF < 1.00` かつ `取引 >= 15` のワースト最大 2 ペアを自動で除外します（OOS 情報参照ゼロ）。 |
| 📊 **ダッシュボード ＆ 定期レポート** | Streamlit ダッシュボード（`http://localhost:8501`）と OANDA 風 HTML/CSV レポート出力、GitHub Pages（`docs/`）への毎時自動公開に対応。 |

---

## 採用戦略 `P6_D_is_pair_filter` と検証結果

### なぜ `SCALP` を停止し `P6_D_is_pair_filter` を採用したか
1,118 件の実運用約定履歴を分析した結果、`SCALP`（1,063件）は短期ノイズと建値決済（BE）マイナス滑りにより **PF 0.879（-43,845円）** でコスト負けする一方、`SWING` は **PF 1.216（+10,738円）** で黒字を維持しました。  
そこで **SCALP を完全停止** し、1時間足 SWING に対して「SL 2.5 ATR 拡張＋早期 0 バッファ BE 無効化」「`ADVERSE_ONLY` サーキットブレーカー」「マクロレジーム連動」「IS 動的ペア選別」を段階統合して 2年 14 Fold ウォークフォワード（実測コスト適用）＋ 4 種改ざんストレステストを実施しました。

### 通常 2年 OOS ＆ 4種ストレス耐性 検証サマリー（Phase 6）

> **厳格合格基準:** 通常 OOS `PF >= 1.15` / `最大DD <= 15.0%` / `取引数 >= 100` **かつ** `price_noise PF >= 1.00` **かつ** `combined_worst_case PF >= 1.00`

| パターン | 取引数 | 勝率 | 通常OOS PF | 通常純損益(円) | 最大DD | `price_noise` PF | `slippage_shock` PF | `drop_top_5%` PF | `combined_worst` PF (損益) | MC DD95% / 破産率 | 判定 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `V0_baseline`（旧ベースライン） | 1,220 | 47.9% | 1.123 | +302,737 | 1.65% | 0.901 | 1.090 | 0.922 | 0.944 (-108,673円) | 2.29% / 0.0% | REJECTED |
| `P6_A_wick_only`（ヒゲ耐性のみ） | 846 | 46.8% | 1.148 | +360,260 | 1.63% | 1.057 | 1.134 | 1.006 | 1.070 (+135,146円) | 2.37% / 0.0% | REJECTED |
| `P6_B_wick_adverse_cb` | 767 | 43.5% | 1.098 | +188,863 | 1.24% | 1.056 | 1.056 | 0.960 | 1.136 (+223,120円) | 2.09% / 0.0% | REJECTED |
| `P6_C_macro_regime` | 709 | 43.0% | 1.090 | +163,648 | 1.25% | 1.058 | 1.057 | 0.954 | 1.119 (+182,686円) | 2.12% / 0.0% | REJECTED |
| **`P6_D_is_pair_filter`（採用）** | **449** | **46.5%** | **`1.294`** | **`+362,332`** | **`0.84%`** | **`1.274`** | **`1.268`** | **`1.135`** | **`1.143`** (**`+147,087円`**) | **`1.11%` / `0.0%`** | **`PASSED`** |

- Phase 5 の無方向サーキットブレーカーで発生していた `< +1.0 ATR` 強制決済（198件）は **35件（82.3% 削減）** まで激減し、上位 5% 大勝ち除外（`drop_top_5%`）でも **PF 1.135** の黒字を維持しています。

---

## ディレクトリ構成

```text
fx-paper-trader/
├── engine/src/                 # ライブペーパートレード本体（Docker常駐 `fx-engine`）
│   ├── main.py                 # メインスケジューラ（5分サイクル / --once / --dry-run）
│   ├── phase6_live_bridge.py   # `P6_D_is_pair_filter` 本番接続ブリッジ（FORWARD_PAPER固定）
│   ├── config.py / broker_sim.py / strategy.py / model.py / features.py / database.py
├── dashboard/                  # Streamlit 監視ダッシュボード（`fx-dashboard`, :8501）
├── research/                   # 複数年データ取得・厳格ウォークフォワード検証基盤
│   ├── data_loader.py          # 1d/4h/1h/15m 取得＆Parquetキャッシュ（published_at管理）
│   ├── backtester.py           # 実測コスト連動WFエンジン・自動棄却判定
│   ├── guarded_backtester.py   # RiskGuard＋ヒゲ耐性＋マクロ＋IS選別 統合WFエンジン
│   ├── macro_regime_filter.py  # 因果マクロレジームフィルター（^VIX / 日米金利差）
│   └── is_pair_selector.py     # In-Sample 完結型動的通貨ペア選別器
├── stress_test/                # 6種改ざんストレステスト（slippage_shock, drop_top_wins, monte_carlo 等）
├── macro_feed/                 # 経済指標カレンダー・VIX/金利差・中銀RSS 統一SQLiteストア
├── risk_guard/                 # Tier 1 決定論的逃避（ADVERSE_ONLY / SMART_ESCAPE）＋ Tier 2 LLM Fail-Closed
├── configs/                    # 採用戦略設定（`phase6_candidate.yaml` 等）
├── scripts/                    # 分析・検証・フォワードランナー（`run_forward.py`, `run_phase6_ablation.py` 等）
├── reports/                    # 自動生成レポート出力先（.gitignore 対象）
├── docs/                       # 設計書・引き継ぎ状態・GitHub Pages 公開用静的ファイル
└── tests/                      # pytest 単体・結合・未来参照ゼロ保証テスト（68件）
```

---

## セットアップ・起動方法（Docker）

```bash
git clone https://github.com/david-daisuke/fx-paper-trader.git
cd fx-paper-trader
cp .env.example .env
docker compose up -d --build
```

- **状態・ログ確認:** `docker compose ps` / `docker compose logs -f engine`
- **監視ダッシュボード:** <http://localhost:8501>
- **再起動・アップデート反映:** `docker compose up -d --build engine`

---

## 検証・研究・フォワードコマンド

```bash
# Phase 1: 複数年 OHLCV キャッシュ ＆ ウォークフォワード検証
python research/backtester.py

# Phase 2: 6種改ざんストレステスト ＆ 1,000回モンテカルロ
python stress_test/runner.py

# Phase 4: イベントリプレイ比較（Guard OFF vs Guard ON）
python scripts/run_forward.py --mode replay

# Phase 4: リアルタイム仮想監視（FORWARD_PAPER）
python scripts/run_forward.py --mode live-paper --cycles 1

# Phase 6: 固定パターン（V0 vs P6_A〜P6_D）アブレーション再検証
python scripts/run_phase6_ablation.py
```

---

## 環境変数（`.env`）の主な設定項目

| 変数名 | 既定値（`P6_D` 推奨） | 説明 |
|---|---|---|
| `EXECUTION_MODE` | `FORWARD_PAPER` | 実行モード。`LIVE` を設定すると安全ロックにより起動しません。 |
| `PHASE6_MODE` | `1` | `1` で `configs/phase6_candidate.yaml`（`P6_D_is_pair_filter`）を有効化。 |
| `ENABLE_SCALP` / `ENABLE_SWING` | `0` / `1` | `SCALP` を停止し、1時間足 `SWING` のみに集中させます。 |
| `YF_INTERVAL` / `YF_PERIOD` | `1h` / `730d` | 1時間足を最大 730 日分取得して IS ペア選別・学習に使用。 |
| `LLM_PROVIDER` | `mock` | Tier 2 読解プロバイダ（`ollama` / `openai` / `gemini` / `mock`）。 |

---

## テスト（`pytest`）

```bash
pytest -q
```

既存ユニットテスト（39件）に加え、Look-ahead bias ゼロ保証・6種ストレステスト・マクロ未来リーク遮断・Tier 1/Tier 2 異常系・`P6_D` 本番統合を含む **全 68 件** のテストがオフラインで検証可能です。
