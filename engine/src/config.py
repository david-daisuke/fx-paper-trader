"""通貨ペアの仕様・疑似スプレッド・スワップ定数・環境変数からの設定読み込みを管理するモジュール。

このファイルでは、システム全体で共有する「定数」や「設定値」を一元管理しています。
- どの通貨ペアを取引するか（15通貨ペア）
- 各通貨ペアのスプレッド（買値と売値の差）やスワップポイント（金利差調整額）
- 口座の初期残高・取引ロット数・レバレッジ・戦略パラメータ（環境変数 `.env` で変更可能）
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class PairSpec:
    """1つの通貨ペアに関する基本仕様を表すデータクラス（frozen=True で書き換え不可）。

    FXの通貨ペア（例: "USDJPY"）は、左側3文字を「基軸通貨 (base)」、
    右側3文字を「決済通貨 (quote)」と呼びます。
    例: USDJPY = 「1米ドル(USD) を 何円(JPY) で売買するか」を表すペア。
    """

    symbol: str          # 通貨ペア名（例: "USDJPY", "EURUSD"）
    spread_pips: float   # 疑似スプレッド（pips単位。取引コストに相当する買値と売値の差）
    swap_long: float     # 買いポジションを1万通貨・1日持ち越したときに受け取る（負なら支払う）円額
    swap_short: float    # 売りポジションを1万通貨・1日持ち越したときに受け取る（負なら支払う）円額

    @property
    def base(self) -> str:
        """基軸通貨（先頭3文字。例: "USDJPY" → "USD"）を返す。"""
        return self.symbol[:3]

    @property
    def quote(self) -> str:
        """決済通貨（後半3文字。例: "USDJPY" → "JPY"）を返す。"""
        return self.symbol[3:]

    @property
    def pip_size(self) -> float:
        """1 pip（FXの最小値動き単位の慣習値）が価格のいくつに当たるかを返す。

        - 対円ペア（XXXJPY）: 1 pip = 0.01 円（1銭）
        - それ以外（EURUSD等）: 1 pip = 0.0001 通貨単位
        """
        return 0.01 if self.quote == "JPY" else 0.0001

    @property
    def spread(self) -> float:
        """pips単位のスプレッドを実際の価格幅に変換して返す（例: USDJPY 0.2pips → 0.002円）。"""
        return self.spread_pips * self.pip_size

    @property
    def yf_ticker(self) -> str:
        """Yahoo Finance (yfinance) で為替レートを取得するためのティッカー名（例: "USDJPY=X"）。"""
        return f"{self.symbol}=X"


# 取引対象とする全15通貨ペアの定義リスト。
# スワップ値は学習・検証用の参考定数です（実際のFX業者の金利差に近づけたい場合はここを調整します）。
_PAIR_LIST = [
    # --- クロス円（決済通貨が JPY のペア: 7銘柄） ---
    PairSpec("USDJPY", 0.2, 150, -180),
    PairSpec("EURJPY", 0.5, 120, -150),
    PairSpec("GBPJPY", 1.0, 180, -210),
    PairSpec("AUDJPY", 0.6, 80, -110),
    PairSpec("NZDJPY", 1.0, 70, -100),
    PairSpec("CADJPY", 1.2, 90, -120),
    PairSpec("CHFJPY", 1.5, -30, 5),
    # --- ドルストレート（USD を含む対外貨ペア: 6銘柄） ---
    PairSpec("EURUSD", 0.3, -110, 80),
    PairSpec("GBPUSD", 0.8, -60, 30),
    PairSpec("AUDUSD", 0.5, -80, 50),
    PairSpec("NZDUSD", 1.0, -90, 60),
    PairSpec("USDCAD", 1.0, 40, -70),
    PairSpec("USDCHF", 1.2, 120, -150),
    # --- その他クロス通貨（円も米ドルも含まないペア: 2銘柄） ---
    PairSpec("EURGBP", 0.9, -50, 20),
    PairSpec("EURAUD", 1.4, -40, 10),
]

# シンボル名（"USDJPY" など）から素早く PairSpec を引ける辞書
PAIRS: dict[str, PairSpec] = {p.symbol: p for p in _PAIR_LIST}

# 相対強弱スコアの計算対象となる主要8通貨
CURRENCIES = ["USD", "EUR", "JPY", "GBP", "AUD", "NZD", "CAD", "CHF"]

# 並行運用する2種類の売買戦略名（短期の SCALP と 中期の SWING）
STRATEGIES = ("SCALP", "SWING")


def _env(name: str, default, cast=str):
    """環境変数 `name` を読み取り、`cast` で指定された型（int/float/str等）に変換して返すヘルパー関数。

    環境変数が未設定または空文字の場合は `default`（初期値）をそのまま返します。
    """
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    return cast(v)


@dataclass
class Settings:
    """アプリケーション全体の動作設定をまとめたクラス。

    テスト時は `Settings(initial_balance=...)` のように直接インスタンス化でき、
    本番起動時は `Settings.from_env()` で `.env`（環境変数）から値を読み込みます。
    """

    # --- 口座・取引サイズ設定 ---
    initial_balance: float = 17_000_000     # 初期口座残高（円）
    lot_size: float = 0.10                  # 1回の注文ロット数（0.10ロット × 10万通貨 = 1万通貨）
    lot_units: int = 100_000                # 1.0ロットあたりの通貨数（一般的なFX業者と同じ10万通貨）
    leverage: float = 25                    # 最大レバレッジ倍率（国内個人口座の上限と同じ25倍）

    # --- 価格データ取得・学習スケジュール設定 ---
    poll_interval_sec: int = 300            # メインループの実行間隔（秒。300秒 = 5分ごと）
    yf_interval: str = "5m"                 # yfinance から取得するローソク足の時間軸（5分足）
    yf_period: str = "1mo"                  # 初回起動時にさかのぼって取得する期間（約1か月分）
    retrain_interval_hours: float = 24      # 機械学習モデルを再学習する間隔（時間）
    min_train_samples: int = 2000           # LightGBM の学習に必要な最小データ行数（未満ならルールベースを使用）

    # --- エントリー・ポジション上限設定 ---
    score_threshold: float = 0.55           # SCALP で買いエントリーする上昇確率の閾値（売りは 1 - 0.55 = 0.45 以下）
    max_positions_per_strategy: int = 5     # 各戦略（SCALP / SWING）ごとに同時保有できる最大ポジション数

    # --- SCALP（短期・建値移動型）戦略パラメータ（単位はすべてエントリー時の ATR 倍率） ---
    scalp_tp_atr: float = 1.5               # 利確（Take Profit）幅 = 1.5 × ATR
    scalp_sl_atr: float = 1.0               # 損切り（Stop Loss）幅 = 1.0 × ATR
    scalp_be_trigger_atr: float = 0.7       # 含み益が 0.7 × ATR に達したら損切りラインを建値（±0）へ引き上げる
    scalp_max_hold_bars: int = 24           # 最大保有バー数（5分足 × 24本 = 2時間で時間切れ決済）

    # --- SWING（中期・トレーリング型）戦略パラメータ ---
    swing_tp_atr: float = 6.0               # 利確幅 = 6.0 × ATR
    swing_sl_atr: float = 4.0               # 初期損切り幅 = 4.0 × ATR
    swing_be_trigger_atr: float = 3.0       # 含み益が 3.0 × ATR に達したら建値移動を有効化
    swing_trail_atr: float = 3.0            # 建値移動後、最良価格から 3.0 × ATR 離れた位置に損切りを追従させる
    swing_max_hold_days: float = 5          # 最大保有日数（5日経過で時間切れ決済）

    # --- リスク管理・日次処理・ファイルパス設定 ---
    max_spread_atr_ratio: float = 0.3       # スプレッドが ATR の30%を超える（値動きに対してコストが高すぎる）時は見送る
    scalp_min_ev: float = 0.0               # SCALP でエントリーに必要な最小 |EV|（0なら無制限）
    scalp_max_spread_atr_ratio: float = 0.0 # SCALP 専用のスプレッド対ATR上限（0なら max_spread_atr_ratio を使用）
    swing_min_ev: float = 0.0               # SWING でエントリーに必要な最小 |EV|（0なら無制限）
    swing_max_spread_atr_ratio: float = 0.0 # SWING 専用のスプレッド対ATR上限（0なら max_spread_atr_ratio を使用）
    max_loss_per_trade_jpy: float = 0.0     # 1トレードあたりの想定SL損失上限(円)。超過時は1,000通貨単位で縮小（0なら無制限）
    losscut_level: float = 0.5              # 強制ロスカット基準の証拠金維持率（0.5 = 50%未満で全決済）
    swap_hour_jst: int = 7                  # 日次スワップポイントを付与する日本時間（毎朝7時）
    daily_report_hour_jst: int = 7          # 日次レポート（HTML/CSV）を自動生成する日本時間（毎朝7時）
    stale_minutes: int = 30                 # 最新バーからこの分数以上経過していたら「データ古い＝市場閉鎖扱い」にする
    db_path: str = "/app/data/fx.db"        # SQLite データベースファイルの保存先
    report_dir: str = "/app/reports"        # HTML/CSV レポートの出力先ディレクトリ
    model_path: str = ""                    # 学習済み LightGBM モデルの保存先（空なら db_path と同じフォルダの model.txt）
    allow_synthetic: bool = False           # True の場合、yfinance 取得失敗時に合成データで動作を継続する（検証用）
    pairs: dict = field(default_factory=lambda: dict(PAIRS))

    # --- Phase 6 / Phase 7 統合・実弾ロック設定（未指定時は従来互換） ---
    execution_mode: str = "FORWARD_PAPER"   # 常に仮想発注 (FORWARD_PAPER)。"LIVE" は強制エラーでハードロック
    phase6_mode: bool = False               # True のとき P6_D (1H SWING + ADVERSE_ONLY CB + マクロ + ISペア選別) で稼働
    phase6_candidate_config: str = ""       # configs/phase6_candidate.yaml のパス
    phase7_mode: bool = False               # True のとき Z2_win_session_meta_is (ロンドン初動窓 + トリプルバリア・メタML + Zスコア) で稼働
    phase7_candidate_config: str = ""       # configs/phase7_candidate.yaml のパス
    macro_db_path: str = ""                 # マクロ・経済指標・ニュース用 SQLite DB パス
    enable_scalp: bool = True               # False のとき SCALP 戦略を無効化（P6_D では False）
    enable_swing: bool = True               # SWING 戦略の有効フラグ

    @property
    def units(self) -> int:
        """1回の注文で売買する実際の通貨数（例: 0.10ロット × 100,000 = 10,000通貨）。"""
        return int(round(self.lot_size * self.lot_units))

    def __post_init__(self):
        """インスタンス生成直後に呼ばれ、実弾発注ロック検証とデフォルトパス補完を行う。"""
        mode_u = str(self.execution_mode or "FORWARD_PAPER").strip().upper()
        if mode_u == "LIVE":
            raise PermissionError(
                "実弾発注モード (LIVE) は安全ロックされています。EXECUTION_MODE=FORWARD_PAPER を使用してください。"
            )
        if mode_u not in ("FORWARD_PAPER", "REPLAY_PAPER"):
            raise ValueError(f"未対応の EXECUTION_MODE です: {mode_u}")
        self.execution_mode = mode_u
        if not self.model_path:
            self.model_path = str(Path(self.db_path).parent / "model.txt")
        if not self.macro_db_path:
            self.macro_db_path = str(Path(self.db_path).parent / "macro_live.db")

    @classmethod
    def from_env(cls) -> "Settings":
        """環境変数（`.env`）から設定値を読み込んで `Settings` インスタンスを生成する。"""
        # "1", "true", "yes", "on"（大文字小文字不問）なら True とみなす真偽値変換関数
        b = lambda s: str(s).strip().lower() in ("1", "true", "yes", "on")
        return cls(
            initial_balance=_env("INITIAL_BALANCE", 17_000_000, float),
            lot_size=_env("LOT_SIZE", 0.10, float),
            lot_units=_env("LOT_UNITS", 100_000, int),
            leverage=_env("LEVERAGE", 25, float),
            poll_interval_sec=_env("POLL_INTERVAL_SEC", 300, int),
            yf_interval=_env("YF_INTERVAL", "5m"),
            yf_period=_env("YF_PERIOD", "1mo"),
            retrain_interval_hours=_env("RETRAIN_INTERVAL_HOURS", 24, float),
            min_train_samples=_env("MIN_TRAIN_SAMPLES", 2000, int),
            score_threshold=_env("SCORE_THRESHOLD", 0.55, float),
            max_positions_per_strategy=_env("MAX_POSITIONS_PER_STRATEGY", 5, int),
            scalp_tp_atr=_env("SCALP_TP_ATR", 1.5, float),
            scalp_sl_atr=_env("SCALP_SL_ATR", 1.0, float),
            scalp_be_trigger_atr=_env("SCALP_BE_TRIGGER_ATR", 0.7, float),
            scalp_max_hold_bars=_env("SCALP_MAX_HOLD_BARS", 24, int),
            swing_tp_atr=_env("SWING_TP_ATR", 6.0, float),
            swing_sl_atr=_env("SWING_SL_ATR", 4.0, float),
            swing_be_trigger_atr=_env("SWING_BE_TRIGGER_ATR", 3.0, float),
            swing_trail_atr=_env("SWING_TRAIL_ATR", 3.0, float),
            swing_max_hold_days=_env("SWING_MAX_HOLD_DAYS", 5, float),
            max_spread_atr_ratio=_env("MAX_SPREAD_ATR_RATIO", 0.3, float),
            scalp_min_ev=_env("SCALP_MIN_EV", 0.0, float),
            scalp_max_spread_atr_ratio=_env("SCALP_MAX_SPREAD_ATR_RATIO", 0.0, float),
            swing_min_ev=_env("SWING_MIN_EV", 0.0, float),
            swing_max_spread_atr_ratio=_env("SWING_MAX_SPREAD_ATR_RATIO", 0.0, float),
            max_loss_per_trade_jpy=_env("MAX_LOSS_PER_TRADE_JPY", 0.0, float),
            losscut_level=_env("LOSSCUT_LEVEL", 0.5, float),
            swap_hour_jst=_env("SWAP_HOUR_JST", 7, int),
            daily_report_hour_jst=_env("DAILY_REPORT_HOUR_JST", 7, int),
            stale_minutes=_env("STALE_MINUTES", 30, int),
            db_path=_env("DB_PATH", "/app/data/fx.db"),
            report_dir=_env("REPORT_DIR", "/app/reports"),
            model_path=_env("MODEL_PATH", ""),
            allow_synthetic=b(_env("ALLOW_SYNTHETIC", "0")),
            execution_mode=_env("EXECUTION_MODE", "FORWARD_PAPER"),
            phase6_mode=b(_env("PHASE6_MODE", "0")),
            phase6_candidate_config=_env("PHASE6_CANDIDATE_CONFIG", ""),
            phase7_mode=b(_env("PHASE7_MODE", "0")),
            phase7_candidate_config=_env("PHASE7_CANDIDATE_CONFIG", ""),
            macro_db_path=_env("MACRO_DB_PATH", ""),
            enable_scalp=b(_env("ENABLE_SCALP", "1")),
            enable_swing=b(_env("ENABLE_SWING", "1")),
        )


def quote_to_jpy(quote: str, rates: dict[str, float]) -> float:
    """決済通貨（quote）1単位が「何円」に相当するかの換算レートを返す。

    例えば EURUSD を取引したときの損益は「米ドル（USD）」で発生するため、
    日本円口座の損益や必要証拠金を計算するには USDJPY のレートを掛けて円換算する必要があります。
    - 決済通貨が JPY（例: USDJPY, EURJPY）なら換算不要なので 1.0 を返す。
    - 決済通貨が外貨（例: USD, GBP, AUD, CAD, CHF）なら `XXXJPY`（または逆数 `JPYXXX`）の仲値を使う。
    """
    if quote == "JPY":
        return 1.0
    key = f"{quote}JPY"
    if key in rates and rates[key] > 0:
        return rates[key]
    inv = f"JPY{quote}"
    if inv in rates and rates[inv] > 0:
        return 1.0 / rates[inv]
    raise KeyError(f"円換算レートがありません: {quote}")
