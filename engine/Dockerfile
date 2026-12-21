# 自動売買エンジン（engine）用コンテナイメージ定義
FROM python:3.12-slim

# .pyc ファイルを作らない / print やログをバッファリングせず即時出力 / タイムゾーンを日本時間・モジュール検索パスを設定
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TZ=Asia/Tokyo PYTHONPATH=/app:/app/src

# LightGBM の並列計算に必要な OpenMP ランタイム (libgomp1) とタイムゾーンデータ (tzdata) を導入
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/src
# 依存ライブラリを先にインストール（コード変更時の Docker キャッシュを効かせてビルドを高速化するため）
COPY engine/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY configs/ /app/configs/
COPY research/ /app/research/
COPY macro_feed/ /app/macro_feed/
COPY risk_guard/ /app/risk_guard/
COPY engine/src/ /app/src/

# 永続データ（SQLite DB・モデル）とレポート出力用のディレクトリを用意
RUN mkdir -p /app/data /app/reports
VOLUME ["/app/data", "/app/reports"]

# ヘルスチェック: DB 内の heartbeat（最終サイクル完了時刻）が「実行間隔×3 + 120秒」以内なら正常稼働と判定
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 CMD ["python", "healthcheck.py"]

# コンテナ起動時にメインの常駐ループを開始
CMD ["python", "main.py"]
