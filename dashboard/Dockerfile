# リアルタイム監視ダッシュボード（dashboard）用コンテナイメージ定義
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TZ=Asia/Tokyo
# ヘルスチェック用の curl とタイムゾーンデータを導入
RUN apt-get update && apt-get install -y --no-install-recommends tzdata curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/dashboard
COPY dashboard/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# 口座集計やレポート生成のコードをエンジン側と共通利用するためコピーして PYTHONPATH を通す
COPY engine/src/ /app/src/
COPY dashboard/app.py /app/dashboard/app.py
ENV PYTHONPATH=/app/src

EXPOSE 8501
# Streamlit 組み込みのヘルスチェック用エンドポイントを使って稼働状態を監視
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD curl -fs http://localhost:8501/_stcore/health || exit 1

# 外部（ホストブラウザ）から接続できるよう 0.0.0.0:8501 でヘッドレス起動
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
