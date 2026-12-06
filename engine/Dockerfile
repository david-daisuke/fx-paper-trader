FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TZ=Asia/Tokyo
# lightgbm は OpenMP ランタイム (libgomp1) が必要
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/src
COPY engine/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
COPY engine/src/ /app/src/

RUN mkdir -p /app/data /app/reports
VOLUME ["/app/data", "/app/reports"]

# heartbeat が POLL_INTERVAL_SEC×3 以内に更新されていれば healthy
HEALTHCHECK --interval=60s --timeout=10s --start-period=600s --retries=3 CMD python -c "\
import os,sqlite3,datetime as d;\
c=sqlite3.connect(os.environ.get('DB_PATH','/app/data/fx.db'));\
v=c.execute(\"select value from state where key='heartbeat'\").fetchone()[0];\
age=(d.datetime.now(d.timezone.utc)-d.datetime.fromisoformat(v)).total_seconds();\
exit(0 if age < 3*int(os.environ.get('POLL_INTERVAL_SEC','300'))+120 else 1)"

CMD ["python", "main.py"]
