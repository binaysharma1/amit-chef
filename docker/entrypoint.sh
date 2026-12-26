#!/bin/sh
# Entrypoint for the Amit Chef app container.
# Waits for Postgres + Ollama, runs the idempotent ingest, then starts FastAPI.

set -e

: "${PG_PASSWORD:?PG_PASSWORD must be set}"
: "${APP_USERNAME:?APP_USERNAME must be set}"
: "${APP_PASSWORD:?APP_PASSWORD must be set}"
: "${GROQ_API_KEY:?GROQ_API_KEY must be set}"
case "$PG_PASSWORD:$APP_PASSWORD:$GROQ_API_KEY" in
  *replace_*)
    echo "[entrypoint] Replace placeholder credentials and API key in .env."
    exit 1
    ;;
esac

echo "[entrypoint] Waiting for PostgreSQL at ${PG_HOST:-postgres}:${PG_PORT:-5432}..."
until python3 -c "import psycopg2; psycopg2.connect(host='${PG_HOST:-postgres}', port=${PG_PORT:-5432}, user='${PG_USER:-amitchef}', password='${PG_PASSWORD}', dbname='${PG_DB:-amit_chef}')" 2>/dev/null; do
  sleep 2
done
echo "[entrypoint] PostgreSQL is ready."

echo "[entrypoint] Waiting for Ollama at ${OLLAMA_HOST:-ollama}:${OLLAMA_PORT:-11434}..."
until curl -sf "http://${OLLAMA_HOST:-ollama}:${OLLAMA_PORT:-11434}/api/tags" > /dev/null 2>&1; do
  sleep 2
done
echo "[entrypoint] Ollama is ready."

echo "[entrypoint] Running idempotent ingest (loads embeddings into pgvector)..."
python3 ingest_pgvector.py

echo "[entrypoint] Starting FastAPI on 0.0.0.0:8000..."
exec python3 -u main.py
