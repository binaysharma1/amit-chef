# Dockerfile for Amit Chef FastAPI backend
FROM python:3.12-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpq-dev \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY main.py .
COPY query_layer.py .
COPY ingest_pgvector.py .
COPY RAG_STRATEGY.md ./
COPY datasets ./datasets
COPY static ./static
COPY docker/entrypoint.sh ./docker/entrypoint.sh
RUN chmod +x docker/entrypoint.sh

# Expose FastAPI port
EXPOSE 8000

# Environment variables (override at runtime via docker-compose / .env)
ENV PG_HOST=postgres
ENV PG_PORT=5432
ENV PG_USER=amitchef
ENV PG_DB=amit_chef
ENV OLLAMA_HOST=ollama
ENV OLLAMA_PORT=11434
ENV OLLAMA_MODEL=embeddinggemma:latest
ENV GROQ_API_KEY=""
ENV CHEF_MODEL=openai/gpt-oss-120b
ENV ROUTER_MODEL=openai/gpt-oss-20b
ENV CHEF_TEMPERATURE=0.35

# Start via entrypoint (waits for services, runs ingest, then starts FastAPI)
ENTRYPOINT ["sh", "docker/entrypoint.sh"]
