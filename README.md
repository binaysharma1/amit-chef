# Amit Chef — Nepali + Indian AI Chef RAG

A bilingual (Nepali / English) AI chef built with **RAG + pgvector + Groq**. It knows ~5,300 Nepali and Indian dishes, warns you about common cooking mistakes ("what goes bad"), and explains cross-cuisine differences (e.g. Dal Bhat vs Dal Chawal, Sel Roti vs Jalebi).

Ask in **English**, **Devanagari Nepali** (के बनाउन मिल्छ?), or **Romanized Nepali** (k banauna milcha?).

---

## 📖 Table of Contents

1. [Features](#features)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [Quick Start with Docker (Recommended)](#quick-start-with-docker-recommended)
5. [Manual Setup (without Docker)](#manual-setup-without-docker)
6. [Configuration (.env)](#configuration-env)
7. 🍽️ [Using the Chef](#using-the-chef)
8. [API Endpoints](#api-endpoints)
9. [Data Preparation](#data-preparation)
10. [Troubleshooting](#troubleshooting)
11. [License](#license)

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **5,300+ recipes** | 4,797 Indian + 508 Nepali dishes, all vector-embedded |
| **Multilingual** | English, Devanagari Nepali, Romanized Nepali |
| **Balanced retrieval** | Generic queries return 2 Nepali + 2 Indian dishes (fixes 13.7:1 Indian:Nepali imbalance) |
| **Ingredient synonym matching** | हल्दी / besar / haldi / turmeric all match the same dishes |
| **Pantry Mode** | Suggest Nepali/Indian recipes by available ingredients, meal type, and pantry match |
| **"What goes bad" rules** | 50 hand-checked culinary cautions (curd curdling, methi burn, jimbu overpowering, salt-too-early, etc.) |
| **Cuisine comparisons** | 30 Nepali-vs-Indian pairs (Dal Bhat vs Dal Chawal, Sel Roti vs Jalebi, Gundruk ko Jhol vs Sambar, etc.) |
| **Multi-turn chat** | Session-based conversation history in PostgreSQL |
| **Docker-ready** | One-command `docker compose up` |

---

## 🏗️ Architecture

```
┌─────────────────┐      ┌──────────────────┐      ┌─────────────────┐
│   User (Browser)│─────▶│   FastAPI (8000) │─────▶│   Groq API      │
│  (HTML Chat UI) │      │   (main.py)      │      │  gpt-oss-120b   │
└─────────────────┘      └──────────────────┘      └─────────────────┘
                               │
                               │ embeds / retrieves
                               ▼
                    ┌──────────────────────┐
                    │   Ollama (11434)     │
                    │ embeddinggemma:latest│
                    └──────────────────────┘
                               │
                    ┌──────────────────────┐
                    │ PostgreSQL + pgvector│
                    │   (port 5433)        │
                    │ recipes + chef_notes │
                    └──────────────────────┘
```

---

## 📁 Project Structure

```
amit-chef/
├── .env.example                  # Copy to .env and add your GROQ_API_KEY
├ .gitignore                      # Protects secrets, logs, caches
├── Dockerfile                    # FastAPI app container
├── docker-compose.yml            # Postgres + Ollama + App
├── docker/entrypoint.sh          # Waits for services, runs ingest, starts app
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── main.py                       # FastAPI backend + chat UI
├── query_layer.py                # Groq RAG logic + conditional retrieval
├── build_prepared_dataset.py     # Builds normalized_recipes.jsonl from CSVs
├── ingest_pgvector.py            # Loads embeddings into PostgreSQL
├── datasets/
│   ├── IndianFoodDatasetCSV.csv  # Raw: 6,871 Indian recipes
│   ├── nepali_food_500_dishes.csv # Raw: 500 Nepali dishes
│   ├── ingredient_synonyms.json  # 195-entry synonym dictionary (1,012 variants)
│   └── prepared/
│       ├── normalized_recipes.jsonl   # 7,371 unified records (5,305 Nepali+Indian)
│       ├── build_stats.json           # Build quality report
│       ├── schema.sql                 # Postgres + pgvector DDL
│       ├── what_goes_bad_rules.json   # 50 culinary cautions
│       └── nepali_indian_comparison_pairs.json  # 30 cross-cuisine pairs
├── static/
│   └── index.html                # ChatGPT-style single-page chat UI
├── RAG_STRATEGY.md               # Retrieval strategy & prompt design
├── qa_demo.py                    # Verification script
└── analyze_datasets.py / deep_dive.py  # Data analysis scripts
```

---

## 🚀 Quick Start with Docker (Recommended)

### Prerequisites
- [Docker](https://docs.docker.com/get-docker/) and [Docker Compose](https://docs.docker.com/compose/install/)
- An NVIDIA GPU is **optional** — Ollama will run on CPU if no GPU is present (slower embeddings)

### Step 1: Clone the repository

```bash
git clone <your-repo-url>
cd amit-chef
```

### Step 2: Configure environment

```bash
test -f .env || cp .env.example .env
chmod 600 .env
```

Edit `.env` (preserve any existing secrets), set both app/database passwords to long random values, and add your Groq API key (get a free one at [https://console.groq.com/](https://console.groq.com/)):

```ini
GROQ_API_KEY=gsk_your_actual_key_here
APP_USERNAME=amitchef
APP_PASSWORD=your_long_random_app_password
PG_PASSWORD=your_long_random_database_password
```

The UI and chat API use shared HTTP Basic credentials. The Postgres, Ollama, and app ports are bound to localhost by default. If you expose the app beyond localhost, put it behind HTTPS.

Recipe-name queries use semantic retrieval; ingredient overlap filtering is only applied to recognized ingredient terms.

### Step 3: Start everything

```bash
docker compose up --build
```

This starts:
1. **postgres** (pgvector), bound to localhost port 5433
2. **ollama**, bound to localhost port 11434 (pulls `embeddinggemma:latest` automatically)
3. **app** (FastAPI), bound to localhost port 8000 — runs or resumes ingestion as needed

### Step 4: Open the chat UI

Open your browser to:

```
http://localhost:8000/
```

Start chatting! Try:
- `"what can I make with potato, tomato, onion?"`
- `"k banauna milcha?"` (Romanized Nepali)
- `"के बनाउन मिल्छ?"` (Devanagari Nepali)
- `"difference between dal bhat and dal chawal"`

### Step 4b: Stop

```bash
docker compose down
```

---

## 🛠️ Manual Setup (without Docker)

### Prerequisites
- Python 3.10+
- PostgreSQL 14+ with the `pgvector` extension installed and running
- Ollama running locally (`ollama serve`) with `embeddinggemma:latest` pulled
- A Groq API key

### Step 1: Install Python dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Configure environment

```bash
test -f .env || cp .env.example .env
chmod 600 .env
# Set GROQ_API_KEY, APP_USERNAME, APP_PASSWORD, and PG_PASSWORD in .env
```

### Step 3: Prepare the dataset

If `datasets/prepared/normalized_recipes.jsonl` doesn't exist yet:

```bash
python build_prepared_dataset.py
```

### Step 4: Load data into PostgreSQL

```bash
# Create schema
psql -h localhost -p 5433 -U amitchef -d amit_chef -f datasets/prepared/schema.sql

# Ingest (embeds ~5,300 recipes via Ollama — takes a few minutes on CPU)
python ingest_pgvector.py
```

### Step 5: Start the app

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/`.

---

## ⚙️ Configuration (.env)

| Variable | Default | Description |
|----------|---------|-------------|
| `GROQ_API_KEY` | *(required)* | Your Groq API key |
| `APP_USERNAME` | *(required)* | Shared username for the UI and chat API |
| `APP_PASSWORD` | *(required; replace template value)* | Shared password for the UI and chat API |
| `CHEF_MODEL` | `openai/gpt-oss-120b` | Groq model for chef responses |
| `ROUTER_MODEL` | `openai/gpt-oss-20b` | Groq model for query routing/extraction |
| `CHEF_TEMPERATURE` | `0.35` | Chef creativity (lower = more grounded) |
| `PG_HOST` | `localhost` | Postgres host (`postgres` in Docker) |
| `PG_PORT` | `5433` | Postgres port |
| `PG_USER` | `amitchef` | Postgres user |
| `PG_PASSWORD` | *(required; replace template value)* | Postgres password |
| `PG_DB` | `amit_chef` | Postgres database name |
| `OLLAMA_HOST` | `localhost` | Ollama host (`ollama` in Docker) |
| `OLLAMA_PORT` | `11434` | Ollama port |
| `OLLAMA_MODEL` | `embeddinggemma:latest` | Embedding model name |

> ⚠️ **Security:** `.env` contains your API key and passwords. It is listed in `.gitignore` — never commit it, and keep its permissions restricted (`chmod 600 .env`).

---

## 🍽️ Using the Chef

### Example queries

| What you want | Try typing |
|---------------|------------|
| Recipe from ingredients | `"what can I make with potato, tomato, onion?"` |
| Nepali (Romanized) | `"k banauna milcha?"` |
| Nepali (Devanagari) | `"के बनाउन मिल्छ?"` |
| Specific dish | `"biryani"`, `"momo"`, `"gundruk ko jhol"` |
| Cuisine comparison | `"difference between dal bhat and dal chawal"` |
| Cooking caution | `"cumin burning bitter"` |

### Balanced retrieval logic

- **Generic / ingredient-only queries** → returns 2 Nepali + 2 Indian dishes (fixes the 13.7:1 Indian:Nepali imbalance)
- **Cuisine-cued queries** ("momo", "biryani", "thakali") → returns top 4 from the matching cuisine
- **Comparison queries** ("dal bhat vs dal chawal") → returns 2 chef_notes comparisons + 1 Nepali + 1 Indian recipe

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Chat UI (HTML) |
| `POST` | `/chat` | Send a message: `{ "message": "...", "session_id": "..." }` |
| `POST` | `/pantry/suggest` | Find Nepali/Indian recipes from pantry ingredients and meal type |
| `GET` | `/chat/{session_id}` | Get conversation history for a session |
| `DELETE` | `/chat/{session_id}` | Delete a session |
| `GET` | `/sessions` | List recent sessions |
| `GET` | `/health` | Health check |

Pantry Mode accepts `ingredients`, `meal_type` (`any`, `breakfast`, `lunch`, `dinner`, `snack`, or `dessert`), and `use_only`. It returns recipes ranked by pantry overlap, with matched and missing ingredients.

### Example: Send a message

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "what can I make with potato, tomato, onion?", "session_id": "my-session"}'
```

---

## 📊 Data Preparation

The raw CSVs (`IndianFoodDatasetCSV.csv`, `nepali_food_500_dishes.csv`) contain ~6,871 Indian and 500 Nepali dishes. The build pipeline:

1. **Filters** out non-Indian cuisines (Continental, Italian, Mexican, Thai — 2,066 rows tagged `foreign`)
2. **Normalizes** ingredient names via `ingredient_synonyms.json` (195 entries, 1,012 variants including Devanagari/Hindi)
3. **Classifies** each row as `nepali`, `indian`, or `foreign`
4. **Flags** quality issues (empty ingredients, duplicate names, low match rates)
5. **Embeds** each recipe into pgvector using `embeddinggemma:latest`

To rebuild from scratch:

```bash
python build_prepared_dataset.py        # Creates datasets/prepared/normalized_recipes.jsonl
python ingest_pgvector.py               # Loads embeddings into PostgreSQL
```

Ingestion fingerprints the prepared files and embedding model, resumes incomplete imports, and rebuilds when its inputs change. Set `FORCE_REINGEST=1` for an explicit rebuild of the current inputs.

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| `GROQ_API_KEY` not set | Add it to `.env` and restart the container |
| Ollama model not found | Run `docker compose up init-models` or `ollama pull embeddinggemma:latest` |
| Connection refused to Postgres | Ensure postgres container is healthy: `docker compose logs postgres` |
| Embedding takes very long | CPU embedding is slow (~30 min for 5,300 recipes). Use an NVIDIA GPU by uncommenting the `deploy.resources` block in `docker-compose.yml` |
| Foreign recipes appearing in results | Ensure `WHERE cuisine IN ('nepali', 'indian')` is applied — this is built into the query layer |
| GIN index not used on small tables | Postgres prefers Seq Scan for small tables (~5k rows). The GIN index on `normalized_ingredients` is present and will be used automatically as data grows |
| Existing PostgreSQL 17 data after switching to PostgreSQL 18 | Major-version changes require a database migration. Back up and restore into the PostgreSQL 18 volume; do not point a new major version at an old data directory |

### View logs

```bash
docker compose logs -f app          # FastAPI backend
docker compose logs -f postgres     # Database
docker compose logs -f ollama       # Ollama
```

---

## 📄 License

MIT License. Feel free to use, modify, and distribute.

---

## 🤝 Contributing

1. Fork the repo
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

**Built with:** FastAPI, Groq (gpt-oss-120b), Ollama (embeddinggemma), PostgreSQL + pgvector, Docker.

**Cuisines covered:** Nepali (Newari, Thakali, Sherpa, Terai, Himalayan, Pahari, Rai/Limbu, etc.) + Indian (North, South, Bengali, Punjabi, Gujarati, Maharashtrian, Chettinad, Kashmiri, Assamese, etc.)
