-- Amit Chef — pgvector schema
-- Run: psql -h localhost -p 5433 -U amitchef -d amit_chef -f schema.sql

CREATE EXTENSION IF NOT EXISTS vector;

-- Main recipe table (nepali + indian only; foreign excluded at ingestion)
CREATE TABLE IF NOT EXISTS recipes (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,                 -- 'indian_csv' | 'nepali_csv'
    source_row INT,
    cuisine TEXT NOT NULL CHECK (cuisine IN ('nepali', 'indian', 'foreign')),
    region TEXT,
    name TEXT,
    name_en TEXT,
    script TEXT,
    course TEXT,
    diet TEXT,
    category TEXT,
    prep_time_mins INT,
    cook_time_mins INT,
    total_time_mins INT,
    servings INT,
    raw_ingredients TEXT,
    normalized_ingredients TEXT[],
    instructions_en TEXT,
    url TEXT,
    language TEXT,
    quality_issues TEXT[],
    embedding vector(768)
);

CREATE INDEX IF NOT EXISTS idx_recipes_cuisine ON recipes(cuisine);
CREATE INDEX IF NOT EXISTS idx_recipes_gin_ings ON recipes USING GIN (normalized_ingredients);
CREATE INDEX IF NOT EXISTS idx_recipes_embedding ON recipes USING hnsw (embedding vector_cosine_ops);

-- Chef notes: what-goes-bad rules (mistake) + nepali-vs-indian pairs (comparison)
CREATE TABLE IF NOT EXISTS chef_notes (
    id TEXT PRIMARY KEY,
    note_type TEXT NOT NULL CHECK (note_type IN ('mistake', 'comparison')),
    title TEXT,
    content TEXT NOT NULL,                -- the text that was embedded
    embedding vector(768),
    raw_data JSONB                        -- original rule / pair payload for the UI
);

CREATE INDEX IF NOT EXISTS idx_chef_notes_type ON chef_notes(note_type);
CREATE INDEX IF NOT EXISTS idx_chef_notes_embedding ON chef_notes USING hnsw (embedding vector_cosine_ops);

-- Chat history (one row per message, scoped by session_id)
CREATE TABLE IF NOT EXISTS chat_messages (
    id SERIAL PRIMARY KEY,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_session ON chat_messages(session_id, created_at);

CREATE TABLE IF NOT EXISTS ingest_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
