#!/usr/bin/env python3
"""
ingest_pgvector.py — Load the prepared Amit Chef dataset into pgvector (Docker Postgres).

Reads:
  datasets/prepared/normalized_recipes.jsonl   (~7,371 recipes, foreign excluded)
  datasets/prepared/what_goes_bad_rules.json   (50 rules -> chef_notes note_type='mistake')
  datasets/prepared/nepali_indian_comparison_pairs.json (30 pairs -> note_type='comparison')

Embeds via local Ollama (embeddinggemma:latest, 768-dim) at localhost:11434,
batch-requesting 32–64 texts per call and committing to Postgres every ~200 rows.

Tables populated:
  recipes      — id PK, cuisine CHECK(nepali|indian|foreign), normalized_ingredients TEXT[]
                 with GIN index, embedding vector(768) with ivfflat index
  chef_notes   — id PK, note_type CHECK(mistake|comparison), content, raw_data JSONB,
                 embedding vector(768)

Env overrides:
  PG_HOST, PG_PORT, PG_USER, PG_PASSWORD, PG_DB
  OLLAMA_HOST, OLLAMA_PORT, OLLAMA_MODEL
  EMBED_BATCH_SIZE, COMMIT_EVERY
"""
import hashlib
import json
import os
import sys
import time
from urllib import request as urlrequest
from urllib.error import URLError, HTTPError

from dotenv import load_dotenv
import psycopg2
from psycopg2.extras import execute_batch, Json

load_dotenv()

# --------------------------------------------------------------------------- config
PG_HOST = os.getenv("PG_HOST", "localhost")
PG_PORT = int(os.getenv("PG_PORT", "5433"))
PG_USER = os.getenv("PG_USER", "amitchef")
PG_PASSWORD = os.getenv("PG_PASSWORD")
PG_DB = os.getenv("PG_DB", "amit_chef")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "localhost")
OLLAMA_PORT = int(os.getenv("OLLAMA_PORT", "11434"))
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "embeddinggemma:latest")

EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "48"))
COMMIT_EVERY = int(os.getenv("COMMIT_EVERY", "200"))
FORCE_REINGEST = os.getenv("FORCE_REINGEST", "0") == "1"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PREPARED_DIR = os.path.join(BASE_DIR, "datasets", "prepared")
RECIPES_JSONL = os.path.join(PREPARED_DIR, "normalized_recipes.jsonl")
RULES_JSON = os.path.join(PREPARED_DIR, "what_goes_bad_rules.json")
PAIRS_JSON = os.path.join(PREPARED_DIR, "nepali_indian_comparison_pairs.json")
SCHEMA_SQL = os.path.join(PREPARED_DIR, "schema.sql")

OLLAMA_URL = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/embeddings"
EMBED_DIM = 768

log = lambda *a: print("[ingest]", *a, flush=True)


# --------------------------------------------------------------------------- ollama
def ollama_embed(texts):
    """Embed a list of texts via Ollama, returning list of vectors (list[float])."""
    vectors = []
    for t in texts:
        payload = {"model": OLLAMA_MODEL, "prompt": t}
        data = json.dumps(payload).encode("utf-8")
        req = urlrequest.Request(
            OLLAMA_URL,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        last_err = None
        for attempt in range(5):
            try:
                with urlrequest.urlopen(req, timeout=120) as resp:
                    d = json.loads(resp.read().decode("utf-8"))
                vec = d.get("embedding")
                if not vec or len(vec) != EMBED_DIM:
                    raise ValueError(f"bad embedding dim {len(vec) if vec else None}")
                vectors.append(vec)
                break
            except (URLError, HTTPError, ValueError, json.JSONDecodeError) as e:
                last_err = e
                time.sleep(2 ** attempt)
        else:
            raise RuntimeError(f"ollama embedding failed after retries: {last_err}")
    return vectors


def ollama_embed_batched(texts):
    """Embed in batches of EMBED_BATCH_SIZE; return flat list of vectors."""
    all_vecs = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        chunk = texts[i : i + EMBED_BATCH_SIZE]
        vecs = ollama_embed(chunk)
        all_vecs.extend(vecs)
        log(f"  embedded {min(i + EMBED_BATCH_SIZE, len(texts))}/{len(texts)} texts")
    return all_vecs


# --------------------------------------------------------------------------- text builders
def build_recipe_embed_text(r):
    """Structured summary string per recipe row (per the spec)."""
    return (
        f"Dish: {r.get('name', '')} | {r.get('name_en', '')}\n"
        f"Cuisine: {r.get('cuisine', '')} ({r.get('region', '')})\n"
        f"Ingredients: {', '.join(r.get('normalized_ingredients') or [])}\n"
        f"Details: {(r.get('instructions_en') or '')[:600]}"
    )


def build_rule_embed_text(rule):
    parts = [
        f"Title: {rule.get('title', '')}",
        f"Category: {rule.get('category', '')}",
        f"Mistake: {rule.get('mistake', '')}",
        f"Why it goes bad: {rule.get('why_it_goes_bad', '')}",
        f"Fix: {rule.get('fix', '')}",
        f"Applies to: {', '.join(rule.get('applies_to') or [])}",
        f"Example dishes: {', '.join(rule.get('example_dishes') or [])}",
    ]
    return "\n".join(parts)


def build_pair_embed_text(pair):
    parts = [
        f"Nepali dish: {pair.get('nepali_dish', '')}",
        f"Indian dish: {pair.get('indian_dish', '')}",
        f"Category: {pair.get('category', '')}",
        f"Key difference: {pair.get('key_difference', '')}",
        f"Flavor note: {pair.get('flavor_note', '')}",
        f"Serving suggestion: {pair.get('serving_suggestion', '')}",
        f"Nepali ingredients: {', '.join(pair.get('nepali_ingredients') or [])}",
        f"Indian ingredients: {', '.join(pair.get('indian_ingredients') or [])}",
    ]
    return "\n".join(parts)


# --------------------------------------------------------------------------- db
def get_conn():
    if not PG_PASSWORD:
        raise RuntimeError("PG_PASSWORD must be set")
    return psycopg2.connect(
        host=PG_HOST, port=PG_PORT, user=PG_USER, password=PG_PASSWORD, dbname=PG_DB
    )


def ensure_schema(conn):
    if not os.path.exists(SCHEMA_SQL):
        log(f"schema.sql not found at {SCHEMA_SQL}; skipping schema creation")
        return
    with open(SCHEMA_SQL, encoding="utf-8") as f:
        sql = f.read()
    with conn.cursor() as cur:
        cur.execute(sql)
    conn.commit()
    log("schema ensured (recipes + chef_notes + indexes)")


def clear_tables(conn):
    with conn.cursor() as cur:
        cur.execute("TRUNCATE TABLE recipes, chef_notes RESTART IDENTITY CASCADE;")
    conn.commit()
    log("tables cleared")


def table_counts(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM recipes WHERE embedding IS NOT NULL")
        recipes = cur.fetchone()[0]
        cur.execute("SELECT count(*) FROM chef_notes WHERE embedding IS NOT NULL")
        notes = cur.fetchone()[0]
    return recipes, notes


def dataset_fingerprint_and_counts():
    digest = hashlib.sha256()
    digest.update(f"model:{OLLAMA_MODEL}\0".encode("utf-8"))
    recipe_count = 0
    digest.update(b"recipes\0")
    with open(RECIPES_JSONL, "rb") as f:
        for line in f:
            digest.update(line)
            if line.strip():
                record = json.loads(line)
                if record.get("cuisine") in ("nepali", "indian"):
                    recipe_count += 1
    note_count = 0
    for path, key in ((RULES_JSON, "rules"), (PAIRS_JSON, "pairs")):
        digest.update(f"{key}\0".encode("utf-8"))
        with open(path, "rb") as f:
            contents = f.read()
        digest.update(contents)
        note_count += len(json.loads(contents).get(key, []))
    return digest.hexdigest(), recipe_count, note_count


def get_stored_fingerprint(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT value FROM ingest_state WHERE key = 'dataset_fingerprint'")
        row = cur.fetchone()
    return row[0] if row else None


def store_fingerprint(conn, fingerprint):
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO ingest_state (key, value) VALUES ('dataset_fingerprint', %s) "
            "ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value",
            (fingerprint,),
        )
    conn.commit()


# --------------------------------------------------------------------------- ingest
def ingest_recipes(conn):
    records = []
    with open(RECIPES_JSONL, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))

    # Filter out foreign cuisine (keep nepali + indian only)
    kept = [r for r in records if r.get("cuisine") in ("nepali", "indian")]
    skipped = len(records) - len(kept)
    log(f"recipes: {len(records)} total, {len(kept)} kept (nepali+indian), {skipped} foreign skipped")

    # Skip rows that already have embeddings unless forced
    if not FORCE_REINGEST:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM recipes WHERE embedding IS NOT NULL")
            existing = {row[0] for row in cur.fetchall()}
        before = len(kept)
        kept = [r for r in kept if r["id"] not in existing]
        log(f"recipes already embedded: {before - len(kept)}; to embed now: {len(kept)}")

    if not kept:
        log("no new recipes to ingest")
        return

    texts = [build_recipe_embed_text(r) for r in kept]
    log(f"embedding {len(texts)} recipe texts via ollama ({OLLAMA_MODEL})...")

    insert_sql = """
        INSERT INTO recipes (
            id, source, source_row, cuisine, region, name, name_en, script,
            course, diet, category, prep_time_mins, cook_time_mins,
            total_time_mins, servings, raw_ingredients, normalized_ingredients,
            instructions_en, url, language, quality_issues, embedding
        ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT (id) DO UPDATE SET
            source=EXCLUDED.source, cuisine=EXCLUDED.cuisine, region=EXCLUDED.region,
            name=EXCLUDED.name, name_en=EXCLUDED.name_en, embedding=EXCLUDED.embedding
    """

    inserted = 0
    t0 = time.time()
    with conn.cursor() as cur:
        for i in range(0, len(texts), EMBED_BATCH_SIZE):
            chunk_texts = texts[i : i + EMBED_BATCH_SIZE]
            chunk_recs = kept[i : i + EMBED_BATCH_SIZE]
            vecs = ollama_embed(chunk_texts)
            rows = []
            for r, vec in zip(chunk_recs, vecs):
                rows.append((
                    r["id"], r["source"], r.get("source_row"), r["cuisine"], r.get("region"),
                    r.get("name"), r.get("name_en"), r.get("script"), r.get("course"),
                    r.get("diet"), r.get("category"), r.get("prep_time_mins"),
                    r.get("cook_time_mins"), r.get("total_time_mins"), r.get("servings"),
                    r.get("raw_ingredients"), r.get("normalized_ingredients") or [],
                    r.get("instructions_en"), r.get("url"), r.get("language"),
                    r.get("quality_issues") or [], vec,
                ))
            execute_batch(cur, insert_sql, rows)
            conn.commit()
            inserted += len(rows)
            if inserted % COMMIT_EVERY == 0 or inserted == len(texts):
                log(f"  embedded+inserted {inserted}/{len(texts)} recipes ({time.time()-t0:.0f}s elapsed)")
    log(f"recipes ingested: {inserted}")


def ingest_chef_notes(conn):
    # Rules -> mistake
    with open(RULES_JSON, encoding="utf-8") as f:
        rules_doc = json.load(f)
    rules = rules_doc.get("rules", [])

    # Pairs -> comparison
    with open(PAIRS_JSON, encoding="utf-8") as f:
        pairs_doc = json.load(f)
    pairs = pairs_doc.get("pairs", [])

    note_rows = []
    texts = []

    for rule in rules:
        nid = f"rule_{rule['id']}"
        content = build_rule_embed_text(rule)
        note_rows.append((nid, "mistake", rule.get("title", ""), content, rule))
        texts.append(content)

    for pair in pairs:
        nid = f"pair_{pair['id']}"
        content = build_pair_embed_text(pair)
        note_rows.append((nid, "comparison", f"{pair.get('nepali_dish','')} vs {pair.get('indian_dish','')}", content, pair))
        texts.append(content)

    log(f"chef notes: {len(rules)} rules + {len(pairs)} pairs = {len(note_rows)} notes")

    # Skip notes that already have embeddings unless forced
    if not FORCE_REINGEST:
        with conn.cursor() as cur:
            cur.execute("SELECT id FROM chef_notes WHERE embedding IS NOT NULL")
            existing = {row[0] for row in cur.fetchall()}
        filtered = [(nr, tx) for nr, tx in zip(note_rows, texts) if nr[0] not in existing]
        if not filtered:
            log("no new chef notes to ingest")
            return
        note_rows, texts = zip(*filtered)
        note_rows, texts = list(note_rows), list(texts)
        log(f"chef notes to embed now: {len(note_rows)}")

    t0 = time.time()
    vecs = ollama_embed_batched(texts)
    log(f"embedding done in {time.time()-t0:.1f}s")

    insert_sql = """
        INSERT INTO chef_notes (id, note_type, title, content, embedding, raw_data)
        VALUES (%s,%s,%s,%s,%s,%s)
        ON CONFLICT (id) DO UPDATE SET
            note_type=EXCLUDED.note_type, title=EXCLUDED.title,
            content=EXCLUDED.content, embedding=EXCLUDED.embedding,
            raw_data=EXCLUDED.raw_data
    """
    rows = [
        (nid, ntype, title, content, vec, Json(raw))
        for (nid, ntype, title, content, raw), vec in zip(note_rows, vecs)
    ]

    with conn.cursor() as cur:
        execute_batch(cur, insert_sql, rows)
        conn.commit()
    log(f"chef notes ingested: {len(rows)}")


def verify(conn):
    with conn.cursor() as cur:
        cur.execute("SELECT cuisine, count(*) FROM recipes GROUP BY cuisine ORDER BY cuisine;")
        log("recipes by cuisine:", cur.fetchall())
        cur.execute("SELECT count(*) FROM recipes;")
        log("total recipes:", cur.fetchone()[0])
        cur.execute("SELECT note_type, count(*) FROM chef_notes GROUP BY note_type;")
        log("chef notes by type:", cur.fetchall())
        cur.execute("SELECT count(*) FROM chef_notes;")
        log("total chef notes:", cur.fetchone()[0])
        # sample embedding check
        cur.execute("SELECT id, embedding IS NOT NULL AS has_emb FROM recipes LIMIT 3;")
        log("sample recipe embeddings:", cur.fetchall())


def main():
    log(f"connecting to Postgres {PG_HOST}:{PG_PORT}/{PG_DB} as {PG_USER}")
    conn = get_conn()
    try:
        ensure_schema(conn)
        fingerprint, expected_recipes, expected_notes = dataset_fingerprint_and_counts()
        recipes_n, notes_n = table_counts(conn)
        log(f"existing embeddings: recipes={recipes_n}, chef_notes={notes_n}, FORCE_REINGEST={FORCE_REINGEST}")
        stored_fingerprint = get_stored_fingerprint(conn)

        if (
            FORCE_REINGEST
            or (stored_fingerprint is not None and stored_fingerprint != fingerprint)
            or recipes_n > expected_recipes
            or notes_n > expected_notes
        ):
            clear_tables(conn)
        elif stored_fingerprint is None:
            if recipes_n == expected_recipes and notes_n == expected_notes:
                store_fingerprint(conn, fingerprint)
                log("existing data counts match the prepared dataset; fingerprint recorded")
                verify(conn)
                return
            if recipes_n or notes_n:
                log("legacy data is incomplete or has no fingerprint; rebuilding")
                clear_tables(conn)

        store_fingerprint(conn, fingerprint)
        recipes_n, notes_n = table_counts(conn)
        if recipes_n == expected_recipes and notes_n == expected_notes:
            log("data already matches the prepared dataset; skipping embed")
            verify(conn)
            return
        ingest_recipes(conn)
        ingest_chef_notes(conn)
        recipes_n, notes_n = table_counts(conn)
        if recipes_n != expected_recipes or notes_n != expected_notes:
            raise RuntimeError(
                f"Ingest incomplete: expected {expected_recipes} recipes/{expected_notes} notes, "
                f"found {recipes_n}/{notes_n}"
            )
        verify(conn)
        log("INGEST COMPLETE")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
