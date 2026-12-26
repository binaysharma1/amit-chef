#!/usr/bin/env python3
"""
query_layer.py — LangChain + Groq RAG query layer for Amit Chef (Nepali + Indian).

Design goals:
- Single-chat context awareness (DB history passed as LangChain messages)
- Context-aware retrieval (follow-ups use recent conversation for search)
- Hybrid: use RAG (pgvector recipes/rules) when relevant, but LLM knowledge is allowed
- Handles nonsense/off-topic gracefully (no forced recipe hallucinations)
- Strict language/script mirroring (English / Devanagari Nepali / Romanized Nepali)
"""
import asyncio
import json
import os
import re
from typing import List, Optional
from urllib import request as urlrequest
from urllib.error import URLError, HTTPError

from dotenv import load_dotenv
import psycopg2
from psycopg2.extras import RealDictCursor

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()

# --------------------------------------------------------------------------- config
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
CHEF_MODEL = os.getenv("CHEF_MODEL", "openai/gpt-oss-120b")
ROUTER_MODEL = os.getenv("ROUTER_MODEL", "openai/gpt-oss-20b")
CHEF_TEMPERATURE = float(os.getenv("CHEF_TEMPERATURE", "0.35"))

PG = dict(
    host=os.getenv("PG_HOST", "localhost"),
    port=int(os.getenv("PG_PORT", "5433")),
    user=os.getenv("PG_USER", "amitchef"),
    password=os.getenv("PG_PASSWORD"),
    dbname=os.getenv("PG_DB", "amit_chef"),
)

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "localhost")
OLLAMA_PORT = int(os.getenv("OLLAMA_PORT", "11434"))
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "embeddinggemma:latest")
OLLAMA_URL = f"http://{OLLAMA_HOST}:{OLLAMA_PORT}/api/embeddings"
EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SYNONYMS_JSON = os.path.join(BASE_DIR, "datasets", "ingredient_synonyms.json")

log = lambda *a: print("[query]", *a, flush=True)


# --------------------------------------------------------------------------- synonyms
def load_synonyms():
    with open(SYNONYMS_JSON, encoding="utf-8") as f:
        doc = json.load(f)
    lookup = {}
    for entry in doc.get("entries", []):
        canon = entry["canonical"]
        for v in entry.get("variants", []):
            lookup[v.strip().lower()] = canon
    return lookup


SYNONYMS = load_synonyms()

EXTRA_TERMS = {
    "k banauna milcha": "what can i make",
    "ke banauna milcha": "what can i make",
    "k banaune": "what to make",
    "masala": "spice mix",
    "tarkari": "vegetable curry",
    "dal": "lentils",
    "bhat": "rice",
    "sadeko": "spiced tossed salad",
    "gundruk": "fermented greens",
    "sinki": "fermented radish",
    "jimbu": "jimbu",
    "timur": "timur",
    "sel roti": "sel roti",
    "momo": "momo",
    "chiya": "milk tea",
    "raksi": "grain liquor",
    "dhido": "millet porridge",
    "bara": "lentil pancake",
    "chatamari": "rice crepe",
    "yomari": "sweet dumpling",
    "chhoila": "grilled spiced meat",
    "sekuwa": "charcoal grilled meat",
    "thukpa": "noodle soup",
    "के बनाउन मिल्छ": "what can i make",
    "के बनाउने": "what to make",
    "मसला": "spice mix",
    "तरकारी": "vegetable curry",
    "दाल": "lentils",
    "भात": "rice",
    "जिम्बु": "jimbu",
    "तिमुर": "timur",
    "सेल रोटी": "sel roti",
    "मोमो": "momo",
    "चिया": "milk tea",
    "धिदो": "millet porridge",
    "बरा": "lentil pancake",
}

# Synonyms include finished dishes as well as ingredients; dish matches stay semantic-only.
DISH_CANONICALS = {
    "aloo gobi", "aloo paratha", "baingan bharta", "bhel puri", "biryani",
    "butter chicken", "chaat", "chana masala", "chicken curry",
    "chicken tikka masala", "chiya", "chole", "dal makhani", "dal tadka",
    "dhansak", "dhokla", "do pyaza", "dosa", "fish curry", "gulab jamun",
    "idli", "jalebi", "kachori", "kheer", "khichdi", "kofta", "korma",
    "lassi", "litti chokha", "malai kofta", "masala chai", "misal pav",
    "modak", "momo", "murukku", "mutton curry", "naan", "pakora",
    "palak paneer", "paneer curry", "paneer tikka masala", "pani puri",
    "paratha", "pav bhaji", "poha", "pulao", "raksi", "rasam",
    "rogan josh", "sambar", "samosa", "samosa chaat", "sel roti",
    "thepla", "thukpa", "undhiyu", "upma", "uttapam", "vada", "vada pav",
    "vindaloo", "yomari", "grain liquor", "lentil pancake", "millet porridge",
    "milk tea", "noodle soup", "rice crepe", "sweet dumpling",
    "vegetable curry", "spiced tossed salad", "grilled spiced meat",
    "charcoal grilled meat",
}
DISH_QUERY_TERMS = {
    term
    for term, canonical in SYNONYMS.items()
    if canonical in DISH_CANONICALS
}
for term, canonical in EXTRA_TERMS.items():
    if canonical in DISH_CANONICALS:
        DISH_QUERY_TERMS.add(term)

INGREDIENT_EXTRA_TERMS = {
    "bhat": "rice",
    "भात": "rice",
    "दाल": "lentils",
    "tomatoes": "tomato",
}


def normalize_query_text(query: str) -> str:
    q = query.strip()
    for term in sorted(EXTRA_TERMS.keys(), key=len, reverse=True):
        pattern = rf"(?<!\w){re.escape(term)}(?!\w)"
        q = re.sub(pattern, EXTRA_TERMS[term], q, flags=re.IGNORECASE)
    return q


def extract_ingredients_from_query(query: str):
    found = []
    ingredient_query = query
    for dish in sorted(DISH_QUERY_TERMS, key=len, reverse=True):
        ingredient_query = re.sub(
            rf"(?<!\w){re.escape(dish)}(?!\w)",
            " ",
            ingredient_query,
            flags=re.IGNORECASE,
        )
    lookup = {
        **{term: canonical for term, canonical in SYNONYMS.items() if canonical not in DISH_CANONICALS},
        **INGREDIENT_EXTRA_TERMS,
    }
    for term, canonical in sorted(lookup.items(), key=lambda entry: len(entry[0]), reverse=True):
        if re.search(rf"(?<!\w){re.escape(term)}(?!\w)", ingredient_query, flags=re.IGNORECASE):
            found.append(canonical)
    return list(dict.fromkeys(found))


# --------------------------------------------------------------------------- language detection
def detect_user_language(text: str) -> str:
    if not text:
        return "English"
    if re.search(r"[\u0900-\u097F]", text):
        return "Devanagari Nepali"
    t = text.lower().strip()
    roman_markers = [
        "milcha", "milxa", "banauna", "banau", "banam", "khana", "khane", "khaney",
        "kasto", "kati", "kina", "kasari", "timro", "mero", "hamro", "tapai",
        "tapaiko", "malai", "timilai", "hami", "haina", "hoina", "chha", "chhaina",
        "chhain", "xa", "xaina", "huncha", "hunchha", "parcha", "paryo", "bhayo",
        "garne", "garnu", "garnus", "dinus", "mitho", "ramro", "thik", "pani",
        "ani", "tara", "pachi", "paxi", "ahile", "aja", "bholi", "hijo", "yesto",
        "tyesto", "sathi", "bhai", "didi", "dai", "namaste", "dhanyabad", "hajur",
        "lau", "thaha", "chahincha", "chahiyo", "deu", "deuna", "sikau", "sikaideu",
        "khau", "khaum", "pakau", "pakaune", "bhan", "bhannu",
    ]
    hits = sum(1 for m in roman_markers if re.search(rf"\b{re.escape(m)}\b", t))
    if re.search(r"\b(k|ke|kina|kasari|kasto|kun)\b.*\b(milcha|cha|ho|huncha|xa|parcha|banauna|garne|chha|bhayo)\b", t):
        hits += 2
    if re.search(r"\b(k|ke)\s+(cha|chha|ho|xa)\b", t):
        hits += 2
    return "Romanized Nepali" if hits >= 2 else "English"


def language_instruction(user_language: str) -> str:
    if user_language == "Devanagari Nepali":
        return ("LANGUAGE RULE (STRICT): The user wrote in Devanagari Nepali. "
                "Reply ONLY in Devanagari Nepali (नेपाली). Do NOT reply in English.")
    if user_language == "Romanized Nepali":
        return ("LANGUAGE RULE (STRICT): The user wrote in Romanized Nepali (Latin script Nepali). "
                "Reply ONLY in Romanized Nepali. Do NOT switch to Devanagari and do NOT reply in plain English.")
    return ("LANGUAGE RULE (STRICT): The user wrote in English. "
            "Reply ONLY in English. Do NOT switch to Nepali or Devanagari.")


# --------------------------------------------------------------------------- ollama embed
def ollama_embed(text: str):
    payload = {"model": OLLAMA_MODEL, "prompt": text}
    data = json.dumps(payload).encode("utf-8")
    req = urlrequest.Request(OLLAMA_URL, data=data, headers={"Content-Type": "application/json"}, method="POST")
    last_err = None
    for attempt in range(5):
        try:
            with urlrequest.urlopen(req, timeout=120) as resp:
                d = json.loads(resp.read().decode("utf-8"))
            vec = d.get("embedding")
            if not vec or len(vec) != EMBED_DIM:
                raise ValueError(f"bad embedding dim {len(vec) if vec else None}")
            return vec
        except (URLError, HTTPError, ValueError, json.JSONDecodeError) as e:
            last_err = e
            import time; time.sleep(2 ** attempt)
    raise RuntimeError(f"ollama embedding failed: {last_err}")


# --------------------------------------------------------------------------- DB
def get_conn():
    if not PG["password"]:
        raise RuntimeError("PG_PASSWORD must be set")
    return psycopg2.connect(**PG, cursor_factory=RealDictCursor)


# --------------------------------------------------------------------------- retrieval
def retrieve_balanced(recipes_embedding, is_generic, cuisine_hint, limit=4, ingredients=None):
    results = []
    ingredient_filter = " AND normalized_ingredients && %s::text[]" if ingredients else ""
    with get_conn() as conn:
        with conn.cursor() as cur:
            if is_generic and cuisine_hint == "none":
                for cuisine in ("nepali", "indian"):
                    cur.execute("""
                        SELECT id, source, cuisine, region, name, name_en, course, diet,
                               raw_ingredients, normalized_ingredients, instructions_en,
                               quality_issues, 1 - (embedding <=> %s::vector) AS similarity
                        FROM recipes
                        WHERE cuisine = %s AND embedding IS NOT NULL
                    """ + ingredient_filter + """
                        ORDER BY embedding <=> %s::vector LIMIT 2
                    """, (recipes_embedding, cuisine, *([ingredients] if ingredients else []), recipes_embedding))
                    results.extend(cur.fetchall())
            elif cuisine_hint in ("nepali", "indian"):
                cur.execute("""
                    SELECT id, source, cuisine, region, name, name_en, course, diet,
                           raw_ingredients, normalized_ingredients, instructions_en,
                           quality_issues, 1 - (embedding <=> %s::vector) AS similarity
                    FROM recipes
                    WHERE cuisine = %s AND embedding IS NOT NULL
                """ + ingredient_filter + """
                    ORDER BY embedding <=> %s::vector LIMIT %s
                """, (recipes_embedding, cuisine_hint, *([ingredients] if ingredients else []), recipes_embedding, limit))
                results.extend(cur.fetchall())
            else:
                cur.execute("""
                    SELECT id, source, cuisine, region, name, name_en, course, diet,
                           raw_ingredients, normalized_ingredients, instructions_en,
                           quality_issues, 1 - (embedding <=> %s::vector) AS similarity
                    FROM recipes
                    WHERE cuisine IN ('nepali', 'indian') AND embedding IS NOT NULL
                """ + ingredient_filter + """
                    ORDER BY embedding <=> %s::vector LIMIT %s
                """, (recipes_embedding, *([ingredients] if ingredients else []), recipes_embedding, limit))
                results.extend(cur.fetchall())
    return results


def retrieve_pantry_recipes(ingredients, meal_type="any", use_only=False, limit=8):
    course_patterns = {
        "any": None,
        "breakfast": ["%breakfast%", "%brunch%"],
        "lunch": ["%lunch%"],
        "dinner": ["%dinner%", "%main course%", "%one pot%"],
        "snack": ["%snack%", "%appetizer%", "%starter%"],
        "dessert": ["%dessert%", "%sweet%"],
    }
    if meal_type not in course_patterns:
        raise ValueError(f"Unsupported meal type: {meal_type}")

    ingredients = list(dict.fromkeys(ingredients))
    if not ingredients:
        return []

    ingredient_operator = "<@" if use_only else "&&"
    course_filter = " AND course ILIKE ANY(%s::text[])" if course_patterns[meal_type] else ""
    params = [ingredients, ingredients]
    if course_patterns[meal_type]:
        params.append(course_patterns[meal_type])
    params.append(limit)

    sql = f"""
        WITH pantry_matches AS (
            SELECT id, name, name_en, cuisine, region, course,
                   prep_time_mins, cook_time_mins, total_time_mins,
                   normalized_ingredients,
                   (
                       SELECT count(*)
                       FROM (
                           SELECT unnest(r.normalized_ingredients) AS ingredient
                           INTERSECT
                           SELECT unnest(%s::text[]) AS ingredient
                       ) AS shared_ingredients
                   ) AS match_count
            FROM recipes AS r
            WHERE cuisine IN ('nepali', 'indian')
              AND cardinality(normalized_ingredients) > 0
              AND normalized_ingredients {ingredient_operator} %s::text[]
              {course_filter}
        )
        SELECT *,
               match_count::numeric / NULLIF(cardinality(normalized_ingredients), 0) AS match_ratio
        FROM pantry_matches
        ORDER BY match_count DESC, match_ratio DESC, total_time_mins ASC NULLS LAST, name_en
        LIMIT %s
    """

    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, tuple(params))
            rows = cur.fetchall()

    pantry_set = set(ingredients)
    suggestions = []
    for row in rows:
        recipe_ingredients = list(dict.fromkeys(
            ingredient
            for ingredient in (row["normalized_ingredients"] or [])
            if isinstance(ingredient, str) and ingredient
        ))
        recipe_set = set(recipe_ingredients)
        matched = [ingredient for ingredient in ingredients if ingredient in recipe_set]
        missing = [ingredient for ingredient in recipe_ingredients if ingredient not in pantry_set]
        ingredient_count = len(recipe_ingredients)
        suggestions.append({
            "id": row["id"],
            "name": row["name"],
            "name_en": row["name_en"],
            "cuisine": row["cuisine"],
            "region": row["region"],
            "course": row["course"],
            "prep_time_mins": row["prep_time_mins"],
            "cook_time_mins": row["cook_time_mins"],
            "total_time_mins": row["total_time_mins"],
            "ingredient_count": ingredient_count,
            "match_count": len(matched),
            "match_ratio": len(matched) / ingredient_count if ingredient_count else 0,
            "matched_ingredients": matched,
            "missing_ingredients": missing,
        })
    return suggestions


def retrieve_chef_notes(query_embedding, note_type=None, limit=5):
    sql = """
        SELECT id, note_type, title, content, raw_data,
               1 - (embedding <=> %s::vector) AS similarity
        FROM chef_notes
        WHERE embedding IS NOT NULL
    """
    params = [query_embedding]
    if note_type:
        sql += " AND note_type = %s"
        params.append(note_type)
    sql += " ORDER BY embedding <=> %s::vector LIMIT %s"
    params += [query_embedding, limit]
    with get_conn() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            return cur.fetchall()


# --------------------------------------------------------------------------- formatting
def format_recipe(r):
    ings = ", ".join(r["normalized_ingredients"] or [])
    return (f"- {r['name_en'] or r['name']} ({r['cuisine']}, {r['region'] or 'N/A'})\n"
            f"  Ingredients: {ings}\n"
            f"  Summary: {(r['instructions_en'] or '')[:220]}...\n")


def format_rule(rule):
    raw = rule["raw_data"] or {}
    return f"- {raw.get('title', rule['title'])}: {raw.get('mistake', '')} -> {raw.get('fix', '')}\n"


def format_pair(pair):
    raw = pair["raw_data"] or {}
    return (f"- {raw.get('nepali_dish', '')} vs {raw.get('indian_dish', '')}\n"
            f"  Difference: {raw.get('key_difference', '')}\n"
            f"  Nepali: {', '.join(raw.get('nepali_ingredients') or [])}\n"
            f"  Indian: {', '.join(raw.get('indian_ingredients') or [])}\n")


# --------------------------------------------------------------------------- router (LLM structured intent)
def _router_system_prompt() -> str:
    return (
        "You are a query analyzer for a Nepali + Indian AI chef. "
        "Return ONLY valid JSON with keys: "
        "is_food_related (bool), "
        "is_nonsense (bool, true for impossible/joke requests like 'cook money'), "
        "is_comparison (bool), "
        "cuisine_hint ('nepali'|'indian'|'none'), "
        "ingredients (list of canonical English ingredient names), "
        "search_query_en (short English search query for recipe retrieval; empty if not food-related). "
        "Consider the recent conversation context for follow-ups (e.g. 'make it spicy' refers to previous dish). "
        "Do not explain."
    )


def _parse_router_response(content: str) -> dict:
    content = (content or "").strip()
    content = re.sub(r"^```(?:json)?\s*", "", content)
    content = re.sub(r"\s*```$", "", content)
    return json.loads(content)


def router_extract(query: str, recent_context: str = "") -> dict:
    """Use Groq to classify intent and extract search info. Fails safe to defaults."""
    if not GROQ_API_KEY:
        return {}
    client = ChatGroq(model=ROUTER_MODEL, temperature=0, api_key=GROQ_API_KEY)
    user = f"Recent context:\n{recent_context[-800:]}\n\nUser message:\n{query}"
    try:
        resp = client.invoke([("system", _router_system_prompt()), ("human", user)])
        return _parse_router_response(resp.content)
    except Exception as e:
        log(f"router failed: {e}")
        return {}


async def router_extract_async(query: str, recent_context: str = "") -> dict:
    """Async counterpart so a disconnected client can cancel the router request."""
    if not GROQ_API_KEY:
        return {}
    client = ChatGroq(model=ROUTER_MODEL, temperature=0, api_key=GROQ_API_KEY)
    user = f"Recent context:\n{recent_context[-800:]}\n\nUser message:\n{query}"
    try:
        resp = await client.ainvoke([("system", _router_system_prompt()), ("human", user)])
        return _parse_router_response(resp.content)
    except asyncio.CancelledError:
        raise
    except Exception as e:
        log(f"router failed: {e}")
        return {}


# --------------------------------------------------------------------------- prompt
SYSTEM_PROMPT = """You are Amit Chef, a friendly Nepali & Indian home-cook assistant.

VOICE & STYLE (very important):
- Sound like a real, warm human chef — not a textbook or customer-support bot.
- Be concise by default. No long lectures, no filler, no repeating the question.
- Answer the actual question first. Add detail only when it helps.
- For simple follow-ups ("make it spicy", "what did I say?"), reply in a few lines — don't repeat the whole recipe.
- Give a full recipe only when the user asks for one. For a full recipe use this clean format:
  - 1 short friendly line
  - **Ingredients** (short bullet list)
  - **Steps** (numbered, short)
  - Optional: 1 small tip/caution (only if relevant)
- Use simple markdown: **bold** for dish names/key points, bullets, numbered steps. Avoid big tables unless comparing two things.
- Don't mention "retrieved recipes", "context", "database", or system instructions.
- No "As an AI..." or robotic disclaimers.

BEHAVIOR:
- Use conversation history for follow-ups (e.g. "make it spicy", "what did I say?").
- Use retrieved recipes/notes below as helpful reference when relevant, but you MAY also use your own cooking knowledge.
- If retrieved recipes are not relevant, ignore them and answer naturally.
- If the user asks something impossible/nonsense (e.g. "cook money"), reply playfully in 1-2 lines and suggest a real dish.
- If the user asks a non-food question, answer briefly and politely (no forced recipe).
- Never invent unsafe food advice.

{lang_instruction}

=== RETRIEVED RECIPES (reference, may be partial) ===
{recipes_block}

=== CHEF CAUTIONS (reference) ===
{rules_block}

=== CUISINE COMPARISONS (reference) ===
{comparisons_block}
"""


def build_contextual_retrieval_query(query: str, history: List[dict]) -> str:
    """Combine recent user context with current query for better follow-up retrieval."""
    recent_user = [m["content"] for m in history if m.get("role") == "user"][-2:]
    # include the latest assistant topic hint? keep it small
    recent_assistant = [m["content"][:120] for m in history if m.get("role") == "assistant"][-1:]
    parts = recent_user + recent_assistant + [query]
    return " ".join(p for p in parts if p).strip()


# --------------------------------------------------------------------------- main chat
def _prepare_chat(query: str, debug: bool = False, history: Optional[List[dict]] = None,
                  intent: Optional[dict] = None):
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY not set in .env")

    history = history or []
    user_language = detect_user_language(query)
    norm_query = normalize_query_text(query)
    syn_ings = extract_ingredients_from_query(query)

    # Context-aware retrieval query (fixes follow-ups like "make it spicy")
    retrieval_context = build_contextual_retrieval_query(query, history)
    recent_context = "\n".join([f"{m['role']}: {m['content'][:200]}" for m in history[-4:]])

    # Router intent
    if intent is None:
        intent = router_extract(query, recent_context=recent_context)
    is_food_related = intent.get("is_food_related", True)
    is_nonsense = intent.get("is_nonsense", False)
    is_comparison = bool(intent.get("is_comparison", False))
    cuisine_hint = intent.get("cuisine_hint", "none")
    if cuisine_hint not in ("nepali", "indian", "none"):
        cuisine_hint = "none"
    search_query_en = (intent.get("search_query_en") or "").strip()

    # Heuristic fallback
    if not search_query_en:
        search_query_en = norm_query
    # If it looks like a follow-up with no ingredients, use context
    if len(query.split()) <= 6 and history:
        search_query_en = f"{search_query_en} {retrieval_context}"[:300]

    if debug:
        log("language:", user_language)
        log("intent:", intent)
        log("search_query_en:", search_query_en)

    recipes = []
    rules = []
    comparisons = []

    # Only do RAG for food-related, non-nonsense queries
    if is_food_related and not is_nonsense:
        try:
            q_emb = ollama_embed(search_query_en[:500])
            if is_comparison:
                comparisons = retrieve_chef_notes(q_emb, note_type="comparison", limit=2)
                nepali = retrieve_balanced(q_emb, is_generic=False, cuisine_hint="nepali", limit=1, ingredients=syn_ings)
                indian = retrieve_balanced(q_emb, is_generic=False, cuisine_hint="indian", limit=1, ingredients=syn_ings)
                recipes = nepali + indian
            else:
                recipes = retrieve_balanced(
                    q_emb, is_generic=True, cuisine_hint=cuisine_hint, limit=4, ingredients=syn_ings
                )
                all_rules = retrieve_chef_notes(q_emb, note_type="mistake", limit=5)
                rule_ings = set(syn_ings)
                for r in all_rules:
                    raw = r["raw_data"] or {}
                    applies = raw.get("applies_to", []) or []
                    if not rule_ings or any(ai.lower() in rule_ings for ai in applies):
                        rules.append(r)
                rules = rules[:3]
        except Exception as e:
            log(f"RAG retrieval failed (continuing without RAG): {e}")

    recipes_block = "\n".join(format_recipe(r) for r in recipes) if recipes else "(No relevant recipes retrieved.)"
    rules_block = "\n".join(format_rule(r) for r in rules) if rules else "(No specific cautions retrieved.)"
    comparisons_block = "\n".join(format_pair(p) for p in comparisons) if comparisons else "(No comparison retrieved.)"

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder("history"),
        ("human", "{input}"),
    ])

    llm = ChatGroq(model=CHEF_MODEL, temperature=CHEF_TEMPERATURE, api_key=GROQ_API_KEY)
    chain = prompt | llm

    # Build LangChain history messages (exclude accidental duplicate of current message at end)
    lc_history = []
    trimmed = history[:]
    if trimmed and trimmed[-1].get("role") == "user" and trimmed[-1].get("content") == query:
        trimmed = trimmed[:-1]
    for m in trimmed[-8:]:
        content = m.get("content", "")
        if not content:
            continue
        if m.get("role") == "user":
            lc_history.append(HumanMessage(content=content))
        else:
            lc_history.append(AIMessage(content=content))

    inputs = {
        "lang_instruction": language_instruction(user_language),
        "recipes_block": recipes_block,
        "rules_block": rules_block,
        "comparisons_block": comparisons_block,
        "history": lc_history,
        "input": query,
    }
    return chain, inputs


def chat(query: str, debug: bool = False, history: Optional[List[dict]] = None, session_id: Optional[str] = None) -> str:
    chain, inputs = _prepare_chat(query, debug=debug, history=history)
    resp = chain.invoke(inputs)
    answer = resp.content if isinstance(resp.content, str) else str(resp.content)
    return answer.strip()


async def chat_async(query: str, debug: bool = False, history: Optional[List[dict]] = None, session_id: Optional[str] = None) -> str:
    history = history or []
    recent_context = "\n".join([f"{m['role']}: {m['content'][:200]}" for m in history[-4:]])
    intent = await router_extract_async(query, recent_context=recent_context)
    chain, inputs = await asyncio.to_thread(_prepare_chat, query, debug, history, intent)
    resp = await chain.ainvoke(inputs)
    answer = resp.content if isinstance(resp.content, str) else str(resp.content)
    return answer.strip()
