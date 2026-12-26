#!/usr/bin/env python3
"""
Amit Chef — FastAPI backend (LangChain + Groq RAG).

Endpoints:
  GET  /                  -> chat UI
  POST /chat              -> {session_id, message} -> assistant reply
  POST /pantry/suggest    -> pantry ingredients -> ranked recipe suggestions
  GET  /chat/{session_id} -> message history
  DELETE /chat/{session_id} -> delete session
  GET  /sessions          -> list recent sessions
  POST /chat/title        -> generate short title
  GET  /health            -> health check
"""
import asyncio
import json
import logging
import os
import re
import secrets
import uuid
from typing import List, Literal, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, Response, JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel
import psycopg2
from psycopg2.extras import RealDictCursor

logger = logging.getLogger("amit-chef")

load_dotenv()

APP_USERNAME = os.getenv("APP_USERNAME")
APP_PASSWORD = os.getenv("APP_PASSWORD")
basic_auth = HTTPBasic()

PG = dict(
    host=os.getenv("PG_HOST", "localhost"),
    port=int(os.getenv("PG_PORT", "5433")),
    user=os.getenv("PG_USER", "amitchef"),
    password=os.getenv("PG_PASSWORD"),
    dbname=os.getenv("PG_DB", "amit_chef"),
)

app = FastAPI(title="Amit Chef — Nepali + Indian AI Chef")


def require_auth(credentials: HTTPBasicCredentials = Depends(basic_auth)):
    if not APP_USERNAME or not APP_PASSWORD or APP_PASSWORD.startswith("replace_"):
        raise HTTPException(status_code=503, detail="Application credentials are not configured")
    username_ok = secrets.compare_digest(
        credentials.username.encode("utf-8"), APP_USERNAME.encode("utf-8")
    )
    password_ok = secrets.compare_digest(
        credentials.password.encode("utf-8"), APP_PASSWORD.encode("utf-8")
    )
    if not (username_ok and password_ok):
        raise HTTPException(
            status_code=401,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": "Basic"},
        )


def get_conn():
    if not PG["password"]:
        raise RuntimeError("PG_PASSWORD must be set")
    return psycopg2.connect(**PG, cursor_factory=RealDictCursor)


def db_execute(sql, params=(), fetch=False, fetchone=False, commit=False):
    conn = get_conn()
    try:
        with conn.cursor() as cur:
            cur.execute(sql, params)
            result = cur.fetchone() if fetchone else (cur.fetchall() if fetch else None)
            if commit:
                conn.commit()
        return result
    finally:
        conn.close()


async def db_execute_async(sql, params=(), fetch=False, fetchone=False, commit=False):
    return await asyncio.to_thread(
        db_execute, sql, params, fetch=fetch, fetchone=fetchone, commit=commit
    )


class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


class ChatResponse(BaseModel):
    session_id: str
    message: str
    created_at: str


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    created_at: str


class PantryRequest(BaseModel):
    ingredients: str
    meal_type: Literal["any", "breakfast", "lunch", "dinner", "snack", "dessert"] = "any"
    use_only: bool = False


class PantrySuggestion(BaseModel):
    id: str
    name: Optional[str] = None
    name_en: Optional[str] = None
    cuisine: str
    region: Optional[str] = None
    course: Optional[str] = None
    prep_time_mins: Optional[int] = None
    cook_time_mins: Optional[int] = None
    total_time_mins: Optional[int] = None
    ingredient_count: int
    match_count: int
    match_ratio: float
    matched_ingredients: List[str]
    missing_ingredients: List[str]


class PantryResponse(BaseModel):
    ingredients: List[str]
    meal_type: Literal["any", "breakfast", "lunch", "dinner", "snack", "dessert"]
    suggestions: List[PantrySuggestion]


@app.get("/", response_class=HTMLResponse, dependencies=[Depends(require_auth)])
async def root():
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "index.html")
    with open(html_path, encoding="utf-8") as f:
        return f.read()


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(require_auth)])
async def chat(req: ChatRequest, request: Request):
    session_id = req.session_id or str(uuid.uuid4())
    message = (req.message or "").strip()
    if not message:
        raise HTTPException(status_code=400, detail="message is required")

    # Fetch previous history BEFORE inserting current message (clean context)
    history_rows = await db_execute_async(
        "SELECT role, content FROM chat_messages WHERE session_id = %s ORDER BY created_at ASC",
        (session_id,),
        fetch=True,
    )
    history = [dict(r) for r in history_rows] if history_rows else []

    # Persist user message
    user_row = await db_execute_async(
        "INSERT INTO chat_messages (session_id, role, content) VALUES (%s, 'user', %s) RETURNING id",
        (session_id, message),
        commit=True,
        fetchone=True,
    )
    user_msg_id = user_row["id"] if user_row else None

    from query_layer import chat_async as chef_chat
    generation = asyncio.create_task(
        chef_chat(message, debug=False, history=history, session_id=session_id)
    )
    try:
        while not generation.done():
            await asyncio.wait((generation,), timeout=0.1)
            if await request.is_disconnected():
                generation.cancel()
                await asyncio.gather(generation, return_exceptions=True)
                if user_msg_id:
                    await db_execute_async(
                        "DELETE FROM chat_messages WHERE id = %s", (user_msg_id,), commit=True
                    )
                return Response(status_code=499)
        reply = generation.result()
    except asyncio.CancelledError:
        generation.cancel()
        await asyncio.gather(generation, return_exceptions=True)
        raise
    except Exception as e:
        if not generation.done():
            generation.cancel()
            await asyncio.gather(generation, return_exceptions=True)
        # remove orphaned user message on failure
        if user_msg_id:
            try:
                await db_execute_async(
                    "DELETE FROM chat_messages WHERE id = %s", (user_msg_id,), commit=True
                )
            except Exception:
                pass
        logger.exception("chef chat failed")
        raise HTTPException(status_code=500, detail="Sorry, something went wrong while generating a reply. Please try again.")

    row = await db_execute_async(
        "INSERT INTO chat_messages (session_id, role, content) VALUES (%s, 'assistant', %s) "
        "RETURNING id, created_at",
        (session_id, reply),
        commit=True,
        fetchone=True,
    )

    return ChatResponse(session_id=session_id, message=reply, created_at=str(row["created_at"]))


@app.get("/chat/{session_id}", response_model=List[MessageOut], dependencies=[Depends(require_auth)])
async def get_history(session_id: str):
    rows = await db_execute_async(
        "SELECT id, role, content, created_at FROM chat_messages "
        "WHERE session_id = %s ORDER BY created_at ASC",
        (session_id,),
        fetch=True,
    )
    return [{**dict(r), "created_at": str(r["created_at"])} for r in rows]


@app.delete("/chat/{session_id}", dependencies=[Depends(require_auth)])
async def delete_session(session_id: str):
    await db_execute_async("DELETE FROM chat_messages WHERE session_id = %s", (session_id,), commit=True)
    return {"status": "deleted"}


@app.get("/sessions", dependencies=[Depends(require_auth)])
async def list_sessions():
    rows = await db_execute_async(
        """
        WITH session_stats AS (
            SELECT session_id, count(*) AS msg_count, max(created_at) AS last_active
            FROM chat_messages
            GROUP BY session_id
        ),
        first_user_message AS (
            SELECT DISTINCT ON (session_id) session_id, content
            FROM chat_messages
            WHERE role = 'user'
            ORDER BY session_id, created_at ASC, id ASC
        )
        SELECT first_user_message.session_id, first_user_message.content,
               session_stats.msg_count, session_stats.last_active
        FROM first_user_message
        JOIN session_stats USING (session_id)
        ORDER BY session_stats.last_active DESC, first_user_message.session_id
        LIMIT 20
        """,
        fetch=True,
    )
    result = []
    for r in rows:
        first_msg = (r["content"] or "").strip()
        title = first_msg[:50] + ("…" if len(first_msg) > 50 else "")
        result.append({
            "session_id": r["session_id"],
            "title": title,
            "msg_count": r["msg_count"],
            "last_active": str(r["last_active"]),
        })
    return result


@app.post("/chat/title", dependencies=[Depends(require_auth)])
async def generate_title(req: ChatRequest):
    msg = (req.message or "").strip()
    if not msg:
        return {"title": "New Chat"}
    # Simple clean title (avoid extra LLM call)
    title = re.sub(r"\s+", " ", msg).strip()[:60]
    return {"title": title}


@app.post(
    "/pantry/suggest",
    response_model=PantryResponse,
    dependencies=[Depends(require_auth)],
)
async def suggest_pantry_recipes(req: PantryRequest):
    raw_ingredients = req.ingredients.strip()
    if not raw_ingredients:
        raise HTTPException(status_code=400, detail="Enter the ingredients you have")
    if len(raw_ingredients) > 500:
        raise HTTPException(status_code=413, detail="Ingredient list must be 500 characters or less")

    from query_layer import extract_ingredients_from_query, retrieve_pantry_recipes

    ingredients = extract_ingredients_from_query(raw_ingredients)
    if not ingredients:
        raise HTTPException(
            status_code=422,
            detail="No supported ingredients were recognized. Try common ingredient names, separated by commas.",
        )

    suggestions = await asyncio.to_thread(
        retrieve_pantry_recipes,
        ingredients,
        meal_type=req.meal_type,
        use_only=req.use_only,
    )
    return PantryResponse(
        ingredients=ingredients,
        meal_type=req.meal_type,
        suggestions=suggestions,
    )


@app.get("/health")
async def health():
    checks = {"status": "ok", "postgres": "unknown", "ollama": "unknown", "groq": "unknown"}
    # Postgres
    try:
        await db_execute_async("SELECT 1", fetchone=True)
        checks["postgres"] = "ok"
    except Exception as e:
        checks["postgres"] = "error"
        checks["status"] = "degraded"
        logger.warning("health postgres check failed: %s", e)
    # Ollama
    try:
        def check_ollama_model():
            from urllib.request import urlopen
            ollama_host = os.getenv("OLLAMA_HOST", "localhost")
            ollama_port = os.getenv("OLLAMA_PORT", "11434")
            with urlopen(f"http://{ollama_host}:{ollama_port}/api/tags", timeout=3) as response:
                tags = json.loads(response.read().decode("utf-8"))
            model_names = {model.get("name") for model in tags.get("models", [])}
            return os.getenv("OLLAMA_MODEL", "embeddinggemma:latest") in model_names

        if await asyncio.to_thread(check_ollama_model):
            checks["ollama"] = "ok"
        else:
            checks["ollama"] = "model_missing"
            checks["status"] = "degraded"
    except Exception as e:
        checks["ollama"] = "error"
        checks["status"] = "degraded"
        logger.warning("health ollama check failed: %s", e)
    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key and not groq_key.startswith("replace_"):
        checks["groq"] = "configured"
    else:
        checks["groq"] = "missing_key"
        checks["status"] = "degraded"
    status_code = 200 if checks["status"] == "ok" else 503
    return JSONResponse(content=checks, status_code=status_code)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
