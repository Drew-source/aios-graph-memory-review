"""Personalized PageRank (PPR) graph memory for the AIOS agent.

Architecture (per MEMORY_SPEC_V2.md):

  Ingest path (background, fire-and-forget):
    LangChain messages → EntityExtractor (regex + cheap LLM) →
    Episode node + Entity nodes + weighted edges → SQLite + in-process DiGraph

  Query path (on-demand tool call):
    Agent calls search_memory(query) → EntityExtractor → PPR seed dict →
    nx.pagerank(personalization=seed) → top-K Episode summaries →
    <Narrative_Context> block returned to agent

Key design decisions from MEMORY_SPEC.md / V2:
  - The user is NOT a node in the graph (no ego node — destroys topology)
  - Temporal decay is applied at graph LOAD time, not write time
  - Fallback: seed on 5 most recent Episodes, NEVER fall back to standard PageRank
  - Two-tier entity extraction: deterministic regex (free) then cheap LLM
  - Query is a @tool the agent calls on demand, NOT auto-injected on every turn
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import time
import unicodedata
from typing import Any
from uuid import uuid4

import aiosqlite
import networkx as nx
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Environment-variable configuration
# ---------------------------------------------------------------------------
_DB_PATH = os.getenv("GRAPH_MEMORY_DB_PATH", "./graph_memory_data/memory.db")
_LLM_MODEL = os.getenv("GRAPH_MEMORY_LLM_MODEL", "google/gemini-2.0-flash")
_LLM_API_KEY = (
    os.getenv("GRAPH_MEMORY_LLM_API_KEY")
    or os.getenv("OPENROUTER_API_KEY")
    or os.getenv("OPENAI_API_KEY")
)
_LLM_API_BASE = os.getenv(
    "GRAPH_MEMORY_LLM_API_BASE", "https://openrouter.ai/api/v1"
)
_LAMBDA = float(os.getenv("GRAPH_MEMORY_LAMBDA", "0.05"))   # decay rate λ
_TOP_K = int(os.getenv("GRAPH_MEMORY_TOP_K", "5"))
_ALPHA = float(os.getenv("GRAPH_MEMORY_ALPHA", "0.85"))
_MAX_ENTITIES = 20   # cap per episode to prevent dilution

# Cache TTL: reload user graph from DB after this many seconds so temporal
# decay weights don't go stale in long-lived server processes.
_GRAPH_CACHE_TTL = int(os.getenv("GRAPH_MEMORY_CACHE_TTL", "3600"))  # default 1 h
# Max number of user graphs to keep in memory (LRU eviction beyond this limit).
_GRAPH_CACHE_MAX_USERS = int(os.getenv("GRAPH_MEMORY_CACHE_MAX_USERS", "500"))

# Shared mem0 env guard — same flag used by MemoryManager
_MEMORY_DISABLED = os.getenv("AIOS_MEMORY_DISABLED", "false").lower() == "true"

# ---------------------------------------------------------------------------
# Async LLM client — singleton with connection pool (fixes per-call instantiation)
# ---------------------------------------------------------------------------

_async_llm_client = None  # type: ignore[assignment]


def _get_async_llm_client():
    """Return the module-level AsyncOpenAI singleton, creating it on first call.

    API keys are read at first-call time (not import time) so that .env is
    guaranteed to be loaded by the server runner before the client is created.
    """
    from dotenv import load_dotenv; load_dotenv()  # ensure .env is loaded

    global _async_llm_client
    if _async_llm_client is None:
        try:
            from openai import AsyncOpenAI

            # Read fresh at call-time, not from import-time constants
            api_key = (
                os.getenv("GRAPH_MEMORY_LLM_API_KEY")
                or os.getenv("OPENROUTER_API_KEY")
                or os.getenv("OPENAI_API_KEY")
            )
            api_base = os.getenv(
                "GRAPH_MEMORY_LLM_API_BASE", "https://openrouter.ai/api/v1"
            )

            _async_llm_client = AsyncOpenAI(
                api_key=api_key,
                base_url=api_base,
            )
        except ImportError:
            _async_llm_client = None
    return _async_llm_client


# ---------------------------------------------------------------------------
# In-process graph cache with TTL + LRU eviction
# ---------------------------------------------------------------------------

# Cache entry: (nx.DiGraph, load_timestamp_seconds)
_graph_cache: dict[str, tuple[nx.DiGraph, float]] = {}
# Insertion-order tracking for LRU eviction (user_id → last-access time)
_graph_cache_access: dict[str, float] = {}


def _cache_get(user_id: str) -> nx.DiGraph | None:
    """Return cached graph if present and not expired, else None."""
    entry = _graph_cache.get(user_id)
    if entry is None:
        return None
    graph, loaded_at = entry
    if time.time() - loaded_at > _GRAPH_CACHE_TTL:
        # TTL expired — evict so caller reloads from DB with fresh decay weights
        _graph_cache.pop(user_id, None)
        _graph_cache_access.pop(user_id, None)
        return None
    _graph_cache_access[user_id] = time.time()
    return graph


def _cache_set(user_id: str, graph: nx.DiGraph) -> None:
    """Store graph in cache, evicting LRU entry if over capacity."""
    if user_id not in _graph_cache and len(_graph_cache) >= _GRAPH_CACHE_MAX_USERS:
        # Evict the least-recently accessed entry
        lru_user = min(_graph_cache_access, key=_graph_cache_access.__getitem__)
        _graph_cache.pop(lru_user, None)
        _graph_cache_access.pop(lru_user, None)
    _graph_cache[user_id] = (graph, time.time())
    _graph_cache_access[user_id] = time.time()

# ---------------------------------------------------------------------------
# SQLite helpers
# ---------------------------------------------------------------------------

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS episodes (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    timestamp_utc REAL NOT NULL,
    summary TEXT,
    raw_text TEXT,
    source TEXT
);

CREATE TABLE IF NOT EXISTS edges (
    episode_id TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    weight REAL NOT NULL,
    PRIMARY KEY (episode_id, entity_id),
    FOREIGN KEY (episode_id) REFERENCES episodes(id)
);

CREATE INDEX IF NOT EXISTS idx_edges_episode ON edges(episode_id);
CREATE INDEX IF NOT EXISTS idx_episodes_user ON episodes(user_id);
"""


async def _ensure_db() -> None:
    """Create the DB file and schema if they don't exist."""
    db_dir = os.path.dirname(_DB_PATH)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    async with aiosqlite.connect(_DB_PATH) as db:
        await db.executescript(_SCHEMA_SQL)
        await db.commit()


async def _db_write_episode(
    ep_id: str,
    user_id: str,
    timestamp: float,
    summary: str | None,
    raw_text: str,
    entity_ids: list[str],
) -> None:
    """Persist one episode and its entity edges to SQLite."""
    async with aiosqlite.connect(_DB_PATH) as db:
        await db.execute(
            "INSERT OR REPLACE INTO episodes "
            "(id, user_id, timestamp_utc, summary, raw_text, source) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (ep_id, user_id, timestamp, summary, raw_text, "conversation"),
        )
        await db.executemany(
            "INSERT OR REPLACE INTO edges (episode_id, entity_id, weight) "
            "VALUES (?, ?, ?)",
            [(ep_id, eid, 1.0) for eid in entity_ids],  # weight=1.0 at t=0
        )
        await db.commit()


async def _db_load_user_graph_rows(user_id: str) -> list[tuple[str, str, float]]:
    """Return all (episode_id, entity_id, ep_timestamp) rows for a user."""
    async with aiosqlite.connect(_DB_PATH) as db:
        async with db.execute(
            "SELECT e.id, ed.entity_id, e.timestamp_utc "
            "FROM episodes e JOIN edges ed ON e.id = ed.episode_id "
            "WHERE e.user_id = ?",
            (user_id,),
        ) as cursor:
            return await cursor.fetchall()


async def _db_fetch_summaries(
    ep_ids: list[str], user_id: str
) -> list[dict[str, Any]]:
    """Fetch summary + timestamp for a list of episode IDs."""
    if not ep_ids:
        return []
    placeholders = ",".join("?" * len(ep_ids))
    async with aiosqlite.connect(_DB_PATH) as db:
        async with db.execute(
            f"SELECT id, timestamp_utc, summary FROM episodes "
            f"WHERE id IN ({placeholders}) AND user_id = ? "
            f"ORDER BY timestamp_utc ASC",
            (*ep_ids, user_id),
        ) as cursor:
            rows = await cursor.fetchall()
    return [
        {
            "id": r[0],
            "timestamp": time.strftime("%Y-%m-%d %H:%M", time.gmtime(r[1])),
            "summary": r[2] or "(no summary)",
        }
        for r in rows
    ]


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def load_graph_from_db(
    rows: list[tuple[str, str, float]],
    now: float,
    lam: float = _LAMBDA,
) -> nx.DiGraph:
    """Build a weighted DiGraph from DB rows, applying temporal decay.

    Temporal decay formula: W = e^(-λ * Δt)  where Δt = days elapsed.
    Decay is applied at load time so DB rows never need updating.
    """
    G = nx.DiGraph()
    for ep_id, entity_id, ep_timestamp in rows:
        delta_days = (now - ep_timestamp) / 86400
        weight = math.exp(-lam * delta_days)
        G.add_edge(ep_id, entity_id, weight=weight)
        G.nodes[ep_id]["timestamp"] = ep_timestamp
    return G


def _update_in_process_graph(
    user_id: str,
    ep_id: str,
    timestamp: float,
    entity_ids: list[str],
    lam: float = _LAMBDA,
) -> None:
    """Add a new episode and its edges to the in-process cache.

    If the cache entry is missing or expired, the next query will reload from
    DB. We only patch the live graph when it's already warm to avoid a wasted
    reload on the ingest path.
    """
    G = _cache_get(user_id)
    if G is None:
        # Graph not cached (or TTL expired) — skip patch; next query reloads from DB
        return
    for eid in entity_ids:
        delta_days = (time.time() - timestamp) / 86400
        weight = math.exp(-lam * delta_days)
        G.add_edge(ep_id, eid, weight=weight)
    G.nodes[ep_id]["timestamp"] = timestamp
    # Refresh the load timestamp so a fresh ingest resets the TTL clock
    _cache_set(user_id, G)


async def get_user_graph(user_id: str) -> nx.DiGraph:
    """Return the DiGraph for user_id, loading from DB if not cached or TTL expired."""
    G = _cache_get(user_id)
    if G is not None:
        return G
    try:
        await _ensure_db()
        rows = await _db_load_user_graph_rows(user_id)
        G = load_graph_from_db(rows, time.time())
    except Exception as e:
        logger.warning(f"Failed to load graph for {user_id}: {e}")
        G = nx.DiGraph()
    _cache_set(user_id, G)
    return G


# ---------------------------------------------------------------------------
# PPR algorithm
# ---------------------------------------------------------------------------

def run_ppr(
    G: nx.DiGraph,
    seed_entities: list[str],
    alpha: float = _ALPHA,
) -> dict[str, float]:
    """Run Personalized PageRank seeded on the given entity nodes.

    Fallback: if no seed entities match the graph, seed on the 5 most recent
    Episode nodes.  NEVER falls back to standard PageRank (would return
    globally central nodes like the user's home address or phone number).

    Args:
        G: User's DiGraph (Episode → Entity edges)
        seed_entities: Entity IDs extracted from the current query
        alpha: Teleportation rate back to seed nodes (0.85 = Circle 1 / core)

    Returns:
        Dict of {node_id: ppr_score}
    """
    if G.number_of_nodes() == 0:
        return {}

    # Filter seed to nodes that actually exist in the graph
    valid_seeds = [e for e in seed_entities if e in G]

    if not valid_seeds:
        # Fallback: 5 most recent Episode nodes — walk from the present backward
        episode_nodes = [n for n in G.nodes if n.startswith("ep:")]
        if not episode_nodes:
            return {}
        valid_seeds = sorted(
            episode_nodes,
            key=lambda n: G.nodes[n].get("timestamp", 0),
            reverse=True,
        )[:5]

    personalization = {e: 1.0 / len(valid_seeds) for e in valid_seeds}

    try:
        return nx.pagerank(
            G,
            alpha=alpha,
            personalization=personalization,
            weight="weight",
            max_iter=100,
        )
    except nx.PowerIterationFailedConvergence:
        logger.warning("PPR failed to converge, returning empty scores")
        return {}


# ---------------------------------------------------------------------------
# Entity extraction — Tier 1: deterministic regex
# ---------------------------------------------------------------------------

_EMAIL_RE = re.compile(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}")
_URL_RE = re.compile(r"https?://[^\s\"'<>]+")
_GDRIVE_ID_RE = re.compile(r"\b([A-Za-z0-9_\-]{33})\b")
_PHONE_RE = re.compile(r"\+?[1-9]\d{7,14}")
_QUERY_ARGS = {"query", "folder_name", "repo_name", "calendar_event_title", "search_query"}

import hashlib


def _slug(text: str) -> str:
    """Lowercase, NFD-normalise, strip non-alphanum to create a stable slug."""
    text = unicodedata.normalize("NFD", text.lower())
    text = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return text[:80]


def _url_hash(url: str) -> str:
    return hashlib.sha256(url.encode()).hexdigest()[:12]


def extract_tool_entities(messages: list[BaseMessage | dict]) -> list[str]:
    """Tier 1: deterministic extraction from ToolMessage content/args.

    Returns typed entity IDs (e.g. 'file:abc123', 'email:foo@bar.com').
    """
    entities: set[str] = set()

    for msg in messages:
        # --- Tool name itself ---
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                name = tc.get("name", "")
                if name:
                    entities.add(f"tool:{_slug(name)}")
                # Interesting keyword args → concept entities
                args = tc.get("args", {}) or {}
                for key, val in args.items():
                    if key in _QUERY_ARGS and isinstance(val, str) and val.strip():
                        entities.add(f"concept:{_slug(val)}")

        # --- ToolMessage content ---
        raw = ""
        if isinstance(msg, ToolMessage):
            content = msg.content
            if isinstance(content, str):
                raw = content
            elif isinstance(content, list):
                raw = " ".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            # Try to parse JSON blobs inside tool results
            try:
                parsed = json.loads(raw)
                raw += " " + json.dumps(parsed)
            except Exception:
                pass
        elif isinstance(msg, dict):
            raw = str(msg.get("content", ""))

        if not raw:
            continue

        for email in _EMAIL_RE.findall(raw):
            entities.add(f"email:{email.lower()}")
        for url in _URL_RE.findall(raw):
            entities.add(f"url:{_url_hash(url)}")
        for gid in _GDRIVE_ID_RE.findall(raw):
            entities.add(f"file:{gid}")
        for phone in _PHONE_RE.findall(raw):
            normalized = re.sub(r"[^0-9+]", "", phone)
            entities.add(f"phone:{normalized}")

    return list(entities)


# ---------------------------------------------------------------------------
# Entity extraction — Tier 2: cheap LLM
# ---------------------------------------------------------------------------

_EXTRACTION_PROMPT = (
    "Extract all proper nouns, project names, specific technologies, "
    "product names, and core concepts from the following text. "
    "Return a flat JSON array of strings only. No explanations.\n\n"
    "Text: {text}"
)


async def extract_entities_cheap(text: str) -> list[str]:
    """Tier 2: LLM extraction of proper nouns / concepts → concept:{slug}.

    Returns [] gracefully if LLM is unavailable or errors out.
    """
    if not text.strip() or not _LLM_API_KEY:
        return []

    client = _get_async_llm_client()
    if client is None:
        return []

    prompt = _EXTRACTION_PROMPT.format(text=text[:3000])  # cap to save tokens

    try:
        resp = await asyncio.wait_for(
            client.chat.completions.create(
                model=_LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=256,
                timeout=5.0,
            ),
            timeout=5.0,
        )
        raw = resp.choices[0].message.content or "[]"
        # Strip markdown fences if present
        raw = re.sub(r"^```[a-z]*\n?|```$", "", raw.strip())
        items = json.loads(raw)
        return [f"concept:{_slug(str(i))}" for i in items if str(i).strip()][:_MAX_ENTITIES]
    except asyncio.TimeoutError:
        logger.debug("Entity extraction LLM timed out, skipping Tier 2")
        return []
    except Exception as e:
        logger.debug(f"Entity extraction LLM failed: {e}")
        return []


# ---------------------------------------------------------------------------
# Episode summary generation
# ---------------------------------------------------------------------------

_SUMMARY_PROMPT = (
    "Summarise the following conversation excerpt in 1–2 sentences. "
    "Be specific about what was discussed or accomplished. No preamble.\n\n"
    "{text}"
)


async def generate_episode_summary(text: str) -> str | None:
    """Generate a 1–2 sentence summary via cheap LLM. Returns None on failure."""
    if not text.strip() or not _LLM_API_KEY:
        return None

    client = _get_async_llm_client()
    if client is None:
        return None

    prompt = _SUMMARY_PROMPT.format(text=text[:4000])

    try:
        resp = await asyncio.wait_for(
            client.chat.completions.create(
                model=_LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=128,
                timeout=8.0,
            ),
            timeout=8.0,
        )
        return (resp.choices[0].message.content or "").strip()
    except Exception as e:
        logger.debug(f"Episode summary generation failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Message flattening
# ---------------------------------------------------------------------------

def flatten_messages(messages: list[BaseMessage | dict]) -> str:
    """Flatten a list of LangChain messages to a plain text string."""
    from react_agent.memory_manager import get_memory_manager
    mm = get_memory_manager()

    role_map = {
        "HumanMessage": "User",
        "AIMessage": "Assistant",
        "SystemMessage": "System",
        "ToolMessage": "Tool",
    }
    parts: list[str] = []
    for msg in messages:
        if isinstance(msg, dict):
            role = msg.get("role", "unknown").capitalize()
            content = str(msg.get("content", ""))
        else:
            role = role_map.get(type(msg).__name__, type(msg).__name__)
            content = mm._coerce_content_to_text(msg.content)
        if content.strip():
            parts.append(f"{role}: {content}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Write path (background ingest)
# ---------------------------------------------------------------------------

def ingest_episode_background(
    messages: list[BaseMessage | dict],
    user_id: str,
) -> None:
    """Fire-and-forget episode ingest. Mirrors MemoryManager.add_memories_background()."""
    if _MEMORY_DISABLED or os.getenv("DISABLE_MEMORY_FOR_TESTS") == "true":
        return

    async def _run() -> None:
        try:
            raw_text = flatten_messages(messages)
            if not raw_text.strip():
                return

            # Tier 1: deterministic extraction (free)
            tool_entities = extract_tool_entities(messages)

            # Tier 2: cheap LLM extraction
            llm_entities = await extract_entities_cheap(raw_text)

            all_entities = list(set(tool_entities + llm_entities))[:_MAX_ENTITIES]

            ep_id = f"ep:{uuid4()}"
            now = time.time()

            # Generate 1–2 sentence summary
            summary = await generate_episode_summary(raw_text)

            # Persist to SQLite (edge weight stored as 1.0; decay applied at load time)
            await _ensure_db()
            await _db_write_episode(ep_id, user_id, now, summary, raw_text, all_entities)

            # Update in-process graph immediately so next query sees this episode
            _update_in_process_graph(user_id, ep_id, now, all_entities)

            logger.info(
                f"✅ Graph memory ingest: ep={ep_id} user={user_id} "
                f"entities={len(all_entities)}"
            )
        except Exception as e:
            logger.error(f"❌ Graph memory ingest failed: {e}")

    try:
        from react_agent.services.background_executor import submit_background_task
        submit_background_task(
            _run(),
            name=f"graphmem-ingest-{user_id}",
            on_error=lambda e: logger.error(f"Graph memory background task error: {e}"),
        )
    except Exception as e:
        logger.error(f"❌ Failed to submit graph memory background task: {e}")


# ---------------------------------------------------------------------------
# Read path (PPR query — called by search_memory tool)
# ---------------------------------------------------------------------------

def get_current_user_id() -> str | None:
    """Pull user_id from the current LangGraph RunnableConfig context."""
    try:
        from langchain_core.runnables import get_config_value
        user_id = get_config_value("user_id")
        return user_id
    except Exception:
        pass
    # Fallback: try LangGraph's context var directly
    try:
        from langgraph.config import get_config
        cfg = get_config()
        auth_user = cfg.get("configurable", {}).get("langgraph_auth_user", {})
        return auth_user.get("identity")
    except Exception:
        return None


@tool
async def search_memory(query: str) -> str:
    """Search your long-term graph memory for narrative context about a person,
    project, topic, or past event. Use this when you need to recall history,
    understand the current state of something, or get context before acting.
    Do NOT call this on every message — only when you genuinely need past context.

    Args:
        query: What you want to remember. E.g. "Project X status",
               "Andrea's preferences", "what happened with the vendor issue"
    """
    user_id = get_current_user_id()
    if not user_id:
        return "Memory unavailable — no user context."

    context = await get_graph_memory_context(
        query_text=query,
        user_id=user_id,
        alpha=_ALPHA,
        top_k=_TOP_K,
    )
    return context or "No relevant memories found."


async def get_graph_memory_context(
    query_text: str,
    user_id: str,
    alpha: float = _ALPHA,
    top_k: int = _TOP_K,
) -> str | None:
    """Run PPR on the user's graph and return a <Narrative_Context> block.

    Returns None if the graph is empty or no relevant episodes are found.
    Called by the search_memory tool on demand.
    """
    if _MEMORY_DISABLED or os.getenv("DISABLE_MEMORY_FOR_TESTS") == "true":
        return None

    try:
        # 1. Extract seed entities from the query (both tiers)
        tool_entities: list[str] = []  # no ToolMessages in a plain query string
        llm_entities = await extract_entities_cheap(query_text)
        seed_entities = list(set(tool_entities + llm_entities))

        # 2. Load user graph (cached in process, refreshed on write)
        G = await get_user_graph(user_id)
        if G.number_of_nodes() == 0:
            return None

        # 3. Run PPR in a thread executor (nx.pagerank is CPU-bound, ~15 ms on 10k nodes)
        loop = asyncio.get_event_loop()
        scores = await asyncio.wait_for(
            loop.run_in_executor(
                None, lambda: run_ppr(G, seed_entities, alpha=alpha)
            ),
            timeout=0.5,
        )

        if not scores:
            return None

        # 4. Take top-K Episode nodes only
        episode_scores = {k: v for k, v in scores.items() if k.startswith("ep:")}
        if not episode_scores:
            return None

        top_episodes = sorted(
            episode_scores, key=episode_scores.__getitem__, reverse=True
        )[:top_k]

        # 5. Fetch summaries, sorted chronologically for narrative coherence
        summaries = await _db_fetch_summaries(top_episodes, user_id)
        if not summaries:
            return None

        lines = "\n".join(
            f"- [{ep['timestamp']} UTC] {ep['summary']}" for ep in summaries
        )
        return f"<Narrative_Context>\n{lines}\n</Narrative_Context>"

    except asyncio.TimeoutError:
        logger.warning("PPR timed out after 0.5 s")
        return None
    except Exception as e:
        logger.warning(f"Graph memory query failed: {e}")
        return None


# ---------------------------------------------------------------------------
# Singleton client (mirrors get_memory_manager() pattern)
# ---------------------------------------------------------------------------

class GraphMemoryClient:
    """Thin façade so call_model.py can import get_graph_memory_client()."""

    def ingest_episode_background(
        self,
        messages: list[BaseMessage | dict],
        user_id: str,
    ) -> None:
        ingest_episode_background(messages, user_id)

    async def get_graph_memory_context(
        self,
        query_text: str,
        user_id: str,
        alpha: float = _ALPHA,
        top_k: int = _TOP_K,
    ) -> str | None:
        return await get_graph_memory_context(query_text, user_id, alpha, top_k)


_client: GraphMemoryClient | None = None


def get_graph_memory_client() -> GraphMemoryClient:
    """Return the module-level singleton GraphMemoryClient."""
    global _client
    if _client is None:
        _client = GraphMemoryClient()
    return _client
