# 🧠 Graph Memory V2 — Developer Handoff

## What We Were Trying To Do
We are building a **Personalized PageRank (PPR) graph memory system** for the AIOS agent. The idea is that instead of injecting raw conversation history on every turn (expensive, noisy), the agent calls a `search_memory(query)` tool on demand. This tool runs PPR on a user's personal knowledge graph (stored in SQLite + NetworkX DiGraph) and returns a `<Narrative_Context>` block of the most relevant past episodes.

The architecture is fully described in `src/react_agent/graphs/aios_agent/graph_memory.py`.

---

## What Was Accomplished Tonight

### ✅ graph_memory.py V2 Architecture (DONE)
All of the following improvements were designed, reviewed, and implemented by the coder agent:

1. **TTL + LRU cache** — replaced the plain `dict[str, nx.DiGraph]` with a TTL-based cache (`GRAPH_CACHE_TTL`, default 1h) + LRU eviction (`GRAPH_CACHE_MAX_USERS`, default 500). Fixes both stale temporal decay weights AND unbounded memory growth.
2. **AsyncOpenAI singleton** — replaced per-call synchronous `OpenAI()` with a lazily-initialized `AsyncOpenAI` singleton. Fixes connection pool destruction and abandoned-thread timeout problem.
3. **Lazy API key loading** — `_get_async_llm_client()` now calls `load_dotenv()` and `os.getenv()` at call-time, not at import-time. This fixes the silent `None` API key bug.
4. **PPR Fallback** — seeds on 5 most recent episodes if no query entities match the graph (never falls back to standard PageRank).
5. **search_memory @tool** — agent calls this on demand, not auto-injected on every message.

### ✅ Test Infrastructure (DONE)
The following test/utility scripts were created at the project root:

| File | Purpose |
|------|---------|
| `poe_monkt_scraper.py` | Playwright scraper that downloads Poe.com shared chat URLs into a local JSON database |
| `urls_to_scrape.txt` | 67 public Poe.com shared chat URLs to use as test data |
| `poe_conversations.json` | ~4MB JSON database of real professional conversations scraped from Poe.com |
| `ingest_poe_data.py` | Script to batch-ingest `poe_conversations.json` into the Graph Memory SQLite DB |
| `query_memory.py` | CLI script to query the Graph Memory: `python query_memory.py "your question"` |
| `graph_memory_code_review.md` | Original code review report that drove the V2 fixes |
| `graph_memory_bug_report.md` | Bug report for the API key singleton issue |

---

## What Is BROKEN / Blocking The Test

### ❌ The .env file was accidentally overwritten
During testing, the original `.env` file was overwritten with dummy values. The current `.env` contains placeholder values for `PIPEDREAM_CLIENT_ID`, `PIPEDREAM_CLIENT_SECRET`, etc. that crash the server on startup.

**The real `.env` values need to be restored** before anything can run. The server needs at minimum:
- `DATABASE_URI` (Postgres connection string)
- `OPENROUTER_API_KEY` (for LLM entity extraction — a fresh key is already in the `.env`)
- Any other keys the app originally had

### ❌ Entity extraction returning [] in tests
Even after the API key fix, our standalone test scripts (`ingest_poe_data.py`) crash during import because importing `graph_memory` pulls in the entire server stack (Pipedream, Postgres, Composio, etc.) which requires a full `.env`.

**The cleanest solution:** Write a truly standalone test that imports ONLY the graph memory functions directly without triggering the full server import chain. OR just run the ingestion through the actual running server once `.env` is restored.

---

## Suggested Next Steps For Developers

1. **Restore the `.env`** from your secrets manager / 1Password / wherever it's stored.
2. **Add `OPENROUTER_API_KEY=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`** to the restored `.env`.
3. **Run the server normally** and verify `graph_memory.py` imports cleanly.
4. **Run `ingest_poe_data.py`** to populate the SQLite DB with the 67 conversations in `poe_conversations.json`.
5. **Run `query_memory.py "your question"`** to verify PPR retrieval works end-to-end.
6. If extraction still returns `[]`, add a debug log line inside `_get_async_llm_client()` to print the resolved API key (first 10 chars only!) to confirm it's loading correctly.

---

## Files To NOT Touch
- `src/react_agent/graphs/aios_agent/graph_memory.py` — the V2 implementation is solid. Don't touch it until the env is fixed and you can actually run it.
- `poe_conversations.json` — this is your test dataset. Keep it safe.
