# Code Review: `graph_memory.py` (V2 Architecture)

This document contains the structural and performance code review for `graph_memory.py`. Please implement the following fixes.

## 🚨 1. Critical Logic Bug: Stale Temporal Decay in Long-Lived Processes
**Issue:** The temporal decay design assumes decay is applied at load time (`load_graph_from_db`). However, the loaded `nx.DiGraph` is cached indefinitely in `_graph_cache[user_id]`. If the server runs for weeks, a memory ingested today will be assigned a weight of `1.0` and stay in memory as `1.0` *forever*, completely defeating the temporal decay equation (`W = e^(-λ * Δt)`). 
**Fix:** 
- Evict/invalidate the `_graph_cache` periodically, OR
- Dynamically recalculate the edge weights right before running PPR if the graph is older than a certain threshold.
- Alternatively, wrap `_graph_cache` with a TTL (e.g., using `cachetools.TTLCache(maxsize=1000, ttl=3600)`).

## 🐢 2 & 3. Performance Bottleneck & Async Anti-Pattern: LLM Client Instantiation
**Issue:** `_get_llm_client()` instantiates a new synchronous `OpenAI()` client on *every single request*. This destroys HTTP request connection pooling (forcing new DNS/TCP/TLS handshakes every time) adding 200–500ms latency. Furthermore, wrapping a synchronous client in `asyncio.get_event_loop().run_in_executor(...)` with `wait_for` is an async anti-pattern; if it times out, the thread is abandoned but the HTTP request still consumes background resources.
**Fix:** 
- Switch to `AsyncOpenAI`.
- Instantiate the client **globally as a singleton** (just like `_DB_PATH` and `logger`).
- Use native `await _llm_client.chat.completions.create(...)` with a `timeout` argument instead of `run_in_executor`.

## 🧠 4. Node Normalization / Case Sensitivity Risk
**Issue:** While Regex Tier 1 correctly lower-cases emails, ensure you consistently lowercase/normalize other deterministic extractions (unless `_slug()` is explicitly called). E.g., phone numbers are normalized to digits, which is safe, but be rigorous with all entity string matching to avoid split nodes.

## 🗑️ 5. Potential Memory Leak: Unbounded Cache
**Issue:** `_graph_cache: dict[str, nx.DiGraph]` has no eviction policy. In a multi-user environment, this will grow unboundedly and cause an Out-Of-Memory (OOM) crash because `nx.DiGraph` instances are memory-heavy.
**Fix:** Add a basic LRU cache limiter to `_graph_cache`.

## 👍 Do NOT change these (Working perfectly):
1. **PPR Fallback:** Falling back to the `--top 5` most recent chronological episode nodes instead of doing a standard PageRank.
2. **CPU-bound offloading:** Throwing `nx.pagerank` into `run_in_executor` inside `get_graph_memory_context` (Matrix operations freeze the async event loop).
3. **Fire-and-forget ingestion:** `ingest_episode_background` correctly abstracts the slow LLM processing out of the critical agent loop.