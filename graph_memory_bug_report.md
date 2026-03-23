# Critical Production Bug Report: `graph_memory.py` LLM Client Initialization

## Issue Overview
During real-world graph ingestion testing, the newly architected `_async_llm_client` singleton in `graph_memory.py` is failing silently. All entity extraction and summarization attempts return `[]` and `None` respectively. 

## Root Cause
The `_LLM_API_KEY` global variable is evaluated via `os.getenv` at **import-time** before the environment variables are loaded by the server runner. This results in the `AsyncOpenAI` client being instantiated with an empty or `None` API key. When `extract_entities_cheap` runs, the API rejects the request silently because it lacks authentication.

## Required Fix

Please update the `_get_async_llm_client()` function to guarantee that the environment variables are fresh at the time of instantiation, rather than relying on the file-level constants. 

**Update the function to look exactly like this:**

```python
def _get_async_llm_client():
    from dotenv import load_dotenv; load_dotenv() # Force .env load
    
    global _async_llm_client
    if _async_llm_client is None:
        try:
            from openai import AsyncOpenAI
            
            # Fetch fresh API keys at call-time
            api_key = (
                os.getenv("GRAPH_MEMORY_LLM_API_KEY")
                or os.getenv("OPENROUTER_API_KEY")
                or os.getenv("OPENAI_API_KEY")
            )
            api_base = os.getenv("GRAPH_MEMORY_LLM_API_BASE", "https://openrouter.ai/api/v1")
            
            _async_llm_client = AsyncOpenAI(
                api_key=api_key,
                base_url=api_base,
            )
        except ImportError:
            _async_llm_client = None
    return _async_llm_client
```

This single change ensures the singleton connection pooling remains perfectly intact while guaranteeing valid authentication credentials. Please implement immediately.