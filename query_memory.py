import asyncio
import sys
import os
from dotenv import load_dotenv

# Force load the .env so OpenRouter API keys work
load_dotenv()
sys.path.insert(0, os.path.abspath("src"))

from react_agent.graphs.aios_agent.graph_memory import get_graph_memory_context

async def query_db(query):
    # This invokes the actual PageRank algorithm against the SQLite database!
    print(f"\\n🧠 Applying PageRank logic for query: '{query}'")
    
    res = await get_graph_memory_context(query_text=query, user_id="test_user_hugo")
    
    print("\\n===========================================")
    print("         RETRIEVED NARRATIVE CONTEXT       ")
    print("===========================================")
    if res:
        print(res)
    else:
        print("No heavily weighted edges found for this query.")
    print("===========================================\\n")

if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "What are the core design principles of the red house?"
    asyncio.run(query_db(q))