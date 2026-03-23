import asyncio
import json
import os
import sys
import time
from uuid import uuid4
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

# Force load the .env so OpenRouter API keys work
load_dotenv()
sys.path.insert(0, os.path.abspath("src"))

from react_agent.graphs.aios_agent.graph_memory import (
    flatten_messages, 
    extract_tool_entities, 
    extract_entities_cheap,
    generate_episode_summary, 
    _ensure_db, 
    _db_write_episode, 
    _update_in_process_graph, 
    _MAX_ENTITIES
)

async def ingest_batch():
    with open("poe_conversations.json", "r", encoding="utf-8") as f:
        data = json.load(f)
        
    user_id = "test_user_hugo"
    
    # Ingesting the first 5 conversations for testing
    batch = data[:5]
    print(f"Total Database: {len(data)} conversations found.")
    print(f"Ingesting a batch of {len(batch)} conversations for testing...")
    
    await _ensure_db()
    
    for i, conv in enumerate(batch):
        messages = [HumanMessage(content=m["text"]) for m in conv.get("messages", []) if len(m.get("text","")) > 10]
        if not messages:
            continue
        
        raw_text = flatten_messages(messages)
        title = conv.get('title', 'Unknown')
        print(f"\\n[{i+1}/{len(batch)}] Ingesting... Length: {len(raw_text)} chars")
        
        tool_entities = extract_tool_entities(messages)
        
        llm_entities = await extract_entities_cheap(raw_text)
        all_entities = list(set(tool_entities + llm_entities))[:_MAX_ENTITIES]
        
        summary = await generate_episode_summary(raw_text)
        
        ep_id = f"ep:{uuid4()}"
        now = time.time()
        
        await _db_write_episode(ep_id, user_id, now, summary, raw_text, all_entities)
        _update_in_process_graph(user_id, ep_id, now, all_entities)
        
        print(f"  -> Extracted {len(all_entities)} entities: {all_entities[:5]}...")
        # encode summary safely to prevent windows console crash on emojis
        safe_summary = summary.encode('ascii', 'ignore').decode('ascii') if summary else "None"
        print(f"  -> Summary: {safe_summary}")
        
        await asyncio.sleep(1)

    print("\\nBatch ingestion complete! Graph memory updated.")

if __name__ == "__main__":
    asyncio.run(ingest_batch())