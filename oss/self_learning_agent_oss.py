"""
Self-Learning AI Agent — Open-Source Version (Mem0 Self-Hosted)

Based on Dave Ebbelaar's tutorial:
"How to Build Self-Learning AI Agents (Python Tutorial)"
https://www.youtube.com/watch?v=ynhl8KjjS3Y

This agent uses Mem0 with a local Qdrant vector store for long-term memory.
Run `docker compose up -d` first to start Qdrant.

Usage:
    pip install -r requirements.txt
    docker compose up -d
    python oss/self_learning_agent_oss.py
"""

import logging
import os

from mem0 import Memory
from dotenv import load_dotenv

# --------------------------------------------------------------
# Logging configuration
# --------------------------------------------------------------

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)
logger = logging.getLogger("self_learning_agent_oss")

load_dotenv(".env")

# --------------------------------------------------------------
# Configuration
# --------------------------------------------------------------

# Vector store config (Qdrant)
vector_config = {
    "provider": "qdrant",
    "config": {
        "host": os.getenv("QDRANT_HOST", "localhost"),
        "port": int(os.getenv("QDRANT_PORT", 6333)),
    },
}

# LLM config
llm_config = {
    "provider": "openai",
    "config": {
        "api_key": os.getenv("OPENAI_API_KEY"),
        "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
    },
}

# Embedder config
embedder_config = {
    "provider": "openai",
    "config": {
        "api_key": os.getenv("OPENAI_API_KEY"),
        "model": os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
    },
}

# --------------------------------------------------------------
# Initialize Mem0 with local configuration
# --------------------------------------------------------------

config = {
    "vector_store": vector_config,
    "llm": llm_config,
    "embedder": embedder_config,
}

logger.info("Initializing Mem0 with local Qdrant (host=%s, port=%s)",
            vector_config["config"]["host"], vector_config["config"]["port"])
logger.info("LLM model: %s", llm_config["config"]["model"])
logger.info("Embedder model: %s", embedder_config["config"]["model"])

memory = Memory.from_config(config)

USER_ID = os.getenv("AGENT_USER_ID", "default_user")

logger.info("Mem0 initialized successfully (user_id=%s)", USER_ID)


def chat(message: str, user_id: str = USER_ID) -> str:
    """Chat with the self-learning agent using local Mem0."""

    logger.info("=" * 60)
    logger.info("NEW CHAT TURN (user_id=%s)", user_id)
    logger.info("User message: %s", message)

    # 1. Add new conversation to memory
    # This triggers the two-phase pipeline: extraction + update
    logger.debug("Step 1: Adding conversation to Mem0 (extraction + update pipeline)...")
    add_result = memory.add(messages=[{"role": "user", "content": message}], user_id=user_id)
    logger.info("Mem0 add result: %s", add_result)

    # Log extracted facts
    if isinstance(add_result, dict):
        results = add_result.get("results", [])
        logger.info("Mem0 extracted %d memories:", len(results))
        for i, m in enumerate(results, 1):
            action = m.get("event", "ADD") if isinstance(m, dict) else "ADD"
            mem_text = m.get("memory", m) if isinstance(m, dict) else str(m)
            logger.info("  [%d] %s: %s", i, action, mem_text)

    # 2. Search for relevant memories
    logger.debug("Step 2: Searching Mem0 for relevant memories...")
    related_memories = memory.search(query=message, user_id=user_id)
    logger.info("Mem0 search result: %s", related_memories)

    memories_list = related_memories.get("memories", []) if isinstance(related_memories, dict) else []
    logger.info("Found %d relevant memories:", len(memories_list))
    for i, m in enumerate(memories_list, 1):
        logger.info("  [%d] %s", i, m.get("memory", m) if isinstance(m, dict) else m)

    memory_context = "\n".join(
        f"- {m.get('memory', m) if isinstance(m, dict) else m}" for m in memories_list
    ) if memories_list else "No previous memories found."

    # 3. Build system prompt with memory context
    system_prompt = f"""You are a helpful AI assistant with long-term memory.
You remember facts about the user from previous conversations.

Relevant memories about the user:
{memory_context}

Use these memories to provide personalized, context-aware responses."""

    logger.debug("Step 3: System prompt built with %d memories in context", len(memories_list))

    # 4. Generate response
    from openai import OpenAI
    openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    logger.debug("Step 4: Calling OpenAI (%s) for response generation...", model)
    response = openai_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message},
        ],
    )
    assistant_reply = response.choices[0].message.content
    logger.info("Agent reply: %s", assistant_reply)

    logger.info("Chat turn complete.")
    logger.info("=" * 60)

    return assistant_reply


def get_all_memories(user_id: str = USER_ID):
    """Retrieve all stored memories for a user."""
    logger.debug("Retrieving all memories for user_id=%s", user_id)
    result = memory.get_all(user_id=user_id)
    memories = result.get("memories", []) if isinstance(result, dict) else result
    logger.info("Total stored memories for %s: %d", user_id, len(memories))
    for i, m in enumerate(memories, 1):
        logger.info("  [%d] %s", i, m.get("memory", m) if isinstance(m, dict) else m)
    return result


def delete_all_memories(user_id: str = USER_ID):
    """Delete all memories for a user (reset)."""
    logger.warning("Deleting all memories for user_id=%s", user_id)
    print("To clear memories with the open-source version,")
    print("stop the application and delete the Qdrant storage volume.")
    return None


# --------------------------------------------------------------
# Interactive CLI
# --------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  Self-Learning AI Agent (Open-Source / Local Qdrant)")
    print("=" * 60)
    print("Based on Dave Ebbelaar's video tutorial.")
    print("Ensure Qdrant is running: docker compose up -d")
    print("Type 'quit' to exit, 'memories' to list all memories.")
    print("-" * 60)

    while True:
        user_input = input("\nYou: ").strip()

        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if user_input.lower() == "memories":
            mems = get_all_memories()
            print("\nStored memories:")
            results = mems.get("memories", []) if isinstance(mems, dict) else mems
            for m in results:
                print(f"  - {m.get('memory', m) if isinstance(m, dict) else m}")
            continue

        if not user_input:
            continue

        reply = chat(user_input)
        print(f"\nAgent: {reply}")