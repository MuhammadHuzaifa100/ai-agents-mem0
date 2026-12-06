"""
Self-Learning AI Agent — Cloud Version (Mem0 Cloud)

Based on Dave Ebbelaar's tutorial:
"How to Build Self-Learning AI Agents (Python Tutorial)"
https://www.youtube.com/watch?v=ynhl8KjjS3Y

This agent uses Mem0 Cloud for long-term memory, enabling it to remember
facts, preferences, and context across conversations.

Usage:
    python cloud/self_learning_agent_cloud.py
"""

import logging
import os

from mem0 import MemoryClient
from openai import OpenAI
from dotenv import load_dotenv

# --------------------------------------------------------------
# Logging configuration
# --------------------------------------------------------------

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
)
logger = logging.getLogger("self_learning_agent_cloud")

load_dotenv(".env")

# --------------------------------------------------------------
# Initialize clients
# --------------------------------------------------------------

openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
mem0_client = MemoryClient(api_key=os.getenv("MEM0_API_KEY"))

USER_ID = os.getenv("AGENT_USER_ID", "default_user")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

logger.info("Initialized Mem0 Cloud client (user_id=%s, model=%s)", USER_ID, MODEL)


def chat(message: str, user_id: str = USER_ID) -> str:
    """Chat with the self-learning agent. Memories are stored and retrieved automatically."""

    logger.info("=" * 60)
    logger.info("NEW CHAT TURN (user_id=%s)", user_id)
    logger.info("User message: %s", message)

    # 1. Retrieve relevant memories for this user
    logger.debug("Step 1: Retrieving relevant memories from Mem0 Cloud...")
    memories = mem0_client.search(message, user_id=user_id)
    memory_results = memories.get("results", [])

    logger.info("Retrieved %d memories from Mem0:", len(memory_results))
    for i, m in enumerate(memory_results, 1):
        logger.info("  [%d] %s", i, m.get("memory", m))

    memory_context = "\n".join(
        f"- {m.get('memory', m)}" for m in memory_results
    )

    # 2. Build the system prompt with memory context
    system_prompt = f"""You are a helpful AI assistant with long-term memory.
You remember facts about the user from previous conversations.

Relevant memories about the user:
{memory_context if memory_context else "No previous memories found."}

Use these memories to provide personalized, context-aware responses.
If the user shares new information, acknowledge it and remember it."""

    logger.debug("Step 2: System prompt built with %d memories in context", len(memory_results))

    # 3. Generate response using OpenAI
    logger.debug("Step 3: Calling OpenAI (%s) for response generation...", MODEL)
    response = openai_client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message},
        ],
    )
    assistant_reply = response.choices[0].message.content
    logger.info("Agent reply: %s", assistant_reply)

    # 4. Store the conversation in memory for future retrieval
    logger.debug("Step 4: Storing conversation in Mem0 Cloud (extraction + update pipeline)...")
    store_result = mem0_client.add(
        [
            {"role": "user", "content": message},
            {"role": "assistant", "content": assistant_reply},
        ],
        user_id=user_id,
    )

    # Log what Mem0 extracted and stored
    stored_memories = store_result.get("results", []) if isinstance(store_result, dict) else []
    logger.info("Mem0 extraction result: %d memories processed", len(stored_memories))
    for i, m in enumerate(stored_memories, 1):
        action = m.get("event", "ADD") if isinstance(m, dict) else "ADD"
        mem_text = m.get("memory", m) if isinstance(m, dict) else str(m)
        logger.info("  [%d] %s: %s", i, action, mem_text)

    logger.info("Chat turn complete.")
    logger.info("=" * 60)

    return assistant_reply


def get_all_memories(user_id: str = USER_ID):
    """Retrieve all stored memories for a user."""
    logger.debug("Retrieving all memories for user_id=%s", user_id)
    result = mem0_client.get_all(user_id=user_id)
    memories = result.get("results", []) if isinstance(result, dict) else result
    logger.info("Total stored memories for %s: %d", user_id, len(memories))
    for i, m in enumerate(memories, 1):
        logger.info("  [%d] %s", i, m.get("memory", m) if isinstance(m, dict) else m)
    return result


def delete_all_memories(user_id: str = USER_ID):
    """Delete all memories for a user (reset)."""
    logger.warning("Deleting all memories for user_id=%s", user_id)
    result = mem0_client.delete_all(user_id=user_id)
    logger.info("All memories deleted for %s", user_id)
    return result


# --------------------------------------------------------------
# Interactive CLI
# --------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 60)
    print("  Self-Learning AI Agent (Cloud / Mem0 Cloud)")
    print("=" * 60)
    print("Type 'quit' to exit, 'memories' to list all memories, 'reset' to clear memories.")
    print("-" * 60)

    while True:
        user_input = input("\nYou: ").strip()

        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        if user_input.lower() == "memories":
            mems = get_all_memories()
            print("\nStored memories:")
            results = mems.get("results", []) if isinstance(mems, dict) else mems
            for m in results:
                print(f"  - {m.get('memory', m) if isinstance(m, dict) else m}")
            continue

        if user_input.lower() == "reset":
            delete_all_memories()
            print("All memories cleared.")
            continue

        if not user_input:
            continue

        reply = chat(user_input)
        print(f"\nAgent: {reply}")