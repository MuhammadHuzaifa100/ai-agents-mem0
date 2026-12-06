# Self-Learning AI Agents with Mem0

Based on Dave Ebbelaar's tutorial:
[How to Build Self-Learning AI Agents (Python Tutorial)](https://www.youtube.com/watch?v=ynhl8KjjS3Y)

## What is this?

This project implements **self-learning AI agents** — AI systems that can remember facts,
preferences, and context across conversations using the [Mem0](https://mem0.ai) memory layer.

Unlike traditional stateless chatbots, these agents:

- **Extract** key facts from conversations automatically
- **Store** them in a vector database (Qdrant or Mem0 Cloud)
- **Retrieve** relevant memories when answering new queries
- **Update** or **delete** memories when information changes or contradicts

## Architecture

```
User Message
    │
    ▼
┌─────────────────┐
│  Mem0 add()     │  ← Two-phase pipeline
│  ┌───────────┐  │
│  │ Extraction  │  │  LLM extracts facts from conversation
│  └───────────┘  │
│  ┌───────────┐  │
│  │   Update   │  │  Compare with existing memories
│  └───────────┘  │  → ADD / UPDATE / DELETE / NONE
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Vector Store    │  Qdrant (local) or Mem0 Cloud
│  (embeddings)    │
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  Mem0 search()  │  Semantic search for relevant memories
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  LLM (OpenAI)   │  Generate response with memory context
└─────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.11+
- OpenAI API key (get one at https://platform.openai.com/api-keys)
- (Optional) Mem0 Cloud API key (get one at https://app.mem0.ai/)
- Docker (for open-source version with Qdrant)

### Installation

```bash
# 1. Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
cp .env.example .env
# Edit .env and add your API keys
```

### Cloud Version (Mem0 Cloud)

```bash
# Just run it
python cloud/self_learning_agent_cloud.py
```

### Open-Source Version (Local Qdrant)

```bash
# 1. Start Qdrant
docker compose up -d

# 2. Run the agent
python oss/self_learning_agent_oss.py
```

## Usage

### Interactive CLI

Both versions provide an interactive CLI:

```
You: Hi, I'm Alex. I love sci-fi movies and Python programming.
Agent: Hello Alex! I've noted your interests in sci-fi movies and Python programming...

You: What do you know about me?
Agent: Based on our conversations, I know you're Alex and you enjoy sci-fi movies and Python programming.

You: memories
Stored memories:
  - User's name is Alex
  - User loves sci-fi movies
  - User is interested in Python programming

You: quit
Goodbye!
```

### Python API

```python
from cloud.self_learning_agent_cloud import chat, get_all_memories

# Chat with the agent
reply = chat("My favorite color is blue", user_id="user123")
print(reply)

# Get all memories
memories = get_all_memories(user_id="user123")
print(memories)
```

## How It Works

### 1. Adding Memories (Two-Phase Pipeline)

When you call `memory.add(messages)`:

1. **Extraction Phase**: An LLM extracts key facts from the conversation
   - Personal preferences, details, plans, activities, etc.
   - Facts are structured into JSON format

2. **Update Phase**: New facts are compared with existing memories
   - **ADD**: Create new memory entries
   - **UPDATE**: Modify existing memories (preserving IDs)
   - **DELETE**: Remove contradicted memories
   - **NONE**: No changes if information already present

### 2. Retrieving Memories

Memories can be retrieved three ways:

```python
# Semantic search
memory.search(query="What do you know about me?", user_id="user123")

# Get all memories
memory.get_all(user_id="user123")

# Get by ID
memory.get(memory_id)
```

### 3. Memory Management

Mem0 automatically handles:
- **Deduplication**: Avoids storing duplicate facts
- **Contradiction resolution**: Updates or deletes when facts change
- **Semantic search**: Finds relevant memories using embeddings

## Configuration

### Mem0 Cloud

| Variable | Description |
|----------|-------------|
| `MEM0_API_KEY` | Mem0 Cloud API key |
| `OPENAI_API_KEY` | OpenAI API key |
| `OPENAI_MODEL` | Model to use (default: gpt-4o-mini) |

### Open-Source (Qdrant)

| Variable | Description |
|----------|-------------|
| `QDRANT_HOST` | Qdrant host (default: localhost) |
| `QDRANT_PORT` | Qdrant port (default: 6333) |
| `OPENAI_API_KEY` | OpenAI API key (for LLM + embeddings) |

## Key Concepts

### Memory vs. Model Training

| Memory | Training |
|--------|----------|
| Stores information for retrieval | Changes model weights |
| Underlying model doesn't change | Model is permanently updated |
| Fast, reversible, per-user | Slow, expensive, global |
| Uses vector database | Requires GPU training |

### Two-Phase Memory Pipeline

1. **Extraction**: Captures key facts from conversations
2. **Update**: Manages the knowledge base intelligently

### Selective Memory Formation

Mem0 stores only critical information, not entire conversation chunks:
- ✅ "User prefers dark mode"
- ✅ "User is learning Python"
- ❌ Raw conversation transcript

## Project Structure

```
ai-agents-mem0/
├── README.md
├── requirements.txt
├── .env.example
├── docker-compose.yml
├── main.py
├── cloud/
│   └── self_learning_agent_cloud.py   # Mem0 Cloud version
├── oss/
│   └── self_learning_agent_oss.py     # Open-source version
└── tests/
```

## Resources

- [Mem0 Documentation](https://docs.mem0.ai)
- [Mem0 Research](https://mem0.ai/research)
- [Dave Ebbelaar's YouTube Channel](https://www.youtube.com/@daveebbelaar)
- [Original Video](https://www.youtube.com/watch?v=ynhl8KjjS3Y)
- [Dave's AI Cookbook (GitHub)](https://github.com/daveebbelaar/ai-cookbook/tree/main/knowledge/mem0)

## License

MIT