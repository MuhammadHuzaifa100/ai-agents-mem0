# Self-Learning AI Agents with Mem0

This project is inspired by Dave Ebbelaar's video tutorial:
["How to Build Self-Learning AI Agents (Python Tutorial)"](https://www.youtube.com/watch?v=ynhl8KjjS3Y)

## Quick summary

The agents in this project can remember things from conversation to conversation — like a user's favorite color, name, or preferences. Instead of being stateless (forgetting everything each time), they use the Mem0 memory layer to store and retrieve facts over time.

Two ways to run it:

| Version | What it uses | Good if |
|---------|-------------|---------|
| **Cloud** | Mem0's hosted service | You want to get running instantly without managing servers |
| **Open-Source** | Local Qdrant vector store | You prefer running everything on your own machine |

## Why this project exists

I built this after watching Dave's tutorial. The goal was to have an AI agent that actually remembers — not just during one session, but across days, weeks, or even months. Useful for:

- A personal assistant that recalls your preferences
- A coding buddy that remembers your project setup
- Any app where context matters over time

## Getting started

### 1. Prerequisites

- Python 3.11 or newer
- An OpenAI API key (sign up at https://platform.openai.com/)
- (Optional) A Mem0 Cloud API key if you want the hosted version — sign up at https://app.mem0.ai/
- Docker (only needed for the open-source local version)

### 2. Install

```bash
# Clone or download this project
cd ai-agents-mem0

# Create a virtual environment (highly recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install what you need
pip install -r requirements.txt

# Copy the example environment file and fill in your keys
cp .env.example .env
# Edit .env and add at minimum: OPENAI_API_KEY
# If using cloud: also add MEM0_API_KEY
```

### 3. Choose your version

**Cloud version** (quickest):

```bash
python cloud/self_learning_agent_cloud.py
```

**Open-source version** (runs locally):

```bash
# Start Qdrant (the memory database)
docker compose up -d

# Then run the agent
python oss/self_learning_agent_oss.py
```

## How it feels to use it

Once running, you'll see an interactive prompt. Try these:

```
You: My favorite color is blue.
Agent: Got it! I'll remember that your favorite color is blue.

You: What's my favorite color?
Agent: Your favorite color is blue.
```

Or over multiple sessions the agent builds up a small knowledge base about you — what you like, your name, things you've mentioned before.

## How it works (the short version)

1. You say something → the agent stores key facts
2. Next time, it searches its memory for relevant facts
3. It uses those facts to give more personalized answers

Under the hood it uses a two-phase pipeline:
- **Extraction**: figures out what's worth remembering
- **Update**: decides whether to add, keep, or discard each fact

It only stores the important stuff — not every message you've ever sent.

## Project layout

```
ai-agents-mem0/
├── README.md
├── requirements.txt
├── .env.example
├── docker-compose.yml
├── main.py
├── cloud/           # Mem0 Cloud version
│   └── self_learning_agent_cloud.py
├── oss/             # Open-source local version
│   └── self_learning_agent_oss.py
└── tests/           # Basic tests
```

## Getting help

- Mem0 docs: https://docs.mem0.ai
- Dave's channel: https://www.youtube.com/@daveebbelaar
- This project's tests can be run with: `python -m pytest -q`

## License

MIT — free to use and modify.