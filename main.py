"""
Self-Learning AI Agents with Mem0
==================================

Based on Dave Ebbelaar's tutorial:
"How to Build Self-Learning AI Agents (Python Tutorial)"
https://www.youtube.com/watch?v=ynhl8KjjS3Y

This project implements self-learning AI agents that can remember facts,
preferences, and context across conversations using the Mem0 memory layer.

Two versions:
1. Cloud  — uses Mem0 Cloud (managed service) — cloud/self_learning_agent_cloud.py
2. OSS    — uses self-hosted Mem0 with local Qdrant — oss/self_learning_agent_oss.py

Quick Start:
    # Cloud version
    pip install -r requirements.txt
    cp .env.example .env
    # Fill in OPENAI_API_KEY and MEM0_API_KEY
    python cloud/self_learning_agent_cloud.py

    # Open-source version
    docker compose up -d
    python oss/self_learning_agent_oss.py
"""

if __name__ == "__main__":
    print("Self-Learning AI Agents with Mem0")
    print("=" * 50)
    print()
    print("Choose a version:")
    print("  1. Cloud  (Mem0 Cloud)  — python cloud/self_learning_agent_cloud.py")
    print("  2. OSS    (Local Qdrant) — docker compose up -d && python oss/self_learning_agent_oss.py")
    print()
    print("See README.md for detailed setup instructions.")