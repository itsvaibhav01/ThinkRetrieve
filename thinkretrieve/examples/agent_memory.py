#!/usr/bin/env python3
"""Procedural memory for an agent: the bank grows as the agent solves tasks.

Standard agent memory stores *facts* ("the user prefers dark mode").
ThinkRetrieve's bank is *procedural* memory: solved tasks with their worked
solutions. When a new task arrives, the agent recalls how it solved similar
tasks before — mid-reasoning, exactly when it's about to go wrong.

    pip install "thinkretrieve[faiss]"
"""

from thinkretrieve import FaissRetriever, OpenAICompatBackend, ThinkRetrieve

# Start with whatever you have — even a handful of seed examples.
memory = FaissRetriever.from_examples([
    ("Refund request older than 30 days, digital goods",
     "Policy: digital goods are refundable within 14 days only. Steps: "
     "1) check purchase date 2) if >14d, offer store credit at 50% "
     "3) escalate to T2 if customer disputes."),
])

backend = OpenAICompatBackend(model="qwen3:4b",
                              base_url="http://localhost:11434/v1")
agent = ThinkRetrieve(backend, memory)

# --- the agent loop -----------------------------------------------------------
task = "Customer bought an e-book 45 days ago and wants a refund. What do we do?"
result = agent.run(task)
print(result.answer)

# --- the learning step --------------------------------------------------------
# After a human (or a verifier) confirms the outcome was correct, the agent
# remembers HOW it solved this task. Next similar task retrieves it mid-thought.
verified_ok = True
if verified_ok:
    new_id = memory.add(task, result.answer)
    print(f"memorized as example #{new_id}; bank now has {len(memory)} solutions")

memory.save("agent_procedural_memory")  # persists across sessions
