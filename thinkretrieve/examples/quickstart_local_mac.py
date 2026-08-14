"""ThinkRetrieve on a Mac with a local model (no GPU server needed).

1. Install a local model server, e.g. Ollama:  https://ollama.com
       ollama pull qwen3:4b
2. pip install "thinkretrieve[faiss]"
3. python quickstart_local_mac.py
"""

from thinkretrieve import (
    FaissRetriever,
    OpenAICompatBackend,
    ThinkRetrieve,
    ThinkRetrieveConfig,
)

# 1) Build an example bank from any solved (question, solution) pairs.
#    In practice: load a few thousand from NuminaMath, your textbook,
#    your internal runbook, past support tickets, ...
solved_examples = [
    (
        "A jacket costs $120 and is discounted by 25%. What is the final price?",
        "Discount = 0.25 * 120 = 30. Final price = 120 - 30 = 90. Answer: $90",
    ),
    (
        "What is 15% of 80?",
        "0.15 * 80 = 12. Answer: 12",
    ),
    (
        "A number is increased by 20% and the result is 60. What was the number?",
        "x * 1.2 = 60, so x = 60 / 1.2 = 50. Answer: 50",
    ),
]

retriever = FaissRetriever.from_examples(
    solved_examples,
    encoder="intfloat/e5-base-v2",  # smaller/faster; paper default is e5-large-v2
)
retriever.save("my_bank")  # later: FaissRetriever.load("my_bank")

# 2) Point at any OpenAI-compatible server (Ollama, LM Studio, mlx_lm.server,
#    llama.cpp, vLLM serve, or a hosted API).
backend = OpenAICompatBackend(
    model="qwen3:4b",
    base_url="http://localhost:11434/v1",
)

# 3) Run: think -> stop -> retrieve similar solved example -> inject -> continue.
tr = ThinkRetrieve(
    backend,
    retriever,
    ThinkRetrieveConfig(think_budget=4096, min_seg=1024, max_insertions=4),
    on_event=lambda name, p: print(f"[{name}] {p}"),
)

result = tr.run("A phone costs $250 after a 20% discount. What was the original price?")
print("\n--- final answer ---")
print(result.answer)
print(f"\n(retrievals: {len(result.retrievals)}, "
      f"thinking tokens: {result.thinking_tokens_used})")
