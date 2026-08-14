#!/usr/bin/env python3
"""The simplest possible ThinkRetrieve program.

    pip install "thinkretrieve[faiss]"

Point `backend` at any OpenAI-compatible server. Easiest is Ollama:
    ollama pull qwen3:4b      # then it serves on http://localhost:11434/v1
"""
from thinkretrieve import ThinkRetrieve, FaissRetriever, OpenAICompatBackend

# 1) A bank of solved examples = (question, worked solution) pairs.
#    In real use you'd load thousands (a dataset, your docs, past tickets).
bank = FaissRetriever.from_examples([
    ("A jacket costs $120 and is discounted 25%. Final price?",
     "Discount = 0.25 * 120 = 30. Final price = 120 - 30 = 90. Answer: $90"),
    ("What is 15% of 80?",
     "15% of 80 = 0.15 * 80 = 12. Answer: 12"),
    ("A number increased by 20% gives 60. Find the number.",
     "x * 1.2 = 60, so x = 60 / 1.2 = 50. Answer: 50"),
])

# 2) Any chat model (local or hosted).
backend = OpenAICompatBackend(model="qwen3:4b",
                              base_url="http://localhost:11434/v1")

# 3) Reason with mid-thought retrieval.
tr = ThinkRetrieve(backend, bank)
result = tr.run("A phone costs $250 after a 20% discount. What was the original price?")

print(result.answer)
print(f"\n({len(result.retrievals)} example(s) retrieved mid-thought, "
      f"{result.thinking_tokens_used} thinking tokens)")
