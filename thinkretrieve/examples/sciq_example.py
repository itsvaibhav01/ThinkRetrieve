#!/usr/bin/env python3
"""ThinkRetrieve on a real dataset: SciQ (science multiple-choice QA).

Builds the example bank from SciQ's *training* split (question + supporting
explanation) and evaluates on the test split. Demonstrates the full loop:
index a dataset  ->  reason with retrieval  ->  score.

    pip install "thinkretrieve[faiss]" datasets
    # a chat model, e.g. Ollama:  ollama pull qwen3:4b

    python sciq_example.py --limit 30
"""
from __future__ import annotations

import argparse
from datasets import load_dataset

from thinkretrieve import ThinkRetrieve, FaissRetriever, OpenAICompatBackend, ThinkRetrieveConfig


def build_bank(n_bank: int) -> FaissRetriever:
    train = load_dataset("allenai/sciq", split="train")
    examples = []
    for row in train.select(range(min(n_bank, len(train)))):
        support = (row["support"] or "").strip()
        if not support:
            continue  # keep only entries that carry a worked explanation
        solution = f"{support}\nAnswer: {row['correct_answer']}."
        examples.append((row["question"], solution))
    print(f"indexing {len(examples)} SciQ training examples (E5, CPU)...")
    return FaissRetriever.from_examples(examples, encoder="intfloat/e5-base-v2")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3:4b")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--bank-size", type=int, default=3000)
    args = ap.parse_args()

    bank = build_bank(args.bank_size)
    backend = OpenAICompatBackend(model=args.model, base_url=args.base_url)
    tr = ThinkRetrieve(backend, bank,
                       ThinkRetrieveConfig(think_budget=2048, max_insertions=3))

    test = load_dataset("allenai/sciq", split="test")
    correct = 0
    for i, row in enumerate(test.select(range(args.limit))):
        gold = row["correct_answer"].strip().lower()
        q = (f"{row['question']}\nOptions: {row['correct_answer']}, "
             f"{row['distractor1']}, {row['distractor2']}, {row['distractor3']}.\n"
             f"Answer with the correct option.")
        res = tr.run(q)
        hit = gold in res.answer.lower()
        correct += hit
        print(f"[{i+1}/{args.limit}] {'OK ' if hit else 'MISS'}  "
              f"acc={correct/(i+1):.0%}  ({len(res.retrievals)} retrievals)")

    print(f"\nSciQ accuracy: {correct}/{args.limit} = {correct/args.limit:.1%}")


if __name__ == "__main__":
    main()
