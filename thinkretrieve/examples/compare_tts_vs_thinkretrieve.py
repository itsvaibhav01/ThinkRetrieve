#!/usr/bin/env python3
"""Run the comparison yourself: long thinking vs. ThinkRetrieve, one command.

Indexes GSM8K's training solutions, then answers GSM8K test questions four
ways with the SAME model and the SAME thinking budget:

  1. plain          — just query the model (standard thinking, no forcing)
  2. rag            — standard RAG: top-1 example PREPENDED to the prompt
  3. tts            — long thinking ("Wait, let me think again" budget forcing)
  4. thinkretrieve  — same loop as tts, but each rethink injects the most
                      similar solved example retrieved from the index

and prints the side-by-side result table.

    pip install "thinkretrieve[faiss]" datasets boto3 python-dotenv

    # Amazon Bedrock (uses your AWS credentials / .env):
    python compare_tts_vs_thinkretrieve.py --backend bedrock \
        --model qwen.qwen3-32b-v1:0

    # or any local/hosted OpenAI-compatible server (Ollama shown):
    python compare_tts_vs_thinkretrieve.py --backend openai \
        --model qwen3:4b --base-url http://localhost:11434/v1

Notes: 25 questions by default (--limit). Results are checkpointed to
./ab_results_<arm>.json after every question, so interrupted runs resume.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from thinkretrieve import FaissRetriever, ThinkRetrieve, ThinkRetrieveConfig

BANK_DIR = Path("gsm8k_bank")


# ----------------------------------------------------------------- grading --
def gold_answer(gsm8k_answer: str) -> float:
    return float(gsm8k_answer.split("####")[-1].strip().replace(",", ""))


def predicted_answer(text: str):
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    pool = boxed if boxed else [text]
    numbers = re.findall(r"-?\d[\d,]*\.?\d*", pool[-1])
    if not numbers:
        return None
    try:
        return float(numbers[-1].replace(",", ""))
    except ValueError:
        return None


# ------------------------------------------------------------------- setup --
def make_backend(args):
    if args.backend == "bedrock":
        from thinkretrieve.backends.bedrock import BedrockConverseBackend

        try:  # optional: pick up AWS keys from a local .env
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass
        return BedrockConverseBackend(model_id=args.model, region=args.region)
    from thinkretrieve import OpenAICompatBackend

    return OpenAICompatBackend(
        model=args.model, base_url=args.base_url, api_key=args.api_key
    )


def build_bank(n_bank: int) -> FaissRetriever:
    if (BANK_DIR / "bank.faiss").exists():
        print(f"index: loading existing bank from ./{BANK_DIR}")
        return FaissRetriever.load(str(BANK_DIR))
    from datasets import load_dataset

    print(f"index: embedding {n_bank} GSM8K training solutions (E5, CPU) ...")
    train = load_dataset("openai/gsm8k", "main", split="train")
    examples = [(row["question"], row["answer"]) for row in train.select(range(n_bank))]
    retriever = FaissRetriever.from_examples(examples, encoder="intfloat/e5-base-v2")
    retriever.save(str(BANK_DIR))
    print(f"index: saved to ./{BANK_DIR} ({len(retriever)} examples)")
    return retriever


# --------------------------------------------------------------------- run --
ARMS = ("plain", "rag", "tts", "thinkretrieve")


def arm_setup(arm, questions, retriever, budget):
    """Returns (questions, retriever, config) for one arm — all share `budget`."""
    single = dict(interim_answer_tokens=256, answer_max_tokens=768)
    if arm == "plain":
        cfg = ThinkRetrieveConfig(think_budget=budget, min_seg=budget,
                                  max_insertions=0, **single)
        return questions, None, cfg
    if arm == "rag":
        cfg = ThinkRetrieveConfig(think_budget=budget, min_seg=budget,
                                  max_insertions=0, **single)
        augmented = []
        for idx, q, gold in questions:
            hits = retriever.retrieve(q, "", k=1)
            prompt = (f"Here is a similar solved problem for reference:\n\n"
                      f"Problem: {hits[0].question}\nSolution: {hits[0].solution}\n\n"
                      f"Now solve this problem:\n{q}") if hits else q
            augmented.append((idx, prompt, gold))
        return augmented, None, cfg
    cfg = ThinkRetrieveConfig(think_budget=budget, min_seg=max(512, budget // 2),
                              max_insertions=3, **single)
    return questions, (retriever if arm == "thinkretrieve" else None), cfg


def run_arm(name, backend, retriever, questions, config):
    out = Path(f"ab_results_{name}.json")
    rows = {r["idx"]: r for r in json.loads(out.read_text())} if out.exists() else {}
    tr = ThinkRetrieve(backend, retriever, config)
    for idx, question, gold in questions:
        if idx in rows:
            continue
        t0 = time.time()
        result = tr.run(question)
        pred = predicted_answer(result.answer)
        rows[idx] = {
            "idx": idx,
            "correct": pred is not None and abs(pred - gold) < 1e-6,
            "pred": pred,
            "gold": gold,
            "thinking_tokens": result.thinking_tokens_used,
            "retrievals": len(result.retrievals),
            "seconds": round(time.time() - t0, 1),
        }
        done = list(rows.values())
        acc = sum(r["correct"] for r in done) / len(done)
        print(f"  [{name}] {len(done)}/{len(questions)}  running acc {acc:.0%}  "
              f"({rows[idx]['seconds']}s, {rows[idx]['retrievals']} retrievals)")
        out.write_text(json.dumps(sorted(rows.values(), key=lambda r: r["idx"])))
    return list(rows.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["bedrock", "openai"], default="openai")
    parser.add_argument("--model", default="qwen3:4b")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--limit", type=int, default=25, help="test questions")
    parser.add_argument("--bank-size", type=int, default=4000)
    parser.add_argument("--budget", type=int, default=2048)
    args = parser.parse_args()

    from datasets import load_dataset

    test = load_dataset("openai/gsm8k", "main", split="test")
    questions = [
        (i, row["question"], gold_answer(row["answer"]))
        for i, row in enumerate(test.select(range(args.limit)))
    ]

    retriever = build_bank(args.bank_size)
    backend = make_backend(args)

    results = {}
    for i, arm in enumerate(ARMS, 1):
        print(f"\n== arm {i}/{len(ARMS)}: {arm}  (thinking budget {args.budget}) ==")
        arm_questions, arm_retriever, config = arm_setup(
            arm, questions, retriever, args.budget
        )
        results[arm] = run_arm(arm, backend, arm_retriever, arm_questions, config)

    def acc(rows):
        return sum(r["correct"] for r in rows) / len(rows)

    def toks(rows):
        return sum(r["thinking_tokens"] for r in rows) / len(rows)

    labels = {"plain": "plain query", "rag": "standard RAG (prepended)",
              "tts": "long thinking (TTS)", "thinkretrieve": "ThinkRetrieve"}
    print("\n" + "=" * 62)
    print(f"{'':26s}{'accuracy':>10s}{'thinking tok/q':>16s}{'retr/q':>8s}")
    for arm in ARMS:
        rows = results[arm]
        retr = (f"{sum(r['retrievals'] for r in rows)/len(rows):.1f}"
                if arm == "thinkretrieve" else "—")
        print(f"{labels[arm]:26s}{acc(rows):>10.0%}{toks(rows):>16.0f}{retr:>8s}")
    print("=" * 62)
    delta = acc(results["thinkretrieve"]) - acc(results["tts"])
    print(f"Δ over long thinking: {delta:+.0%} on {len(questions)} GSM8K questions "
          f"(same model, same thinking budget)")


if __name__ == "__main__":
    main()
