#!/usr/bin/env python3
"""Run the complete ThinkRetrieve loop without a model, dataset, or API key.

This is an execution smoke test, not a quality benchmark. The scripted backend
stands in for an LLM so a new user can verify installation and observe a
retrieved worked example being injected into the reasoning trace.

From the repository root:

    python -m pip install -e ./thinkretrieve
    python thinkretrieve/examples/offline_dummy.py
"""

from thinkretrieve import Example, ThinkRetrieve, ThinkRetrieveConfig
from thinkretrieve.backends.base import ThinkingBackend
from thinkretrieve.types import ThinkStep


class ScriptedBackend(ThinkingBackend):
    """A deterministic backend implementing the same interface as a chat API."""

    def think(self, question: str, trace: str, max_tokens: int) -> ThinkStep:
        if not trace:
            return ThinkStep(
                text="A 20% discount means the sale price is 80% of the original.",
                natural_stop=True,
                tokens=16,
            )
        return ThinkStep(
            text=" Using the retrieved pattern: 250 / 0.8 = 312.5.",
            natural_stop=True,
            tokens=14,
        )

    def interim_answer(self, question: str, trace: str, max_tokens: int) -> str:
        return "The sale price is 80% of the original price."

    def final_answer(self, question: str, trace: str, max_tokens: int) -> str:
        return "$312.50"


class TinyRetriever:
    """Return one in-memory worked example; no FAISS or encoder is required."""

    example = Example(
        id=0,
        question="An item costs $80 after a 20% discount. Original price?",
        solution="The sale price is 0.8 of the original, so 80 / 0.8 = 100.",
    )

    def retrieve(
        self,
        question: str,
        interim_answer: str = "",
        k: int = 1,
        exclude_ids=frozenset(),
    ):
        return [] if self.example.id in exclude_ids else [self.example][:k]


def main() -> None:
    config = ThinkRetrieveConfig(
        think_budget=512,
        min_seg=64,
        max_insertions=1,
        interim_answer_tokens=32,
        answer_max_tokens=32,
    )
    result = ThinkRetrieve(ScriptedBackend(), TinyRetriever(), config).run(
        "A phone costs $250 after a 20% discount. What was the original price?"
    )

    print("Final answer:", result.answer)
    print("Retrievals:", len(result.retrievals))
    print("\nThinking trace (the retrieved example appears in the middle):\n")
    print(result.think_trace)


if __name__ == "__main__":
    main()
