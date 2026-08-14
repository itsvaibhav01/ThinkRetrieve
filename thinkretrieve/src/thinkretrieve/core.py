"""The ThinkRetrieve loop (Algorithm 1 from the paper).

Interleave a reasoning model's thinking with retrieval: whenever the model
tries to end its reasoning (or thinks too long without stopping), elicit an
interim answer, use (question + interim answer) as a dense retrieval query,
inject the most similar solved example into the thinking trace, and continue.

With ``retriever=None`` the same loop degrades to plain sequential test-time
scaling (budget forcing with a rethink phrase) — the paper's TTS baseline.
"""

from __future__ import annotations

from typing import Callable, Optional, Set

from .backends.base import ThinkingBackend
from .config import ThinkRetrieveConfig
from .types import Example, RetrievalEvent, RunResult

# Injection template — verbatim from the research implementation.
ICE_TEMPLATE = (
    "\n\n"
    "Wait, let me check again. Here is a similar question and its solution. "
    "Looking at this example:\n"
    "{examples}\n"
    "\nNow coming back to the original question, "
    "Here are the key points I can take from example question to solve the "
    "original question:\n"
)

EventCallback = Callable[[str, dict], None]


class ThinkRetrieve:
    """Retrieval-augmented test-time scaling over any :class:`ThinkingBackend`.

    Args:
        backend: LLM backend (OpenAI-compatible, Anthropic, Bedrock, or custom).
        retriever: example bank (e.g. :class:`~thinkretrieve.FaissRetriever`).
            ``None`` gives the sequential-scaling baseline (no retrieval).
        config: loop hyperparameters; defaults follow the paper.
        on_event: optional callback ``(event_name, payload)`` for streaming
            progress: ``think_step``, ``retrieval``, ``injection``, ``answer``.
    """

    def __init__(
        self,
        backend: ThinkingBackend,
        retriever=None,
        config: Optional[ThinkRetrieveConfig] = None,
        on_event: Optional[EventCallback] = None,
    ) -> None:
        self.backend = backend
        self.retriever = retriever
        self.config = config or ThinkRetrieveConfig()
        self.on_event = on_event

    def _emit(self, name: str, payload: dict) -> None:
        if self.on_event is not None:
            self.on_event(name, payload)

    def run(self, question: str) -> RunResult:
        cfg = self.config
        trace = ""
        tokens_used = 0
        insertions = 0
        steps = 0
        zero_progress = 0
        tokens_since_stop = 0
        used_ids: Set[int] = set()
        retrievals = []

        while tokens_used < cfg.think_budget and steps < cfg.max_steps:
            chunk_budget = min(cfg.min_seg, cfg.think_budget - tokens_used)
            step = self.backend.think(question, trace, chunk_budget)
            steps += 1
            trace += step.text
            tokens_used += step.tokens
            tokens_since_stop += step.tokens
            self._emit(
                "think_step",
                {
                    "step": steps,
                    "tokens": step.tokens,
                    "natural_stop": step.natural_stop,
                    "tokens_used": tokens_used,
                },
            )

            # No-progress guard: two consecutive empty chunks ends the loop.
            if step.tokens == 0 and not step.text.strip():
                zero_progress += 1
                if zero_progress >= 2:
                    break
                continue
            zero_progress = 0

            remaining = cfg.think_budget - tokens_used
            forced = (
                not step.natural_stop
                and tokens_since_stop >= cfg.force_retrieve_every_tokens
            )

            if (
                (step.natural_stop or forced)
                and remaining > 0
                and insertions < cfg.max_insertions
            ):
                trace, injected = self._insert_ice(
                    question, trace, steps, forced, used_ids, retrievals
                )
                tokens_used += self.backend.count_tokens(injected)
                insertions += 1
                tokens_since_stop = 0
            elif step.natural_stop:
                # Model stopped and we can't (or won't) force any further.
                break

        answer = self.backend.final_answer(question, trace, cfg.answer_max_tokens)
        self._emit("answer", {"answer": answer})
        return RunResult(
            answer=answer,
            think_trace=trace,
            retrievals=retrievals,
            steps=steps,
            thinking_tokens_used=tokens_used,
            insertions=insertions,
        )

    # -- internals -----------------------------------------------------------

    def _insert_ice(
        self,
        question: str,
        trace: str,
        step: int,
        forced: bool,
        used_ids: Set[int],
        retrievals: list,
    ):
        """Retrieve an exemplar and inject it; fall back to the rethink phrase."""
        cfg = self.config
        examples: list = []
        interim = ""

        if self.retriever is not None:
            interim = self.backend.interim_answer(
                question, trace, cfg.interim_answer_tokens
            )
            examples = self.retriever.retrieve(
                question,
                interim_answer=interim,
                k=cfg.num_examples,
                exclude_ids=used_ids,
            )
            self._emit(
                "retrieval",
                {
                    "step": step,
                    "interim_answer": interim,
                    "n_examples": len(examples),
                    "forced": forced,
                },
            )

        if examples:
            used_ids.update(ex.id for ex in examples)
            body = "\n\n".join(ex.format(i + 1) for i, ex in enumerate(examples))
            injected = ICE_TEMPLATE.format(examples=body)
            retrievals.append(
                RetrievalEvent(
                    step=step, interim_answer=interim, examples=examples, forced=forced
                )
            )
            self._emit("injection", {"step": step, "examples": len(examples)})
        else:
            injected = f"\n{cfg.rethink_phrase}\n"

        return trace + injected, injected
