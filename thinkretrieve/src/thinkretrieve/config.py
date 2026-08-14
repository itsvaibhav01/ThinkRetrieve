"""Configuration for the ThinkRetrieve loop.

Defaults follow the paper's setup (see README), with `min_seg` raised from the
research default of 512 to 1024: over an API without prefix caching, every
thinking chunk re-sends the whole trace as input tokens, so fewer/larger chunks
are cheaper. Raise `min_seg` further (e.g. 4096) to cut cost, lower it to give
the model more chances to stop and retrieve.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ThinkRetrieveConfig:
    # Total thinking-token budget B. Injected exemplar text counts against it.
    think_budget: int = 8192
    # Max output tokens per thinking chunk.
    min_seg: int = 1024
    # Max retrieve-and-inject (or rethink) insertions per question.
    max_insertions: int = 8
    # Examples injected per retrieval event.
    num_examples: int = 1
    # Max tokens for the interim-answer probe (used only as the retrieval query).
    interim_answer_tokens: int = 512
    # Max tokens for the final answer pass.
    answer_max_tokens: int = 1024
    # Force a retrieval if the model thinks this long without stopping on its own.
    force_retrieve_every_tokens: int = 6144
    # Fallback nudge when retrieval returns nothing new (sequential-scaling mode).
    rethink_phrase: str = "Wait, let me think again."
    # Hard cap on backend calls per question (runaway guard).
    max_steps: int = 64
