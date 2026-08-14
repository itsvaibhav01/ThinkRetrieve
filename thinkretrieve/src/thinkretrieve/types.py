"""Core data types for ThinkRetrieve."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class Example:
    """One solved example from the retrieval bank."""

    id: int
    question: str
    solution: str
    score: float = 0.0

    def format(self, index: int = 1) -> str:
        return (
            f"## Example {index}:\n"
            f"Problem:\n{self.question}\n\n"
            f"Solution:\n{self.solution}"
        )


@dataclass
class ThinkStep:
    """Result of one thinking chunk from the backend."""

    text: str
    natural_stop: bool  # model tried to end its reasoning (vs. hit the token cap)
    tokens: int  # output tokens generated in this chunk


@dataclass
class RetrievalEvent:
    """One retrieve-and-inject event during a run."""

    step: int
    interim_answer: str
    examples: List[Example]
    forced: bool  # triggered by the periodic interval rather than a natural stop


@dataclass
class RunResult:
    """Full outcome of a ThinkRetrieve run."""

    answer: str
    think_trace: str
    retrievals: List[RetrievalEvent] = field(default_factory=list)
    steps: int = 0
    thinking_tokens_used: int = 0
    insertions: int = 0
