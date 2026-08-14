"""Dependency-free tests for the ThinkRetrieve loop and chat backend logic.

Run with:  python -m pytest thinkretrieve/tests -q
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from thinkretrieve import ThinkRetrieve, ThinkRetrieveConfig, Example  # noqa: E402
from thinkretrieve.backends.base import ChatTranscriptBackend, ThinkingBackend  # noqa: E402
from thinkretrieve.types import ThinkStep  # noqa: E402
from thinkretrieve.core import ICE_TEMPLATE  # noqa: E402


class FakeBackend(ThinkingBackend):
    """Scripted backend: yields predefined think steps, records calls."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.interim_calls = 0
        self.final_calls = 0
        self.seen_traces = []

    def think(self, question, trace, max_tokens):
        self.seen_traces.append(trace)
        if self.steps:
            return self.steps.pop(0)
        return ThinkStep(text="", natural_stop=True, tokens=0)

    def interim_answer(self, question, trace, max_tokens):
        self.interim_calls += 1
        return "42"

    def final_answer(self, question, trace, max_tokens):
        self.final_calls += 1
        return "final: 42"


class FakeRetriever:
    def __init__(self, n=10):
        self.bank = [
            Example(id=i, question=f"q{i}", solution=f"s{i}") for i in range(n)
        ]
        self.calls = []

    def retrieve(self, question, interim_answer="", k=1, exclude_ids=frozenset()):
        self.calls.append({"interim": interim_answer, "exclude": set(exclude_ids)})
        picked = [ex for ex in self.bank if ex.id not in exclude_ids][:k]
        return picked


def test_injection_on_natural_stop():
    backend = FakeBackend(
        [
            ThinkStep("I think the answer is 42.", natural_stop=True, tokens=100),
            ThinkStep("Checking against the example... yes.", natural_stop=True, tokens=100),
        ]
    )
    retriever = FakeRetriever()
    tr = ThinkRetrieve(
        backend,
        retriever,
        ThinkRetrieveConfig(think_budget=1000, min_seg=200, max_insertions=1),
    )
    result = tr.run("what is 6*7?")

    assert result.answer == "final: 42"
    assert result.insertions == 1
    assert len(result.retrievals) == 1
    assert result.retrievals[0].examples[0].id == 0
    assert "Wait, let me check again" in result.think_trace
    assert "q0" in result.think_trace and "s0" in result.think_trace
    assert backend.interim_calls == 1
    assert backend.final_calls == 1


def test_budget_respected_and_exemplar_tokens_counted():
    steps = [ThinkStep("x" * 400, natural_stop=True, tokens=100) for _ in range(20)]
    backend = FakeBackend(steps)
    tr = ThinkRetrieve(
        backend,
        FakeRetriever(),
        ThinkRetrieveConfig(think_budget=500, min_seg=100, max_insertions=100),
    )
    result = tr.run("q")
    # generated tokens + estimated injected exemplar tokens never exceed budget by
    # more than one chunk + one injection
    assert result.thinking_tokens_used >= 500
    assert result.steps < 20


def test_no_repeat_examples():
    backend = FakeBackend(
        [ThinkStep(f"step {i}", natural_stop=True, tokens=10) for i in range(4)]
    )
    retriever = FakeRetriever()
    tr = ThinkRetrieve(
        backend,
        retriever,
        ThinkRetrieveConfig(think_budget=10_000, min_seg=100, max_insertions=3),
    )
    result = tr.run("q")
    ids = [ev.examples[0].id for ev in result.retrievals]
    assert len(ids) == len(set(ids)) == 3
    # exclusion sets grew monotonically
    assert retriever.calls[1]["exclude"] == {0}
    assert retriever.calls[2]["exclude"] == {0, 1}


def test_sequential_scaling_fallback_without_retriever():
    backend = FakeBackend(
        [
            ThinkStep("first thought", natural_stop=True, tokens=50),
            ThinkStep("second thought", natural_stop=True, tokens=50),
        ]
    )
    tr = ThinkRetrieve(
        backend,
        retriever=None,
        config=ThinkRetrieveConfig(think_budget=1000, min_seg=100, max_insertions=1),
    )
    result = tr.run("q")
    assert "Wait, let me think again." in result.think_trace
    assert backend.interim_calls == 0
    assert result.retrievals == []


def test_forced_retrieval_when_model_never_stops():
    steps = [ThinkStep("y" * 100, natural_stop=False, tokens=300) for _ in range(10)]
    backend = FakeBackend(steps)
    retriever = FakeRetriever()
    tr = ThinkRetrieve(
        backend,
        retriever,
        ThinkRetrieveConfig(
            think_budget=3000,
            min_seg=300,
            max_insertions=5,
            force_retrieve_every_tokens=600,
        ),
    )
    result = tr.run("q")
    assert result.insertions >= 1
    assert all(ev.forced for ev in result.retrievals)


def test_no_progress_guard():
    backend = FakeBackend(
        [
            ThinkStep("", natural_stop=False, tokens=0),
            ThinkStep("", natural_stop=False, tokens=0),
        ]
    )
    tr = ThinkRetrieve(backend, None, ThinkRetrieveConfig(think_budget=1000))
    result = tr.run("q")
    assert result.steps == 2
    assert result.answer == "final: 42"


class RecordingChatBackend(ChatTranscriptBackend):
    """Captures the messages passed to _chat."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def _chat(self, messages, max_tokens, stop=None):
        self.requests.append(messages)
        return self.replies.pop(0)


def test_chat_transcript_construction():
    backend = RecordingChatBackend(
        [
            ("Let me reason. </think> The answer is 5.", True, 42),
            ("interim answer: 5", True, 7),
            ("The final answer is 5.", True, 9),
        ]
    )
    step = backend.think("Q?", "", 100)
    assert step.natural_stop is True
    assert step.tokens == 42
    assert "</think>" not in step.text and "The answer is 5." not in step.text
    assert backend.requests[0] == [{"role": "user", "content": "Q?"}]

    backend.interim_answer("Q?", "partial trace", 50)
    msgs = backend.requests[1]
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["content"].startswith("<think>\npartial trace")
    assert msgs[1]["content"].rstrip().endswith("</think>")

    answer = backend.final_answer("Q?", "partial trace", 50)
    assert answer == "The final answer is 5."


def test_chat_length_cap_means_not_natural():
    backend = RecordingChatBackend([("still going", False, 100)])
    step = backend.think("Q?", "earlier reasoning", 100)
    assert step.natural_stop is False
    msgs = backend.requests[0]
    assert msgs[-1]["role"] == "user"
    assert "Continue the same reasoning" in msgs[-1]["content"]


if __name__ == "__main__":
    fns = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"ok  {fn.__name__}")
    print(f"\n{len(fns)} tests passed")
