"""Backend abstraction.

The ThinkRetrieve loop needs exactly three operations from an LLM:

1. ``think``          — continue the reasoning trace by up to N tokens, and
                        report whether the model stopped on its own or hit the cap.
2. ``interim_answer`` — temporarily close the trace and elicit a short current
                        best answer (used only as the retrieval query, then discarded).
3. ``final_answer``   — close the trace for good and produce the final answer.

``ChatTranscriptBackend`` implements all three over a single chat-completion
primitive using transcript continuation: the thinking trace rides in an
assistant message wrapped in ``<think>`` tags, and a user message instructs the
model to continue / answer. This works on any messages-style API — no raw
completion endpoint, prefill, or logprobs required — and mirrors the
API-validated implementation from the ThinkRetrieve research code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

from ..types import ThinkStep

DEFAULT_SYSTEM_PROMPT = """Respond in the following format:
<think>
You should reason between these tags.
</think>

Answer goes here...

Always use <think> </think> tags even if they are not necessary.
"""

CONTINUE_THINKING_INSTRUCTION = (
    "Continue the same reasoning from exactly where you stopped. "
    "Remain inside the <think> block and do not provide the final answer yet."
)

INTERIM_ANSWER_INSTRUCTION = (
    "Based only on the reasoning above, state your best current answer "
    "concisely. Do not continue reasoning."
)

FINAL_ANSWER_INSTRUCTION = (
    "Using the reasoning above, provide the final answer now. "
    "Do not restart the analysis."
)


def strip_think_tags(text: str) -> str:
    """Remove an opening ``<think>`` tag and drop anything after ``</think>``."""
    text = text.replace("<think>", "")
    if "</think>" in text:
        text = text.split("</think>", 1)[0]
    return text


def extract_answer_text(text: str) -> str:
    """For answer passes: reasoning models may open a fresh ``<think>`` block
    before answering — keep what comes AFTER the last ``</think>``."""
    if "</think>" in text:
        return text.split("</think>")[-1]
    return text.replace("<think>", "")


class ThinkingBackend(ABC):
    """Minimal LLM surface the ThinkRetrieve loop runs on."""

    @abstractmethod
    def think(self, question: str, trace: str, max_tokens: int) -> ThinkStep:
        """Continue the thinking trace by up to ``max_tokens`` tokens."""

    @abstractmethod
    def interim_answer(self, question: str, trace: str, max_tokens: int) -> str:
        """Elicit a short current-best answer (retrieval probe only)."""

    @abstractmethod
    def final_answer(self, question: str, trace: str, max_tokens: int) -> str:
        """Produce the final answer from the finished trace."""

    def count_tokens(self, text: str) -> int:
        """Approximate token count for text the loop injects itself.

        The loop only needs budgets to be approximately right; API usage
        fields cover generated tokens, and this estimate covers injected
        exemplar text. Override with a real tokenizer for exact accounting.
        """
        return max(1, len(text) // 4)


class ChatTranscriptBackend(ThinkingBackend):
    """Implements the three operations over one chat-completion primitive.

    Subclasses implement :meth:`_chat` for their provider. The reasoning
    trace is replayed as a single assistant message each call::

        [user]      <question>
        [assistant] <think>\\n<trace so far>
        [user]      <continue / interim / final instruction>
    """

    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    final_answer_instruction: str = FINAL_ANSWER_INSTRUCTION

    @abstractmethod
    def _chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int,
        stop: Optional[List[str]] = None,
    ) -> Tuple[str, bool, Optional[int]]:
        """One chat completion.

        Returns ``(text, natural_stop, output_tokens)`` where ``natural_stop``
        is True when the model ended its message (finish reason other than a
        length cap) and ``output_tokens`` is the API-reported count or None.
        """

    # -- message construction -------------------------------------------------

    def _continuation_messages(
        self, question: str, trace: str, instruction: str, close_think: bool
    ) -> List[Dict[str, str]]:
        messages = [{"role": "user", "content": question}]
        if trace.strip():
            body = f"<think>\n{trace}"
            if close_think:
                body = f"<think>\n{trace}\n</think>"
            messages.append({"role": "assistant", "content": body})
            messages.append({"role": "user", "content": instruction})
        return messages

    # -- ThinkingBackend implementation ---------------------------------------

    def think(self, question: str, trace: str, max_tokens: int) -> ThinkStep:
        messages = self._continuation_messages(
            question, trace, CONTINUE_THINKING_INSTRUCTION, close_think=False
        )
        raw, natural_stop, tokens = self._chat(messages, max_tokens)
        # A closing tag in the text is also a "model tried to stop" signal.
        if "</think>" in raw:
            natural_stop = True
        text = strip_think_tags(raw)
        if tokens is None:
            tokens = self.count_tokens(text)
        return ThinkStep(text=text, natural_stop=natural_stop, tokens=tokens)

    def interim_answer(self, question: str, trace: str, max_tokens: int) -> str:
        messages = self._continuation_messages(
            question, trace, INTERIM_ANSWER_INSTRUCTION, close_think=True
        )
        raw, _, _ = self._chat(messages, max_tokens)
        return extract_answer_text(raw).strip()

    def final_answer(self, question: str, trace: str, max_tokens: int) -> str:
        messages = self._continuation_messages(
            question, trace, self.final_answer_instruction, close_think=True
        )
        raw, _, _ = self._chat(messages, max_tokens)
        return extract_answer_text(raw).strip()
