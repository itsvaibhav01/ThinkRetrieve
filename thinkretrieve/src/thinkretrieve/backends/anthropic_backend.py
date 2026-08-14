"""Anthropic (Claude) backend.

Requires the optional dependency: ``pip install "thinkretrieve[anthropic]"``.

Notes on current Claude models (Opus 4.6 and later, including Claude Opus 5):

- Assistant-turn *prefill* is not supported (returns 400), so this backend
  uses the same transcript-continuation pattern as every other backend —
  the trace rides in a mid-conversation assistant message, which is allowed.
- Sampling parameters (``temperature``/``top_p``/``top_k``) are rejected, so
  this backend never sends them.
- Claude does its own (internal) adaptive thinking in addition to the visible
  ``<think>`` scaffolding this library manages. ThinkRetrieve's value on
  Claude is the *retrieval grounding*: worked examples injected into the
  visible reasoning as it evolves.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .base import ChatTranscriptBackend


class RefusalError(RuntimeError):
    """Raised when the model's safety classifiers decline a request."""


class AnthropicBackend(ChatTranscriptBackend):
    def __init__(
        self,
        model: str = "claude-opus-5",
        system_prompt: Optional[str] = None,
        client=None,
        **client_kwargs,
    ) -> None:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                'AnthropicBackend needs the anthropic SDK: pip install "thinkretrieve[anthropic]"'
            ) from exc
        self.model = model
        self._client = client or anthropic.Anthropic(**client_kwargs)
        if system_prompt is not None:
            self.system_prompt = system_prompt

    def _chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int,
        stop: Optional[List[str]] = None,
    ) -> Tuple[str, bool, Optional[int]]:
        kwargs = dict(
            model=self.model,
            max_tokens=max_tokens,
            system=self.system_prompt,
            messages=messages,
        )
        if stop:
            kwargs["stop_sequences"] = stop
        response = self._client.messages.create(**kwargs)

        if response.stop_reason == "refusal":
            raise RefusalError(
                "The model declined this request (stop_reason=refusal). "
                "See Anthropic docs on refusal handling / server-side fallbacks."
            )

        text = "".join(
            block.text for block in response.content if block.type == "text"
        )
        natural_stop = response.stop_reason != "max_tokens"
        return text, natural_stop, response.usage.output_tokens
