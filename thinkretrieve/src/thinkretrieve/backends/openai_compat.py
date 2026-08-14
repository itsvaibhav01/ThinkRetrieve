"""OpenAI-compatible chat backend.

One backend covers every server that speaks the OpenAI chat-completions
protocol, which includes the tools Mac users already run locally:

- **Ollama**      ``base_url="http://localhost:11434/v1"``
- **LM Studio**   ``base_url="http://localhost:1234/v1"``
- **MLX** (``mlx_lm.server``) ``base_url="http://localhost:8080/v1"``
- **llama.cpp** (``llama-server``) ``base_url="http://localhost:8081/v1"``
- **vLLM** (``vllm serve``) ``base_url="http://localhost:8000/v1"``
- Hosted APIs: OpenAI, Together, Groq, Fireworks, DeepSeek, OpenRouter, ...
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from .base import ChatTranscriptBackend


class OpenAICompatBackend(ChatTranscriptBackend):
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "EMPTY",
        temperature: Optional[float] = 0.6,
        top_p: Optional[float] = None,
        timeout: float = 300.0,
        max_retries: int = 3,
        system_prompt: Optional[str] = None,
        extra_body: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = temperature
        self.top_p = top_p
        self.max_retries = max_retries
        self.extra_body = extra_body or {}
        if system_prompt is not None:
            self.system_prompt = system_prompt
        import httpx

        self._client = httpx.Client(timeout=timeout)

    def _chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int,
        stop: Optional[List[str]] = None,
    ) -> Tuple[str, bool, Optional[int]]:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": self.system_prompt}] + messages,
            "max_tokens": max_tokens,
            **self.extra_body,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.top_p is not None:
            payload["top_p"] = self.top_p
        if stop:
            payload["stop"] = stop

        data = self._post_with_retries(payload)
        choice = data["choices"][0]
        message = choice.get("message", {})
        # Reasoning models may split output across `content` and a
        # `reasoning`/`reasoning_content` field; concatenate whatever exists.
        text = "".join(
            str(part)
            for part in (
                message.get("reasoning") or message.get("reasoning_content") or "",
                message.get("content") or "",
            )
        )
        natural_stop = choice.get("finish_reason") != "length"
        tokens = (data.get("usage") or {}).get("completion_tokens")
        return text, natural_stop, tokens

    def _post_with_retries(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        import httpx

        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.post(url, json=payload, headers=headers)
                if response.status_code in (429,) or response.status_code >= 500:
                    raise httpx.HTTPStatusError(
                        f"retryable status {response.status_code}: {response.text[:200]}",
                        request=response.request,
                        response=response,
                    )
                response.raise_for_status()
                return response.json()
            except (httpx.HTTPStatusError, httpx.TransportError) as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                retryable = status is None or status == 429 or status >= 500
                if not retryable or attempt >= self.max_retries:
                    raise
                last_error = exc
                time.sleep(min(2.0 * (2**attempt), 30.0))
        raise RuntimeError(f"request exhausted retries: {last_error}")
