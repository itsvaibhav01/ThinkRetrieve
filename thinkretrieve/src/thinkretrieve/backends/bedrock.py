"""Amazon Bedrock (Converse API) backend.

Requires the optional dependency: ``pip install "thinkretrieve[bedrock]"``.

This is a direct port of the API implementation validated in the
ThinkRetrieve research code (``scripts/run_bedrock_sequential.py``):
Converse-API transcript continuation, ``stopReason`` mapping, usage-reported
token accounting, and exponential-backoff retries on throttling.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from .base import ChatTranscriptBackend

MAX_BEDROCK_OUTPUT_TOKENS = 8192
RETRYABLE_BEDROCK_ERRORS = {
    "InternalServerException",
    "ModelNotReadyException",
    "ModelTimeoutException",
    "ServiceUnavailableException",
    "ThrottlingException",
}


class BedrockConverseBackend(ChatTranscriptBackend):
    def __init__(
        self,
        model_id: str,
        region: str = "us-east-1",
        temperature: Optional[float] = 0.6,
        top_p: Optional[float] = None,
        max_retries: int = 5,
        retry_base_seconds: float = 2.0,
        system_prompt: Optional[str] = None,
        additional_model_request_fields: Optional[Dict[str, Any]] = None,
        client=None,
    ) -> None:
        if client is None:
            try:
                import boto3
                from botocore.config import Config
            except ImportError as exc:  # pragma: no cover
                raise ImportError(
                    'BedrockConverseBackend needs boto3: pip install "thinkretrieve[bedrock]"'
                ) from exc
            client = boto3.client(
                "bedrock-runtime",
                region_name=region,
                config=Config(retries={"max_attempts": 0}),
            )
        self._client = client
        self.model_id = model_id
        self.temperature = temperature
        self.top_p = top_p
        self.max_retries = max_retries
        self.retry_base_seconds = retry_base_seconds
        self.additional_model_request_fields = additional_model_request_fields
        if system_prompt is not None:
            self.system_prompt = system_prompt

    def _chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int,
        stop: Optional[List[str]] = None,
    ) -> Tuple[str, bool, Optional[int]]:
        from botocore.exceptions import BotoCoreError, ClientError

        converse_messages = [
            {"role": m["role"], "content": [{"text": m["content"]}]} for m in messages
        ]
        inference_config: Dict[str, Any] = {
            "maxTokens": min(max_tokens, MAX_BEDROCK_OUTPUT_TOKENS)
        }
        if self.temperature is not None:
            inference_config["temperature"] = self.temperature
        if self.top_p is not None:
            inference_config["topP"] = self.top_p
        if stop:
            inference_config["stopSequences"] = stop

        kwargs: Dict[str, Any] = dict(
            modelId=self.model_id,
            system=[{"text": self.system_prompt}],
            messages=converse_messages,
            inferenceConfig=inference_config,
        )
        if self.additional_model_request_fields:
            kwargs["additionalModelRequestFields"] = self.additional_model_request_fields

        response = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.converse(**kwargs)
                break
            except (ClientError, BotoCoreError) as exc:
                code = ""
                if isinstance(exc, ClientError):
                    code = exc.response.get("Error", {}).get("Code", "")
                    if code not in RETRYABLE_BEDROCK_ERRORS:
                        raise
                if attempt >= self.max_retries:
                    raise
                time.sleep(self.retry_base_seconds * (2**attempt))
        if response is None:  # pragma: no cover
            raise RuntimeError("Bedrock request exhausted retries")

        text = self._response_text(response)
        natural_stop = str(response.get("stopReason", "")) != "max_tokens"
        tokens = int(response.get("usage", {}).get("outputTokens", 0)) or None
        return text, natural_stop, tokens

    @staticmethod
    def _response_text(response: Dict[str, Any]) -> str:
        blocks = response.get("output", {}).get("message", {}).get("content", [])
        parts: List[str] = []
        for block in blocks:
            if "text" in block:
                parts.append(str(block["text"]))
                continue
            reasoning = block.get("reasoningContent", {}).get("reasoningText", {})
            if "text" in reasoning:
                parts.append(str(reasoning["text"]))
        return "".join(parts)
