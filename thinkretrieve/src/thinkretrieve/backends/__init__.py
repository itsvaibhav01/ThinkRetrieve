from .base import (
    ChatTranscriptBackend,
    ThinkingBackend,
    DEFAULT_SYSTEM_PROMPT,
    strip_think_tags,
)
from .openai_compat import OpenAICompatBackend

__all__ = [
    "ThinkingBackend",
    "ChatTranscriptBackend",
    "OpenAICompatBackend",
    "AnthropicBackend",
    "BedrockConverseBackend",
    "DEFAULT_SYSTEM_PROMPT",
    "strip_think_tags",
]


def __getattr__(name):  # lazy imports so optional deps stay optional
    if name == "AnthropicBackend":
        from .anthropic_backend import AnthropicBackend

        return AnthropicBackend
    if name == "BedrockConverseBackend":
        from .bedrock import BedrockConverseBackend

        return BedrockConverseBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
