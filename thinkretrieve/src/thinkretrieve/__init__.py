"""ThinkRetrieve: retrieval-augmented test-time scaling for reasoning models.

Quickstart (local model via Ollama)::

    from thinkretrieve import ThinkRetrieve, FaissRetriever, OpenAICompatBackend

    retriever = FaissRetriever.from_examples([
        ("What is 15% of 80?", "15% of 80 = 0.15 * 80 = 12. Answer: 12"),
        # ... your solved examples ...
    ])
    backend = OpenAICompatBackend(model="qwen3:4b",
                                  base_url="http://localhost:11434/v1")
    tr = ThinkRetrieve(backend, retriever)
    result = tr.run("A shirt costs $40 and is discounted 15%. Final price?")
    print(result.answer)
"""

from .config import ThinkRetrieveConfig
from .core import ThinkRetrieve
from .types import Example, RetrievalEvent, RunResult, ThinkStep
from .backends import (
    ChatTranscriptBackend,
    OpenAICompatBackend,
    ThinkingBackend,
)

__version__ = "0.1.2"

__all__ = [
    "ThinkRetrieve",
    "ThinkRetrieveConfig",
    "Example",
    "ThinkStep",
    "RetrievalEvent",
    "RunResult",
    "ThinkingBackend",
    "ChatTranscriptBackend",
    "OpenAICompatBackend",
    "AnthropicBackend",
    "BedrockConverseBackend",
    "FaissRetriever",
    "build_bank",
]


def __getattr__(name):  # lazy: optional-dependency symbols
    if name in ("FaissRetriever", "build_bank"):
        from . import retrieval

        return getattr(retrieval, name)
    if name == "AnthropicBackend":
        from .backends.anthropic_backend import AnthropicBackend

        return AnthropicBackend
    if name == "BedrockConverseBackend":
        from .backends.bedrock import BedrockConverseBackend

        return BedrockConverseBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
