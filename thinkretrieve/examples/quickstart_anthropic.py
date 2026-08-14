"""ThinkRetrieve over the Anthropic API.

pip install "thinkretrieve[faiss,anthropic]"
export ANTHROPIC_API_KEY=...
"""

from thinkretrieve import AnthropicBackend, FaissRetriever, ThinkRetrieve

retriever = FaissRetriever.load("my_bank")  # built with FaissRetriever.from_examples

backend = AnthropicBackend(model="claude-opus-5")

tr = ThinkRetrieve(backend, retriever)
result = tr.run("A phone costs $250 after a 20% discount. What was the original price?")
print(result.answer)
for event in result.retrievals:
    print(f"step {event.step}: injected example (similarity {event.examples[0].score:.3f})")
