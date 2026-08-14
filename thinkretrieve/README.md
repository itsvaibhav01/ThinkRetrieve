<!-- Images resolve on PyPI/GitHub only when the repo is public. Base path:
     https://raw.githubusercontent.com/itsvaibhav01/ThinkRetrieve/main/thinkretrieve/assets/ -->
<p align="center">
  <img src="https://raw.githubusercontent.com/itsvaibhav01/ThinkRetrieve/main/thinkretrieve/assets/banner.png" width="720" alt="ThinkRetrieve">
</p>

<p align="center">
  <a href="https://pypi.org/project/thinkretrieve/"><img src="https://img.shields.io/pypi/v/thinkretrieve.svg?color=2a78d6" alt="PyPI"></a>
  <a href="https://pypi.org/project/thinkretrieve/"><img src="https://img.shields.io/pypi/pyversions/thinkretrieve.svg" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License"></a>
  <a href="https://arxiv.org/abs/2608.10928"><img src="https://img.shields.io/badge/arXiv-2608.10928-b31b1b.svg" alt="arXiv"></a>
</p>

<p align="center">
  <b><a href="https://arxiv.org/abs/2608.10928">Paper</a></b> ·
  <b><a href="https://arxiv.org/pdf/2608.10928">PDF</a></b> ·
  <b><a href="https://itsvaibhav01.github.io/ThinkRetrieve/">Project page</a></b> ·
  <b><a href="https://github.com/itsvaibhav01/ThinkRetrieve">Code</a></b>
</p>

---

**ThinkRetrieve** makes a reasoning model *recall worked examples mid-thought*.
Instead of only "thinking longer" (which drifts and compounds errors), it pauses
at each reasoning step, retrieves the most similar **solved example** from a bank,
and injects it **into the thinking trace** — guidance on *how* to reason, not just
*what* facts to use.

It works over **any chat API** (OpenAI-compatible, Anthropic, Amazon Bedrock, or a
local model via Ollama / LM Studio / MLX / llama.cpp) — **no GPU or vLLM required**.

```bash
pip install "thinkretrieve[faiss]"
```

The local example below requires a running model. With
[Ollama](https://ollama.com/download), download the tutorial model first:

```bash
ollama pull qwen3:4b
```

To verify a cloned repository without downloading a model, dataset, or
embedding encoder, install the core package and run
[`examples/offline_dummy.py`](examples/offline_dummy.py):

```bash
git clone https://github.com/itsvaibhav01/ThinkRetrieve.git
cd ThinkRetrieve/thinkretrieve
python -m pip install -e .
python examples/offline_dummy.py
```

The full [tutorial](TUTORIAL.md) explains local and hosted models, required
downloads, small smoke runs, full dataset runs, and troubleshooting.

## Quickstart

```python
from thinkretrieve import ThinkRetrieve, FaissRetriever, OpenAICompatBackend

# 1. A bank of solved (question, worked-solution) pairs — a dataset, your docs, past tickets…
bank = FaissRetriever.from_examples([
    ("A jacket costs $120 and is discounted 25%. Final price?",
     "Discount = 0.25*120 = 30. Final = 120-30 = 90. Answer: $90"),
    ("What is 15% of 80?", "0.15*80 = 12. Answer: 12"),
])

# 2. Any chat model — local (shown) or hosted.
backend = OpenAICompatBackend(model="qwen3:4b", base_url="http://localhost:11434/v1")

# 3. Reason with mid-thought retrieval.
result = ThinkRetrieve(backend, bank).run(
    "A phone costs $250 after a 20% discount. What was the original price?")
print(result.answer)          # the final answer
print(result.think_trace)     # full reasoning, with injected examples visible
print(result.retrievals)      # what was retrieved, when, and why
```

## How it works

<p align="center">
  <img src="https://raw.githubusercontent.com/itsvaibhav01/ThinkRetrieve/main/thinkretrieve/assets/pipeline.png" width="860" alt="How ThinkRetrieve works">
</p>

At each reasoning boundary the model elicits an interim answer, retrieves the most
similar solved example (E5 + FAISS by default), injects it into the trace, and
continues — repeating until the thinking budget is spent. Passing
`retriever=None` gives you the plain "think longer" baseline for A/B comparison.

## Results

Across **5 reasoning models × 4 benchmarks** (paper), ThinkRetrieve beats standard
thinking, sequential test-time scaling (TTS), static in-context ICL, and random
per-step retrieval on **every cell** — and, because injected tokens count against
the budget but aren't generated, it produces *fewer* model tokens than TTS at the
same budget (~6% wall-clock overhead).

<p align="center">
  <img src="https://raw.githubusercontent.com/itsvaibhav01/ThinkRetrieve/main/thinkretrieve/assets/wins_every_cell.png" width="620" alt="Wins every cell">
</p>

Sequential TTS degrades or plateaus as the budget grows; ThinkRetrieve keeps
improving — most dramatically on the hardest benchmark:

<p align="center">
  <img src="https://raw.githubusercontent.com/itsvaibhav01/ThinkRetrieve/main/thinkretrieve/assets/scaling.png" width="720" alt="Scaling behavior">
</p>

| Best accuracy (%) | GSM-8K | MATH-500 | AIME 2025 |
|---|---|---|---|
| | TTS / **Ours** | TTS / **Ours** | TTS / **Ours** |
| Qwen3-1.7B | 90.3 / **92.1** | 91.0 / **92.5** | 22.2 / **35.6** |
| Qwen3-4B | 95.1 / **96.8** | 93.7 / **96.1** | 64.4 / **66.7** |
| Qwen3-8B | 96.4 / **97.2** | 94.0 / **94.8** | 68.9 / **71.1** |

## Use cases

<details open>
<summary><b>1 · Reason over a dataset (math, science QA, …)</b></summary>

Index any dataset with worked solutions and go. See
[`examples/sciq_example.py`](examples/sciq_example.py) for a full SciQ run
(build bank from the train split → answer test questions → score):

```bash
python examples/sciq_example.py --limit 30
```
Ready-made banks: NuminaMath, MetaMathQA, GSM8K, MATH, SciQ — anything with
`(question, step-by-step solution)` pairs.
</details>

<details>
<summary><b>2 · Procedural memory for agents</b></summary>

Most agent memory stores *facts*. A ThinkRetrieve bank stores *procedures* —
solved tasks — and recalls them **mid-reasoning**. The bank grows as the agent
works ([`examples/agent_memory.py`](examples/agent_memory.py)):

```python
result = agent.run(task)
if verified(result):            # tests pass / human approves
    memory.add(task, result.answer)   # the agent now remembers HOW
    memory.save("agent_memory")
```

A measured local example of this pattern is the
[science diagnosis → tool dispatch case study](benchmarks/science_agent/README.md),
including its runner, four controls, raw 4B/9B outputs, and limitations.
</details>

<details>
<summary><b>3 · Upgrade an existing RAG stack</b></summary>

Prompt-level RAG is ~neutral on reasoning tasks; injecting the *same* content
*inside the trace* is what wins (paper §5). Keep your index — wrap it in a 5-line
retriever ([`examples/rag_integration.py`](examples/rag_integration.py)):

```python
from thinkretrieve.types import Example

class MyStore:                              # pgvector / Pinecone / Chroma / …
    def retrieve(self, question, interim_answer="", k=1, exclude_ids=frozenset()):
        hits = my_index.search(f"{question}\n{interim_answer}", k + len(exclude_ids))
        return [Example(id=h.id, question=h.q, solution=h.body)
                for h in hits if h.id not in exclude_ids][:k]

ThinkRetrieve(backend, MyStore()).run(question)
```
</details>

<details>
<summary><b>Compare it yourself (one command)</b></summary>

```bash
python examples/compare_tts_vs_thinkretrieve.py --backend openai --model qwen3:4b
```
Runs plain / RAG / long-thinking / ThinkRetrieve at the same budget and prints
the table. Add `--backend bedrock --model qwen.qwen3-32b-v1:0` for Amazon Bedrock.
</details>

## Backends

| Backend | Import | Use for |
|---|---|---|
| OpenAI-compatible | `OpenAICompatBackend` | Ollama, LM Studio, MLX, llama.cpp, vLLM, OpenAI, Together, Groq, DeepSeek, OpenRouter |
| Anthropic | `AnthropicBackend` | Claude models (`pip install "thinkretrieve[anthropic]"`) |
| Amazon Bedrock | `BedrockConverseBackend` | Bedrock models (`pip install "thinkretrieve[bedrock]"`) |

Or subclass `ChatTranscriptBackend` and implement one `_chat()` method.

## Install options

```bash
pip install "thinkretrieve[faiss]"            # core + FAISS retrieval (recommended)
pip install "thinkretrieve[faiss,anthropic]"  # + Anthropic
pip install "thinkretrieve[all]"              # everything
```
No GPU needed: retrieval runs on CPU / Apple Silicon; generation runs wherever
your model lives. Full walkthrough in [TUTORIAL.md](TUTORIAL.md).

## Citation

```bibtex
@article{thinkretrieve2026,
  title  = {ThinkRetrieve: Retrieval-Augmented Reasoning Traces for Test-Time Scaling},
  author = {Singh, Vaibhav and Ghosal, Soumya Suvra and Gharat, Sarvesh and
            Pal, Soumyabrata and Narayanam, Ramasuri and Manocha, Dinesh},
  journal = {arXiv preprint arXiv:2608.10928},
  year   = {2026},
  url    = {https://arxiv.org/abs/2608.10928}
}
```

## License

MIT
