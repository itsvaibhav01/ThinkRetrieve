# Science diagnosis → tool dispatch case study

Can a small local model diagnose a laboratory incident, recall the matching
private procedure, and select the correct tool route?

This tiny simulated case study combines three capabilities in one workflow:

1. **Science reasoning:** infer occult mycoplasma contamination from subtle
   cell-culture symptoms.
2. **Procedural memory:** distinguish the relevant private SOP from plausible
   bacterial, nutrient, and incubator-CO₂ procedures.
3. **Agentic action:** resolve the recalled SOP to an opaque
   `dispatch_route(...)` call.

The examples are synthetic and are **not** biological safety guidance or a
scientific benchmark. The goal is to demonstrate a reproducible agent-memory
pattern with small local models.

## Observed results

We froze six paraphrased incidents and four private routes, then ran every
method at temperature 0 through local Ollama on an RTX 4080 Super. Each cell is
only six trials, so treat these as case-study numbers, not statistically stable
claims.

| Local model | Plain | Prompt RAG | More thinking (TTS) | ThinkRetrieve |
|---|---:|---:|---:|---:|
| Qwen 3.5 4B | 2/6 (33%) | 0/6 (0%) | 2/6 (33%) | **4/6 (67%)** |
| Qwen 3.5 9B | 0/6 (0%) | 0/6 (0%) | 0/6 (0%) | **5/6 (83%)** |

Raw-question retrieval selected the correct mycoplasma procedure in 0/6 cases
for each model run. ThinkRetrieve first asked the model for a root-cause
diagnosis, then retrieved the correct procedure in 4/6 cases with 4B and 5/6
with 9B. In this setup, every dynamically retrieved correct procedure was
resolved to the correct route.

Mean local wall-clock time per case was 6.06 s for ThinkRetrieve 4B and 8.36 s
for ThinkRetrieve 9B. The corresponding plain runs took 6.15 s and 7.65 s.
Retrieval improves this workflow, but it is not free.

The complete records—including final output, interim diagnosis, raw retrieval,
dynamic retrieval, token count, and latency—are in
[`qwen35_4b.json`](qwen35_4b.json) and
[`qwen35_9b.json`](qwen35_9b.json).

## Reproduce it

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e "./thinkretrieve[faiss]"
```

Install [Ollama](https://ollama.com/download), start it, and download one model:

```bash
ollama pull qwen3.5:4b
# or: ollama pull qwen3.5:9b
```

The first benchmark run also downloads `intfloat/e5-base-v2` for local
retrieval. Then run:

```bash
python thinkretrieve/benchmarks/science_agent/run.py \
  --model qwen3.5:4b \
  --output science_agent_results.json
```

Use an existing OpenAI-compatible server by changing `--base-url` and
`--model`. A GPU is helpful but not required by ThinkRetrieve itself; generation
runs wherever your model server runs, while this benchmark embeds and retrieves
on CPU.

## What the controls mean

- **Plain:** one uninterrupted reasoning pass; no private procedure memory.
- **Prompt RAG:** retrieve once from the raw incident and place that procedure
  before reasoning.
- **TTS:** split the same reasoning budget and force reconsideration, without
  retrieval.
- **ThinkRetrieve:** form a retrieval query from the incident plus the model's
  interim root-cause diagnosis, inject the retrieved SOP, and continue.

All arms use the same four-entry memory bank, 768-token thinking budget, route
layouts, model, and action resolver. The final resolver receives only the most
recent private procedure and four available dispatch calls; this prevents an
Ollama chat template from spending the action call re-explaining the diagnosis.

## Caveats and next experiment

- This use case was selected after exploratory screening; these are illustrative
  development-set results, not a preregistered or held-out evaluation.
- Six paraphrases of one failure mode are intentionally small and narrow.
- The route names and tool calls are synthetic; no real laboratory action is
  executed.
- Accuracy depends on both diagnosis and retrieval. The recorded misses are
  wrong diagnoses/retrievals, not hidden or removed trials.
- Temperature 0 does not guarantee bit-for-bit determinism on every local GPU
  stack.
- A stronger follow-up should freeze a larger suite spanning microscopy,
  chromatography, qPCR, and instrument triage, then evaluate multiple seeds and
  confidence intervals before making a general claim.

That limitation is also the useful lesson: ThinkRetrieve helps when the model
can name the underlying problem more clearly than the original request, and
the private memory bank contains a verified procedure for that diagnosis.
