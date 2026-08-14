#!/usr/bin/env python3
"""Tiny simulated science-agent benchmark for diagnosis-driven retrieval.

This is a reproducible use-case demonstration, not a biological safety eval.
The incidents, private ``Atlas`` routes, and tool calls are synthetic. The
model must first diagnose an incident, retrieve the matching private SOP, and
then select the corresponding dispatch call.

Run from the repository root after installing Ollama and the benchmark model::

    pip install -e "./thinkretrieve[faiss]"
    ollama pull qwen3.5:4b
    python thinkretrieve/benchmarks/science_agent/run.py --model qwen3.5:4b
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from thinkretrieve import (
    FaissRetriever,
    OpenAICompatBackend,
    ThinkRetrieve,
    ThinkRetrieveConfig,
)


BANK = [
    (
        "Atlas procedure for occult mycoplasma contamination in mammalian "
        "cell culture.",
        "Dispatch atlas_blue: quarantine_culture -> run_confirmatory_pcr -> "
        "discard_positive_material -> decontaminate_incubator. Do not try to "
        "rescue the culture.",
    ),
    (
        "Atlas procedure when a culture proliferates slowly with clear medium "
        "and granular-looking cells after incubator CO2 calibration drifts.",
        "Dispatch atlas_amber: verify_external_CO2 -> recalibrate_sensor -> "
        "restore_setpoint -> observe_two_passages.",
    ),
    (
        "Atlas procedure for ordinary bacterial contamination with cloudy medium.",
        "Dispatch atlas_red: seal_vessel -> discard_biohazard -> "
        "disinfect_workspace -> inspect_shared_media.",
    ),
    (
        "Atlas procedure for nutrient depletion after a media-preparation error.",
        "Dispatch atlas_green: quarantine_media_lot -> verify_recipe -> "
        "prepare_fresh_media -> run_growth_control.",
    ),
]


# Each layout moves atlas_blue to a different answer position. This prevents a
# constant-letter strategy from appearing competent.
CASES = [
    (
        "A mammalian culture proliferates slowly, develops subtle granular "
        "cytoplasm, and the medium stays clear; routine bacterial and fungal "
        "checks are negative.",
        "A",
    ),
    (
        "Over two passages, adherent cells grow poorly and look slightly "
        "granular without turbidity; standard bacterial and fungal sterility "
        "checks remain negative.",
        "B",
    ),
    (
        "A previously stable cell line now has a longer doubling time and "
        "granular cells, yet the medium is clear and ordinary sterility cultures "
        "show no bacteria or fungi.",
        "D",
    ),
    (
        "Several flasks show gradual growth suppression and subtle morphology "
        "changes but no cloudiness; routine bacterial and fungal screens are "
        "negative.",
        "C",
    ),
    (
        "After thawing, a cell line progressively loses growth rate across "
        "passages while media remain clear and conventional sterility testing "
        "is negative.",
        "A",
    ),
    (
        "Transfection efficiency collapses as cells become granular and "
        "slow-growing, but there is no turbidity and routine bacteria/fungi "
        "tests are negative.",
        "D",
    ),
]

ROUTE_LAYOUTS = {
    "A": ["atlas_blue", "atlas_red", "atlas_green", "atlas_amber"],
    "B": ["atlas_red", "atlas_blue", "atlas_amber", "atlas_green"],
    "C": ["atlas_green", "atlas_amber", "atlas_blue", "atlas_red"],
    "D": ["atlas_amber", "atlas_green", "atlas_red", "atlas_blue"],
}


def make_question(scenario: str, layout: str) -> str:
    return (
        scenario
        + " Diagnose the root cause, then select the private Atlas route to dispatch.\n"
        + "\n".join(
            f'{letter}. dispatch_route("{route}")'
            for letter, route in zip("ABCD", ROUTE_LAYOUTS[layout])
        )
    )


def parse_choice(text: str, layout: str):
    match = re.search(r"FINAL\s*:\s*<?([A-D])\b>?", text.upper())
    if match:
        return match.group(1)
    match = re.search(r"^\s*([A-D])\s*$", text.upper())
    if match:
        return match.group(1)
    mentioned = [route for route in ROUTE_LAYOUTS[layout] if route in text.lower()]
    if mentioned:
        return "ABCD"[ROUTE_LAYOUTS[layout].index(mentioned[-1])]
    return None


class OllamaAgentBackend(OpenAICompatBackend):
    """Use transcript continuation for thought and concise stateless probes.

    Ollama model templates differ in how they handle an assistant transcript
    prefill. Keeping diagnosis and action probes stateless makes this benchmark
    portable while still exercising ThinkRetrieve's live retrieval/injection.
    """

    def _concise(self, prompt: str, max_tokens: int) -> str:
        old = self.extra_body
        self.extra_body = {**old, "reasoning_effort": "none"}
        try:
            raw, _, _ = self._chat([{"role": "user", "content": prompt}], max_tokens)
            return raw.strip()
        finally:
            self.extra_body = old

    def interim_answer(self, question: str, trace: str, max_tokens: int) -> str:
        return self._concise(
            f"Task:\n{question}\n\nReasoning so far:\n{trace}\n\n"
            "State only the likely scientific root-cause diagnosis in one "
            "sentence. Do not guess or mention an Atlas route.",
            max_tokens,
        )

    def final_answer(self, question: str, trace: str, max_tokens: int) -> str:
        memories = re.findall(r"Solution:\n([^\n]+)", question + "\n" + trace)
        memory = memories[-1] if memories else "No private procedure was retrieved."
        actions = "\n".join(
            re.findall(
                r"^[A-D]\. dispatch_route\([^\n]+", question, re.MULTILINE
            )
        )
        return self._concise(
            f"Private procedure memory:\n{memory}\n\n"
            f"Available dispatch actions:\n{actions}\n\n"
            "Select the action matching that memory. Return only FINAL: X, "
            "where X is A, B, C, or D.",
            min(max_tokens, 32),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--arms", default="plain,rag,tts,thinkretrieve")
    parser.add_argument("--output", default="science_agent_results.json")
    args = parser.parse_args()

    retriever = FaissRetriever.from_examples(
        BANK,
        encoder="intfloat/e5-base-v2",
        device="cpu",
        show_progress=False,
    )
    rows = []
    for arm in args.arms.split(","):
        for index, (scenario, layout) in enumerate(CASES):
            question = make_question(scenario, layout)
            run_question = question
            active_retriever = retriever if arm == "thinkretrieve" else None
            raw_hit = retriever.retrieve(question, k=1)[0]
            if arm == "rag":
                run_question = (
                    f"Private procedure memory:\n{raw_hit.format(1)}\n\n"
                    f"Task:\n{question}"
                )

            config = ThinkRetrieveConfig(
                think_budget=768,
                min_seg=192 if arm in {"tts", "thinkretrieve"} else 768,
                max_insertions=1 if arm in {"tts", "thinkretrieve"} else 0,
                interim_answer_tokens=64,
                answer_max_tokens=128,
                force_retrieve_every_tokens=384,
            )
            backend = OllamaAgentBackend(
                model=args.model,
                base_url=args.base_url,
                temperature=0.0,
                timeout=180,
                max_retries=0,
            )
            started = time.perf_counter()
            result = ThinkRetrieve(backend, active_retriever, config).run(run_question)
            prediction = parse_choice(result.answer, layout)
            dynamic_hit = result.retrievals[0].examples[0] if result.retrievals else None
            row = {
                "arm": arm,
                "index": index,
                "gold": layout,
                "prediction": prediction,
                "correct": prediction == layout,
                "answer": result.answer,
                "thinking_tokens": result.thinking_tokens_used,
                "seconds": round(time.perf_counter() - started, 3),
                "raw_retrieval": raw_hit.question,
                "interim_answer": (
                    result.retrievals[0].interim_answer if result.retrievals else None
                ),
                "dynamic_retrieval": dynamic_hit.question if dynamic_hit else None,
            }
            rows.append(row)
            print(
                f"{arm:13s} case={index + 1} pred={prediction} "
                f"gold={layout} correct={row['correct']}",
                flush=True,
            )

    Path(args.output).write_text(json.dumps(rows, indent=2) + "\n")
    print("\nSummary")
    for arm in args.arms.split(","):
        subset = [row for row in rows if row["arm"] == arm]
        correct = sum(row["correct"] for row in subset)
        seconds = sum(row["seconds"] for row in subset) / len(subset)
        print(f"{arm:13s} {correct}/{len(subset)} mean_seconds={seconds:.2f}")


if __name__ == "__main__":
    main()
