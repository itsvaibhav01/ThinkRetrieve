import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "thinkretrieve" / "src"))


def test_flashrag_adapter_runs_with_fake_components(monkeypatch):
    from thinkretrieve import Example, ThinkRetrieveConfig
    from thinkretrieve.types import ThinkStep
    from integrations.flashrag.thinkretrieve_pipeline import ThinkRetrievePipeline

    class Backend:
        def think(self, question, trace, max_tokens):
            return ThinkStep("reason", True, 1)

        def interim_answer(self, question, trace, max_tokens):
            return "interim"

        def final_answer(self, question, trace, max_tokens):
            return "answer"

        def count_tokens(self, text):
            return 1

    class Retriever:
        def retrieve(self, question, interim_answer="", k=1, exclude_ids=frozenset()):
            return [Example(0, "similar", "solution")]

    pipeline = object.__new__(ThinkRetrievePipeline)
    pipeline.backend = Backend()
    pipeline.retriever = Retriever()
    pipeline.config = ThinkRetrieveConfig(think_budget=20, min_seg=5, max_insertions=1)
    outputs = {}

    dataset = SimpleNamespace(
        question=["question"],
        update_output=lambda key, value: outputs.update({key: value}),
    )
    result = pipeline.run(dataset)
    assert result is dataset
    assert outputs["pred"] == ["answer"]
    assert outputs["thinkretrieve_retrievals"] == [1]


def test_lm_eval_plugin_has_a_clear_optional_dependency_error():
    path = ROOT / "integrations" / "lm_eval" / "thinkretrieve_lm.py"
    assert path.is_file()
    spec = importlib.util.spec_from_file_location("tr_lm_plugin", path)
    module = importlib.util.module_from_spec(spec)
    with pytest.raises(ImportError, match="Install lm-eval"):
        spec.loader.exec_module(module)

