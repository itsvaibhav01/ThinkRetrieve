"""Retrieval: build and query a bank of solved examples.

The default implementation (``FaissRetriever``) reproduces the paper's setup:
E5-style joint QA embeddings (``"query: {question}\\nsolution: {solution}"``),
cosine similarity via a normalized FAISS inner-product index, and over-fetch
with per-question deduplication so the same exemplar is never injected twice.

Runs fine on CPU (faiss-cpu; SentenceTransformer picks MPS on Apple Silicon).

Any object with a compatible ``retrieve`` method can be used instead —
BM25, a vector DB, a remote search API — see :class:`Retriever`.

Requires the optional dependency: ``pip install "thinkretrieve[faiss]"``.
"""

from __future__ import annotations

import json
import os
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from .types import Example

try:  # Python 3.8+: typing.Protocol
    from typing import Protocol, runtime_checkable

    @runtime_checkable
    class Retriever(Protocol):
        def retrieve(
            self,
            question: str,
            interim_answer: str = "",
            k: int = 1,
            exclude_ids: Set[int] = frozenset(),
        ) -> List[Example]: ...

except ImportError:  # pragma: no cover
    Retriever = object  # type: ignore

ExampleInput = Union[Tuple[str, str], Dict[str, str]]

DEFAULT_ENCODER = "intfloat/e5-large-v2"


def _normalize_example(item: ExampleInput) -> Tuple[str, str]:
    if isinstance(item, dict):
        question = item.get("question") or item.get("prompt") or item.get("problem")
        solution = item.get("solution") or item.get("label") or item.get("answer")
        if question is None or solution is None:
            raise ValueError(
                "example dicts need question/prompt/problem and solution/label/answer keys"
            )
        return str(question), str(solution)
    question, solution = item
    return str(question), str(solution)


class FaissRetriever:
    """FAISS + SentenceTransformer retrieval over (question, solution) pairs."""

    def __init__(self, index, examples: List[Example], encoder_name: str = DEFAULT_ENCODER, device: Optional[str] = None):
        self._index = index
        self._examples = {ex.id: ex for ex in examples}
        self._encoder_name = encoder_name
        self._device = device
        self._encoder = None  # loaded lazily on first query

    # -- construction ----------------------------------------------------------

    @classmethod
    def from_examples(
        cls,
        examples: Iterable[ExampleInput],
        encoder: str = DEFAULT_ENCODER,
        device: Optional[str] = None,
        batch_size: int = 64,
        show_progress: bool = True,
    ) -> "FaissRetriever":
        """Build a retriever from any iterable of (question, solution) pairs."""
        import faiss
        import numpy as np

        pairs = [_normalize_example(item) for item in examples]
        if not pairs:
            raise ValueError("cannot build a retriever from zero examples")
        bank = [Example(id=i, question=q, solution=s) for i, (q, s) in enumerate(pairs)]

        model = cls._load_encoder(encoder, device)
        texts = [f"query: {ex.question}\nsolution: {ex.solution}" for ex in bank]
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        ).astype(np.float32)

        index = faiss.IndexIDMap(faiss.IndexFlatIP(embeddings.shape[1]))
        index.add_with_ids(embeddings, np.arange(len(bank), dtype=np.int64))

        retriever = cls(index, bank, encoder_name=encoder, device=device)
        retriever._encoder = model
        return retriever

    def save(self, path: str) -> None:
        """Persist to a directory (FAISS index + examples + metadata)."""
        import faiss

        os.makedirs(path, exist_ok=True)
        faiss.write_index(self._index, os.path.join(path, "bank.faiss"))
        with open(os.path.join(path, "examples.jsonl"), "w") as fh:
            for ex in self._examples.values():
                fh.write(
                    json.dumps(
                        {"id": ex.id, "question": ex.question, "solution": ex.solution}
                    )
                    + "\n"
                )
        with open(os.path.join(path, "meta.json"), "w") as fh:
            json.dump({"encoder": self._encoder_name, "format": "thinkretrieve-v1"}, fh)

    @classmethod
    def load(cls, path: str, device: Optional[str] = None, eager: bool = True) -> "FaissRetriever":
        import faiss

        index = faiss.read_index(os.path.join(path, "bank.faiss"))
        with open(os.path.join(path, "meta.json")) as fh:
            meta = json.load(fh)
        examples: List[Example] = []
        with open(os.path.join(path, "examples.jsonl")) as fh:
            for line in fh:
                row = json.loads(line)
                examples.append(
                    Example(id=row["id"], question=row["question"], solution=row["solution"])
                )
        retriever = cls(index, examples, encoder_name=meta["encoder"], device=device)
        if eager:
            # Load the encoder now rather than lazily mid-run: importing torch
            # after other native libraries (HTTP stacks, MLX, etc.) has caused
            # hard-to-debug segfaults. Pass eager=False to defer.
            retriever._get_encoder()
        return retriever

    # -- querying ---------------------------------------------------------------

    def retrieve(
        self,
        question: str,
        interim_answer: str = "",
        k: int = 1,
        exclude_ids: Set[int] = frozenset(),
    ) -> List[Example]:
        """QA-QA retrieval: embed (question + current interim answer) and
        return the top-k most similar solved examples not yet used."""
        import numpy as np

        encoder = self._get_encoder()
        query = f"query: {question}\nsolution: {interim_answer}"
        embedding = encoder.encode([query], normalize_embeddings=True).astype(np.float32)

        search_k = max(32, k + len(exclude_ids) + 8)
        scores, ids = self._index.search(embedding, search_k)

        chosen: List[Example] = []
        for score, idx in zip(scores[0], ids[0]):
            idx = int(idx)
            if idx == -1 or idx in exclude_ids:
                continue
            example = self._examples.get(idx)
            if example is None:
                continue
            chosen.append(
                Example(
                    id=example.id,
                    question=example.question,
                    solution=example.solution,
                    score=float(score),
                )
            )
            if len(chosen) >= k:
                break
        return chosen

    # -- incremental memory --------------------------------------------------------

    def add_examples(self, examples: Iterable[ExampleInput]) -> List[int]:
        """Append new solved examples to the bank (procedural memory).

        This is how an agent *learns*: after it solves a task (and the result is
        verified), add the (question, solution) pair — future similar questions
        will retrieve it mid-thought. Returns the assigned ids.
        """
        import numpy as np

        pairs = [_normalize_example(item) for item in examples]
        if not pairs:
            return []
        next_id = (max(self._examples) + 1) if self._examples else 0
        new = [
            Example(id=next_id + i, question=q, solution=s)
            for i, (q, s) in enumerate(pairs)
        ]
        encoder = self._get_encoder()
        texts = [f"query: {ex.question}\nsolution: {ex.solution}" for ex in new]
        embeddings = encoder.encode(texts, normalize_embeddings=True).astype(np.float32)
        ids = np.array([ex.id for ex in new], dtype=np.int64)
        self._index.add_with_ids(embeddings, ids)
        for ex in new:
            self._examples[ex.id] = ex
        return [ex.id for ex in new]

    def add(self, question: str, solution: str) -> int:
        """Add a single solved example; returns its id."""
        return self.add_examples([(question, solution)])[0]

    def __len__(self) -> int:
        return len(self._examples)

    # -- internals ----------------------------------------------------------------

    def _get_encoder(self):
        if self._encoder is None:
            self._encoder = self._load_encoder(self._encoder_name, self._device)
        return self._encoder

    @staticmethod
    def _load_encoder(name: str, device: Optional[str]):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                'FaissRetriever needs sentence-transformers and faiss-cpu: '
                'pip install "thinkretrieve[faiss]"'
            ) from exc
        return SentenceTransformer(name, device=device)


def build_bank(
    examples: Iterable[ExampleInput],
    path: str,
    encoder: str = DEFAULT_ENCODER,
    device: Optional[str] = None,
) -> FaissRetriever:
    """Convenience: build a retriever from examples and save it to ``path``."""
    retriever = FaissRetriever.from_examples(examples, encoder=encoder, device=device)
    retriever.save(path)
    return retriever
