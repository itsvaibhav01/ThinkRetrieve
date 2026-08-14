"""Build a math example bank from NuminaMath (the paper's corpus).

pip install "thinkretrieve[faiss]" datasets
"""

from datasets import load_dataset

from thinkretrieve import build_bank

ds = load_dataset("AI-MO/NuminaMath-1.5", split="train")
ds = ds.filter(lambda row: row.get("synthetic") is True)  # synthetic subset, as in the paper

examples = ((row["problem"], row["solution"]) for row in ds.select(range(20_000)))

retriever = build_bank(examples, path="numina_bank", encoder="intfloat/e5-large-v2")
print(f"bank ready with {len(retriever)} examples -> ./numina_bank")
