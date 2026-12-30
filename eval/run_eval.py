import json
import sys
from pathlib import Path

from app.retriever import search

# "dense", "hybrid" or "rerank"
mode = sys.argv[1] if len(sys.argv) > 1 else "rerank"
if mode not in ("dense", "hybrid", "rerank"):
    sys.exit("Use: python -m eval.run_eval dense|hybrid|rerank")

lines = Path("eval/questions.jsonl").read_text(encoding="utf-8").splitlines()
items = [json.loads(line) for line in lines if line.strip()]
hits, reciprocal = 0, 0.0

for item in items:
    docs = search(item["question"], k=4, mode=mode)
    found = [d.metadata["source"] for d in docs]
    rank = next((i for i, s in enumerate(found, 1) if s in item["sources"]), None)
    if rank:
        hits += 1
        reciprocal += 1 / rank
    else:
        print("MISS:", item["question"], found)

print(f"Mode: {mode}")
print(f"Questions: {len(items)}")
print(f"Hit@4: {hits / len(items):.2f}")
print(f"MRR@4: {reciprocal / len(items):.2f}")