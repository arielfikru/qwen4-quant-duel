"""Build data/gpqa.jsonl (198 GPQA Diamond items). Gated dataset: accept the terms at
https://huggingface.co/datasets/Idavidrein/gpqa and set HF_TOKEN. The output is gitignored (the authors ask that the
questions not be republished in plain text)."""
import csv
import json
import os
import random
import urllib.request

SEED = 20261211
url = "https://huggingface.co/datasets/Idavidrein/gpqa/resolve/main/gpqa_diamond.csv"
req = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}"})
rows = list(csv.DictReader(urllib.request.urlopen(req).read().decode().splitlines()))
rng = random.Random(SEED)
with open("data/gpqa.jsonl", "w") as f:
    for i, r in enumerate(rows):
        opts = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        opts = [o.strip() for o in opts]
        order = list(range(4))
        rng.shuffle(order)
        shown = [opts[j] for j in order]
        gold = "ABCD"[order.index(0)]
        body = "\n".join(f"{'ABCD'[k]}. {o}" for k, o in enumerate(shown))
        f.write(json.dumps({"id": f"gpqa/{i}", "track": "gpqa", "gold": gold, "n_options": 4,
                            "domain": r.get("High-level domain", ""),
                            "prompt": f"{r['Question'].strip()}\n\n{body}\n\nThink step by step, then end with: Answer: <letter>",
                            "max_tokens": 2048}, ensure_ascii=False) + "\n")
print(len(rows), "items")
