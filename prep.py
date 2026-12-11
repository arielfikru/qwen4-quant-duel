# /// script
# dependencies = ["datasets>=3", "pandas", "huggingface_hub"]
# ///
"""Build the fixed item set (data/items.jsonl). Seeded; run once, then commit the output."""
import json
import random
import re

import pandas as pd
from datasets import load_dataset
from huggingface_hub import hf_hub_download

SEED = 20261211
N = 300
rng = random.Random(SEED)
items = []

# MATH-500: final answer in \boxed{}
math = list(load_dataset("HuggingFaceH4/MATH-500", split="test"))
for r in rng.sample(math, N):
    items.append({
        "id": f"math/{r['unique_id']}", "track": "math", "gold": r["answer"], "level": r["level"],
        "prompt": r["problem"] + "\n\nSolve step by step, then give the final answer as \\boxed{...}.",
        "max_tokens": 2048,
    })

# HumanEval: executed against its unit tests
for r in load_dataset("openai/openai_humaneval", split="test"):
    items.append({
        "id": r["task_id"], "track": "code", "entry_point": r["entry_point"], "test": r["test"],
        "code_prompt": r["prompt"],
        "prompt": "Complete this Python function. Reply with the full function in one ```python code block.\n\n```python\n"
                  + r["prompt"] + "```",
        "max_tokens": 1536,
    })

# MMLU-Pro: 10-option MCQ
L = "ABCDEFGHIJ"
pro = list(load_dataset("TIGER-Lab/MMLU-Pro", split="test"))
for r in rng.sample(pro, N):
    opts = "\n".join(f"{L[i]}. {o}" for i, o in enumerate(r["options"]))
    items.append({
        "id": f"mmlupro/{r['question_id']}", "track": "mmlupro", "gold": r["answer"], "category": r["category"],
        "n_options": len(r["options"]),
        "prompt": f"{r['question']}\n\n{opts}\n\nThink briefly, then end with: Answer: <letter>",
        "max_tokens": 1024,
    })

# IndoMMLU: drop the few-shot pool and the 2 rows whose gold letter is not among the options
csv = hf_hub_download("indolem/IndoMMLU", "IndoMMLU.csv", repo_type="dataset")
df = pd.read_csv(csv)
opt_re = re.compile(r"^([A-E])\. ", re.M)
keep = []
for _, r in df.iterrows():
    if r["is_for_fewshot"] != 0:
        continue
    letters = opt_re.findall(str(r["jawaban"]))
    if r["kunci"] in letters and letters == list("ABCDE"[: len(letters)]):
        keep.append(r)
for r in rng.sample(keep, N):
    items.append({
        "id": f"indommlu/{r.name}", "track": "indommlu", "gold": r["kunci"], "subject": r["subject"],
        "n_options": len(opt_re.findall(str(r["jawaban"]))),
        "prompt": f"{r['soal']}\n\n{r['jawaban']}\n\nJawab singkat, lalu akhiri dengan: Jawaban: <huruf>",
        "max_tokens": 768,
    })

with open("data/items.jsonl", "w") as f:
    for it in items:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")
print({t: sum(i["track"] == t for i in items) for t in ["math", "code", "mmlupro", "indommlu"]})
