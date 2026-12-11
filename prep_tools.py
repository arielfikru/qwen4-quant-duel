# /// script
# dependencies = ["huggingface_hub"]
# ///
"""Build data/tools.jsonl: 100 items each from BFCL v3 simple, multiple, parallel, irrelevance (seeded)."""
import json
import random

from huggingface_hub import hf_hub_download

SEED = 20261211
REPO = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"
TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}


def fix_schema(s):
    """BFCL uses Python type names; convert to JSON Schema."""
    if isinstance(s, dict):
        s = {k: fix_schema(v) for k, v in s.items()}
        if isinstance(s.get("type"), str):
            s["type"] = TYPES.get(s["type"], s["type"])
        return s
    if isinstance(s, list):
        return [fix_schema(x) for x in s]
    return s


def load(name):
    p = hf_hub_download(REPO, name, repo_type="dataset")
    return [json.loads(l) for l in open(p)]


rng = random.Random(SEED)
out = []
for cat in ["simple", "multiple", "parallel", "irrelevance"]:
    qs = load(f"BFCL_v3_{cat}.json")
    gts = {} if cat == "irrelevance" else {a["id"]: a["ground_truth"] for a in load(f"possible_answer/BFCL_v3_{cat}.json")}
    for q in rng.sample(qs, 100):
        tools = [{"type": "function", "function": {
            "name": f["name"].replace(".", "_"), "description": f.get("description", ""),
            "parameters": fix_schema(f["parameters"])}} for f in q["function"]]
        out.append({
            "id": f"tools/{q['id']}", "track": "tools", "cat": cat,
            "messages": q["question"][0], "tools": tools,
            "schema_params": {f["name"].replace(".", "_"): list(f["parameters"].get("properties", {})) for f in q["function"]},
            "gt": [{k.replace(".", "_"): v for k, v in call.items()} for call in gts.get(q["id"], [])],
            "max_tokens": 1024,
        })

with open("data/tools.jsonl", "w") as f:
    for it in out:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")
print(len(out), {c: sum(i["cat"] == c for i in out) for c in ["simple", "multiple", "parallel", "irrelevance"]})
