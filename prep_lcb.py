"""Build data/lcb.jsonl from LiveCodeBench code_generation_lite test6 (175 problems, 2025-01..04).

Private tests ship as base64(zlib(pickle(json))). The pickle is decoded inside a Modal container, never locally;
only plain JSON comes back. Run: modal run prep_lcb.py
"""
import json

import modal

app = modal.App("lcb-prep", image=modal.Image.debian_slim().pip_install("huggingface_hub"))
MAX_TESTS, MAX_BYTES = 20, 3_000_000  # per problem: public tests first, then private, until either cap


@app.function(timeout=1800, memory=8192)
def build():
    import base64
    import pickle
    import zlib

    from huggingface_hub import hf_hub_download

    p = hf_hub_download("livecodebench/code_generation_lite", "test6.jsonl", repo_type="dataset")
    out = []
    for line in open(p):
        r = json.loads(line)
        pub = json.loads(r["public_test_cases"])
        try:
            priv = json.loads(r["private_test_cases"])
        except Exception:
            priv = json.loads(pickle.loads(zlib.decompress(base64.b64decode(r["private_test_cases"]))))
        tests, size = [], 0
        for t in pub + priv:
            n = len(t["input"]) + len(t["output"])
            if len(tests) >= MAX_TESTS or size + n > MAX_BYTES:
                break
            tests.append(t)
            size += n
        meta = json.loads(r["metadata"] or "{}")
        if r["starter_code"]:
            instr = ("You will use the following starter code to write the solution and enclose your code within "
                     "delimiters.\n```python\n" + r["starter_code"] + "\n```")
        else:
            instr = ("Read the inputs from stdin, solve the problem and write the answer to stdout. "
                     "Enclose your code within delimiters as follows.\n```python\n# YOUR CODE HERE\n```")
        out.append({
            "id": f"lcb/{r['question_id']}", "track": "lcb", "difficulty": r["difficulty"], "date": r["contest_date"][:10],
            "prompt": "You are an expert Python programmer. Solve the problem below and return only the program.\n\n"
                      f"### Question:\n{r['question_content']}\n\n### Format: {instr}\n\n### Answer:",
            "tests": tests, "func_name": meta.get("func_name"), "max_tokens": 2048,
        })
    return out


@app.local_entrypoint()
def main():
    rows = build.remote()
    with open("data/lcb.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(len(rows), "problems;", sum(len(r["tests"]) for r in rows), "tests;",
          sum(r["func_name"] is not None for r in rows), "functional")
