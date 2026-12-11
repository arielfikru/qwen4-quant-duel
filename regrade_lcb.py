"""Regrade every LiveCodeBench answer from the stored outputs, on one machine with one grader.

The first grader imported `from math import *` without restoring the builtins, so pow(a, b, mod) crashed.
This reruns grade_lcb (fixed) over results/<arm>.jsonl and results/cut/<arm>.jsonl and rewrites ok/pred for LCB rows.
Run: modal run regrade_lcb.py
"""
import glob
import json
import pathlib

import modal

from bench import image

app = modal.App("qwen4-quant-duel-regrade", image=image.add_local_python_source("bench"))


@app.function(cpu=8, memory=16384, timeout=3 * 3600)
def regrade(pairs):
    from concurrent.futures import ThreadPoolExecutor

    from bench import grade_lcb
    items = {json.loads(l)["id"]: json.loads(l) for l in open("/data/lcb.jsonl")}
    with ThreadPoolExecutor(6) as ex:
        return list(ex.map(lambda p: grade_lcb(items[p[0]], p[1]), pairs))


@app.local_entrypoint()
def main():
    files = sorted(f for f in glob.glob("results/*.jsonl") + glob.glob("results/cut/*.jsonl") if ".limit" not in f)
    jobs = []
    for f in files:
        rows = [json.loads(l) for l in open(f)]
        idx = [i for i, r in enumerate(rows) if r["track"] == "lcb"]
        if idx:
            jobs.append((f, rows, idx))
    out = regrade.map([[(rows[i]["id"], rows[i]["content"]) for i in idx] for f, rows, idx in jobs])
    for (f, rows, idx), res in zip(jobs, out):
        before = sum(rows[i]["ok"] for i in idx)
        for i, (ok, pred) in zip(idx, res):
            rows[i]["ok"], rows[i]["pred"] = ok, pred
        pathlib.Path(f).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f, "LCB pass", before, "->", sum(rows[i]["ok"] for i in idx), "of", len(idx))
