"""Qwen4-35B-A3B at 1-3 bit (GGUF) vs dense 12-14B at Q4/Q8, each on one 24 GB GPU (llama.cpp).

One pass per arm: quality tracks + tool calling (8 parallel slots), then single-stream speed (Qwen4 with and
without MTP). See README.md.

  modal run bench.py --arms qwen4-iq1-m --limit 4   # smoke test (4 items per track)
  modal run bench.py --arms all --parallel 6        # every arm
"""
import json
import os
import pathlib

import modal

GPU = "A10G"  # 24 GB
Q4 = "unsloth/Qwen4-35B-A3B-GGUF"
ARMS = {
    **{f"qwen4-{q.lower().replace('_', '-')}": (Q4, f"UD-{q}/*") for q in [
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M", "Q2_K_XL", "IQ3_XXS", "IQ3_S", "Q3_K_XL"]},
    "gemma4-12b-q4km": ("unsloth/gemma-4-12b-it-GGUF", "gemma-4-12b-it-Q4_K_M.gguf"),
}
TRACKS = ["math", "mmlupro", "indommlu", "gpqa", "lcb", "tools"]

image = (
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:server-cuda", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub[hf_xet]", "httpx", "math-verify[antlr4_13_2]")
    .add_local_dir("data", "/data")
)
app = modal.App("qwen4-quant-duel", image=image)


def load_items():
    """Lean set: MATH-500 levels 4-5, MMLU-Pro, IndoMMLU, GPQA Diamond, LiveCodeBench v6, BFCL tools."""
    items = [json.loads(l) for l in open("/data/items.jsonl")]
    items = [i for i in items if i["track"] in ("mmlupro", "indommlu") or (i["track"] == "math" and i["level"] >= 4)]
    for f in ["gpqa.jsonl", "lcb.jsonl", "tools.jsonl"]:
        items += [json.loads(l) for l in open(f"/data/{f}")]
    return items


# ---------------- grading ----------------
def extract_boxed(s):
    i = s.rfind("\\boxed")
    j = s.find("{", i) if i >= 0 else -1
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(s)):
        depth += {"{": 1, "}": -1}.get(s[k], 0)
        if depth == 0:
            return s[j + 1:k]
    return None


def grade_math(it, text):
    import re
    pred = extract_boxed(text)
    if pred is None:
        return False, None
    from math_verify import parse, verify
    try:
        ok = verify(parse("$" + it["gold"] + "$"), parse("$" + pred + "$"))
    except Exception:
        ok = False
    norm = lambda x: re.sub(r"\\left|\\right|\\!|\s|\$", "", x).replace("\\dfrac", "\\frac")
    return bool(ok or norm(pred) == norm(it["gold"])), pred


def grade_mcq(it, text):
    import re
    letters = "ABCDEFGHIJ"[: it["n_options"]]
    m = re.findall(rf"(?:Answer|Jawaban)\s*[:：]?\s*\**\s*\(?([{letters}])\b", text)
    pred = m[-1] if m else None
    return pred == it["gold"], pred


LCB_IMPORTS = ("from typing import *\nimport sys, math, collections, heapq, itertools, bisect, functools, re, string\n"
               "from collections import *\nfrom functools import *\nfrom itertools import *\nfrom heapq import *\n"
               "from bisect import *\nfrom math import *\nfrom builtins import *\nsys.setrecursionlimit(1 << 20)\n")
# `from builtins import *` last, as in the official LiveCodeBench harness: `from math import *` would otherwise
# replace the builtin pow() with math.pow(), which takes no modulus


def _same_output(got, exp):
    g = [l.strip() for l in got.strip().splitlines()]
    e = [l.strip() for l in exp.strip().splitlines()]
    if g == e:
        return True
    gt, et = " ".join(g).split(), " ".join(e).split()
    if len(gt) != len(et):
        return False
    for a, b in zip(gt, et):
        if a != b:
            try:
                if abs(float(a) - float(b)) > 1e-6 * max(1.0, abs(float(b))):
                    return False
            except ValueError:
                return False
    return True


def grade_lcb(it, text):
    import re
    import subprocess
    import sys
    import tempfile

    blocks = re.findall(r"```(?:python|py)?\n(.*?)```", text, re.S)
    if not blocks:
        return False, "no_code"
    code = LCB_IMPORTS + blocks[-1]
    if it["func_name"]:
        code += ("\n\nimport json as _j\n_a=[_j.loads(x) for x in sys.stdin.read().split('\\n') if x.strip()]\n"
                 f"print(_j.dumps(Solution().{it['func_name']}(*_a)))\n")
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, dir="/tmp") as f:
        f.write(code)
    for n, t in enumerate(it["tests"]):
        try:
            r = subprocess.run([sys.executable, "-I", f.name], input=t["input"], capture_output=True, text=True,
                               timeout=6, cwd="/tmp")
        except subprocess.TimeoutExpired:
            return False, f"timeout@{n}"
        if r.returncode != 0:
            return False, f"error@{n}"
        if it["func_name"]:
            try:
                ok = json.loads(r.stdout.strip().splitlines()[-1]) == json.loads(t["output"])
            except Exception:
                ok = False
        else:
            ok = _same_output(r.stdout, t["output"])
        if not ok:
            return False, f"wrong@{n}"
    return True, "pass"


def _norm(v):
    import re
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return re.sub(r"[ ,./\-_*^]", "", v).lower()
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, (list, tuple)):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    return v


def _call_ok(call, gt_call, schema_params):
    (gname, gargs), = gt_call.items()
    if call["name"] != gname or any(k not in schema_params.get(gname, []) for k in call["args"]):
        return False
    for k, ok_vals in gargs.items():
        if k in call["args"]:
            if _norm(call["args"][k]) not in [_norm(x) for x in ok_vals]:
                return False
        elif "" not in ok_vals:
            return False
    return True


def grade_tools(it, calls):
    """BFCL-style AST check: right function(s), allowed argument values, any order for parallel calls."""
    if it["cat"] == "irrelevance":
        return len(calls) == 0
    if len(calls) != len(it["gt"]):
        return False
    used = set()
    for gt_call in it["gt"]:
        hit = next((i for i, c in enumerate(calls) if i not in used and _call_ok(c, gt_call, it["schema_params"])), None)
        if hit is None:
            return False
        used.add(hit)
    return True


def grade(it, out):
    if it["track"] == "tools":
        return grade_tools(it, out["calls"]), [c["name"] for c in out["calls"]]
    text = out["content"]
    if it["track"] == "math":
        return grade_math(it, text)
    if it["track"] == "lcb":
        return grade_lcb(it, text)
    return grade_mcq(it, text)


# ---------------- serving ----------------
def serve(model_path, ctx, np_, extra=()):
    import subprocess
    import time

    import httpx
    log = open("/tmp/server.log", "w")
    p = subprocess.Popen(
        ["/app/llama-server", "-m", model_path, "-ngl", "999", "-c", str(ctx), "-np", str(np_), "--jinja", "-fa", "on",
         "--host", "127.0.0.1", "--port", "8080", "--no-webui", "--cache-ram", "0", *extra],
        stdout=log, stderr=subprocess.STDOUT, cwd="/app",
        env={**os.environ, "LD_LIBRARY_PATH": "/app:" + os.environ.get("LD_LIBRARY_PATH", "")})
    for _ in range(900):
        time.sleep(1)
        if p.poll() is not None:
            return None
        try:
            if httpx.get("http://127.0.0.1:8080/health", timeout=2).status_code == 200:
                return p
        except Exception:
            pass
    p.kill()
    return None


@app.function(gpu=GPU, timeout=3 * 3600, cpu=4, memory=49152, ephemeral_disk=512 * 1024, retries=0)
def run_arm(arm: str, limit: int = 0, only_ids: list = None, token_mult: int = 1):
    import asyncio
    import glob
    import statistics
    import subprocess
    import time
    from concurrent.futures import ThreadPoolExecutor

    import httpx
    from huggingface_hub import snapshot_download

    repo, pattern = ARMS[arm]
    t0 = time.time()
    # one folder per arm: Modal reuses containers, so a shared /models would still hold the previous arm's files
    d = snapshot_download(repo, allow_patterns=[pattern], local_dir=f"/models/{arm}")
    files = sorted(f for f in glob.glob(f"{d}/**/*.gguf", recursive=True) if "mmproj" not in f and "/MTP/" not in f)
    size_gb = sum(os.path.getsize(f) for f in files) / 1e9
    summary = {"arm": arm, "repo": repo, "pattern": pattern, "size_gb": round(size_gb, 2), "gpu": GPU,
               "download_seconds": round(time.time() - t0)}

    items = load_items()
    if limit:
        items = [i for t in TRACKS for i in [x for x in items if x["track"] == t][:limit]]
    configs = [(8 * 4096, 8), (4 * 4096, 4)]
    if only_ids:  # rerun of cut-off answers with a larger token cap; fewer slots so each gets the longer context
        keep = set(only_ids)
        items = [i for i in items if i["id"] in keep]
        for i in items:
            i["max_tokens"] *= token_mult
        per_slot = 4096 + 2048 * token_mult
        configs = [(4 * per_slot, 4), (2 * per_slot, 2), (per_slot, 1)]

    cfg = None
    for ctx, np_ in configs:
        server = serve(files[0], ctx, np_)
        if server:
            cfg = (ctx, np_)
            break
    log = open("/tmp/server.log").read()
    if not server:
        return {"summary": {**summary, "error": "server did not start", "log_tail": log[-3000:]}, "rows": []}
    summary["ctx_np"] = cfg
    summary["vram_after_load_mib"] = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout.strip()
    summary["buffers"] = [l.strip() for l in log.splitlines() if "buffer size" in l or "offloaded" in l]

    sem = asyncio.Semaphore(cfg[1])
    kw = {"enable_thinking": False, "reasoning_effort": "off"}

    async def ask(client, it):
        if it["track"] == "tools":
            body = {"messages": it["messages"], "tools": it["tools"]}
        else:
            body = {"messages": [{"role": "user", "content": it["prompt"]}]}
        body.update({"max_tokens": it["max_tokens"], "temperature": 0, "seed": 0, "chat_template_kwargs": kw})
        async with sem:
            err = None
            for _ in range(3):
                try:
                    j = (await client.post("http://127.0.0.1:8080/v1/chat/completions", json=body)).json()
                    ch = j["choices"][0]
                    m = ch["message"]
                    calls = []
                    for tc in m.get("tool_calls") or []:
                        try:
                            a = json.loads(tc["function"]["arguments"] or "{}")
                        except Exception:
                            a = {"__unparseable__": tc["function"]["arguments"]}
                        calls.append({"name": tc["function"]["name"], "args": a if isinstance(a, dict) else {"__value__": a}})
                    return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
                            "calls": calls, "finish": ch.get("finish_reason"), "tokens": j["usage"]["completion_tokens"]}
                except Exception as e:
                    err = repr(e)
            return {"content": "", "reasoning": "", "calls": [], "finish": "error:" + str(err)[:300], "tokens": 0}

    async def gen():
        async with httpx.AsyncClient(timeout=3600) as c:
            return await asyncio.gather(*[ask(c, it) for it in items])

    t1 = time.time()
    outs = asyncio.run(gen())
    summary["gen_seconds"] = round(time.time() - t1)
    server.kill()
    server.wait()

    with ThreadPoolExecutor(4) as ex:
        grades = list(ex.map(lambda p: grade(*p), zip(items, outs)))
    rows = []
    for it, o, (ok, pred) in zip(items, outs, grades):
        rows.append({"id": it["id"], "track": it["track"], "sub": it.get("cat") or it.get("level") or it.get("difficulty"),
                     "ok": bool(ok), "pred": pred, "gold": it.get("gold"), "finish": o["finish"], "tokens": o["tokens"],
                     "had_reasoning": bool(o["reasoning"]),
                     # GPQA authors ask that questions not be republished; keep only the verdict for those
                     "content": "" if it["track"] == "gpqa" else o["content"], "calls": o["calls"]})
    summary["acc"] = {t: round(sum(r["ok"] for r in rows if r["track"] == t) / n, 4)
                      for t in TRACKS if (n := sum(r["track"] == t for r in rows))}
    summary["truncated"] = {t: sum(r["finish"] == "length" for r in rows if r["track"] == t) for t in TRACKS}
    summary["errors"] = sum(str(r["finish"]).startswith("error") for r in rows)
    summary["had_reasoning"] = sum(r["had_reasoning"] for r in rows)
    summary["total_tokens"] = sum(r["tokens"] for r in rows)
    summary["n"] = len(rows)

    # single-stream decode speed on 16 real prompts
    prompts = [i for t in ["math", "mmlupro", "gpqa", "lcb"] for i in [x for x in items if x["track"] == t][:4]]
    modes = {} if only_ids else {"plain": []}
    if arm.startswith("qwen4") and not only_ids:
        modes["mtp"] = ["--spec-type", "draft-mtp", "--spec-draft-n-max", "2"]
    for mode, extra in modes.items():
        p = serve(files[0], 8192, 1, extra)
        if not p:
            summary[f"speed_{mode}"] = {"error": open("/tmp/server.log").read()[-2000:]}
            continue
        httpx.post("http://127.0.0.1:8080/v1/chat/completions", timeout=600,
                   json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 16})
        tps, acc = [], []
        for it in prompts:
            j = httpx.post("http://127.0.0.1:8080/v1/chat/completions", timeout=600, json={
                "messages": [{"role": "user", "content": it["prompt"]}], "max_tokens": 256, "temperature": 0,
                "chat_template_kwargs": kw}).json()
            t = j.get("timings", {})
            tps.append(t.get("predicted_per_second", 0))
            if t.get("draft_n"):
                acc.append(t.get("draft_n_accepted", 0) / t["draft_n"])
        vram = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip()
        summary[f"speed_{mode}"] = {"tok_s_median": round(statistics.median(tps), 1), "tok_s_all": [round(x, 1) for x in tps],
                                    "draft_accept": round(statistics.mean(acc), 3) if acc else None, "vram_mib": vram}
        p.kill()
        p.wait()
    return {"summary": summary, "rows": rows}


@app.local_entrypoint()
def main(arms: str = "qwen4-iq1-m", limit: int = 0, parallel: int = 6, cut: bool = False, token_mult: int = 4):
    names = list(ARMS) if arms == "all" else arms.split(",")
    out = pathlib.Path("results")
    out.mkdir(exist_ok=True)
    if cut:  # rerun every answer that hit the token cap, with token_mult x the cap; rows saved to results/cut/
        (out / "cut").mkdir(exist_ok=True)
        jobs = {}
        for n in names:
            if (out / "cut" / f"{n}.jsonl").exists():
                continue
            ids = [json.loads(l)["id"] for l in open(out / f"{n}.jsonl") if json.loads(l)["finish"] == "length"]
            if ids:
                jobs[n] = run_arm.spawn(n, 0, ids, token_mult)
        print("cut rerun:", {n: "spawned" for n in jobs})
        for n, call in jobs.items():
            try:
                res = call.get()
            except Exception as e:
                print(n, "FAILED", repr(e)[:1500])
                continue
            if "error" in res["summary"]:
                print(n, "FAILED", json.dumps(res["summary"])[:1500])
                continue
            with open(out / "cut" / f"{n}.jsonl", "w") as f:
                for r in res["rows"]:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            (out / "cut" / f"{n}.summary.json").write_text(json.dumps(res["summary"], indent=1))
            print(n, "done", res["summary"]["n"], "items, ctx_np", res["summary"]["ctx_np"])
        return
    suffix = f".limit{limit}" if limit else ""
    names = [n for n in names if not (out / f"{n}{suffix}.summary.json").exists()]
    print("running:", names)
    for i in range(0, len(names), parallel):
        batch = names[i:i + parallel]
        for name, res in zip(batch, run_arm.map(batch, kwargs={"limit": limit}, return_exceptions=True)):
            if not isinstance(res, dict) or "error" in res.get("summary", {}):
                print(name, "FAILED", str(res)[:2000])
                (out / f"{name}{suffix}.error.json").write_text(json.dumps(res if isinstance(res, dict) else {"error": repr(res)}, indent=1))
                continue
            with open(out / f"{name}{suffix}.jsonl", "w") as f:
                for r in res["rows"]:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            (out / f"{name}{suffix}.summary.json").write_text(json.dumps(res["summary"], indent=1))
            print(json.dumps(res["summary"])[:900])
