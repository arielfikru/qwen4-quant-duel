"""Same items and grading as bench.py, served by the Strata engine (official image) instead of llama.cpp.

  modal run strata_bench.py --pack Compact --limit 4   # smoke test
  modal run strata_bench.py --pack Compact
"""
import json
import pathlib

import modal

GPU = "A10G"
image = (
    modal.Image.from_registry("ghcr.io/niko1221/strata:latest-cuda12", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub[hf_xet]", "httpx", "math-verify[antlr4_13_2]")
    .add_local_dir("data", "/data")
    .add_local_python_source("bench")
)
app = modal.App("qwen4-quant-duel-strata", image=image)
H = {"Authorization": "Bearer k"}
BASE = "http://127.0.0.1:8080"


def launch(pack, parallel, mtp, per_slot=4096):
    import subprocess
    import time

    import httpx
    subprocess.run("strata launch --stop", shell=True, capture_output=True)
    cmd = (f"SK=k strata launch --family qwen4-35b-a3b --model {pack.lower()} --model-path /models/strata "
           f"--context {parallel * per_slot} --parallel {parallel} --mtp {mtp} --thinking off --tune skip "
           f"--port 8080 --api-key-env SK --no-tui --yes --restart > /tmp/launch.log 2>&1")
    subprocess.Popen(cmd, shell=True)
    for _ in range(900):
        time.sleep(2)
        try:
            if httpx.get(f"{BASE}/v1/models", headers=H, timeout=3).status_code == 200:
                return True
        except Exception:
            pass
    return False


@app.function(gpu=GPU, timeout=3 * 3600, cpu=4, memory=49152, ephemeral_disk=512 * 1024, retries=0)
def run_strata(pack: str, limit: int = 0, only_ids: list = None, token_mult: int = 1):
    import asyncio
    import statistics
    import subprocess
    import time
    from concurrent.futures import ThreadPoolExecutor

    import httpx
    from huggingface_hub import snapshot_download

    from bench import TRACKS, grade, load_items

    t0 = time.time()
    snapshot_download("strata-engine/Qwen4-35B-A3B-Strata", local_dir="/models/strata",
                      allow_patterns=[f"Qwen4-35B-A3B-{pack}.strata", "Qwen4-35B-A3B-PLE-Q4.gguf",
                                      "Qwen4-35B-A3B-MTP.strata", "tokenizer/*"])
    arm = f"strata-{pack.lower()}"
    summary = {"arm": arm, "repo": "strata-engine/Qwen4-35B-A3B-Strata", "pattern": f"{pack}.strata + PLE-Q4",
               "gpu": GPU, "download_seconds": round(time.time() - t0)}
    items = load_items()
    if limit:
        items = [i for t in TRACKS for i in [x for x in items if x["track"] == t][:limit]]

    np_, per_slot = 8, 4096
    if only_ids:  # rerun of cut-off answers with a larger token cap
        keep = set(only_ids)
        items = [i for i in items if i["id"] in keep]
        for i in items:
            i["max_tokens"] *= token_mult
        np_, per_slot = 4, 4096 + 2048 * token_mult
    if not launch(pack, np_, "off", per_slot):
        return {"summary": {**summary, "error": "launch failed", "log_tail": open("/tmp/launch.log").read()[-3000:]}, "rows": []}
    summary["ctx_np"] = [np_ * per_slot, np_]
    summary["vram_after_load_mib"] = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout.strip()

    kw = {"enable_thinking": False, "reasoning_effort": "off"}
    sem = asyncio.Semaphore(np_)

    async def ask(client, it):
        if it["track"] == "tools":
            body = {"messages": it["messages"], "tools": it["tools"]}
        else:
            body = {"messages": [{"role": "user", "content": it["prompt"]}]}
        body.update({"model": "x", "max_tokens": it["max_tokens"], "temperature": 0, "seed": 0,
                     "chat_template_kwargs": kw, "reasoning_effort": "off"})
        async with sem:
            err = None
            for _ in range(3):
                try:
                    j = (await client.post(f"{BASE}/v1/chat/completions", json=body, headers=H)).json()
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

    with ThreadPoolExecutor(4) as ex:
        grades = list(ex.map(lambda p: grade(*p), zip(items, outs)))
    rows = []
    for it, o, (ok, pred) in zip(items, outs, grades):
        rows.append({"id": it["id"], "track": it["track"], "sub": it.get("cat") or it.get("level") or it.get("difficulty"),
                     "ok": bool(ok), "pred": pred, "gold": it.get("gold"), "finish": o["finish"], "tokens": o["tokens"],
                     "had_reasoning": bool(o["reasoning"]),
                     "content": "" if it["track"] == "gpqa" else o["content"], "calls": o["calls"]})
    summary["acc"] = {t: round(sum(r["ok"] for r in rows if r["track"] == t) / n, 4)
                      for t in TRACKS if (n := sum(r["track"] == t for r in rows))}
    summary["truncated"] = {t: sum(r["finish"] == "length" for r in rows if r["track"] == t) for t in TRACKS}
    summary["errors"] = sum(str(r["finish"]).startswith("error") for r in rows)
    summary["had_reasoning"] = sum(r["had_reasoning"] for r in rows)
    summary["total_tokens"] = sum(r["tokens"] for r in rows)
    summary["n"] = len(rows)

    # single-stream speed, same 16 prompts as bench.py, MTP off and on
    prompts = [i for t in ["math", "mmlupro", "gpqa", "lcb"] for i in [x for x in items if x["track"] == t][:4]]
    for mode, mtp in ([] if only_ids else [("plain", "off"), ("mtp", "on")]):
        if not launch(pack, 1, mtp):
            summary[f"speed_{mode}"] = {"error": open("/tmp/launch.log").read()[-2000:]}
            continue
        httpx.post(f"{BASE}/v1/chat/completions", headers=H, timeout=600,
                   json={"model": "x", "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 16})
        tps, acc = [], []
        for it in prompts:
            j = httpx.post(f"{BASE}/v1/chat/completions", headers=H, timeout=600, json={
                "model": "x", "messages": [{"role": "user", "content": it["prompt"]}], "max_tokens": 256,
                "temperature": 0, "chat_template_kwargs": kw, "reasoning_effort": "off"}).json()
            t = j.get("timings", {})
            tps.append(t.get("predicted_per_second", 0))
            if t.get("draft_n"):
                acc.append(t.get("draft_n_accepted", 0) / t["draft_n"])
        vram = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip()
        summary[f"speed_{mode}"] = {"tok_s_median": round(statistics.median(tps), 1), "tok_s_all": [round(x, 1) for x in tps],
                                    "draft_accept": round(statistics.mean(acc), 3) if acc else None, "vram_mib": vram}
    subprocess.run("strata launch --stop", shell=True, capture_output=True)
    return {"summary": summary, "rows": rows}


@app.local_entrypoint()
def main(pack: str = "Compact", limit: int = 0, cut: bool = False, token_mult: int = 4):
    out = pathlib.Path("results")
    out.mkdir(exist_ok=True)
    suffix = f".limit{limit}" if limit else ""
    name = f"strata-{pack.lower()}"
    if cut:
        (out / "cut").mkdir(exist_ok=True)
        ids = [json.loads(l)["id"] for l in open(out / f"{name}.jsonl") if json.loads(l)["finish"] == "length"]
        res = run_strata.remote(pack, 0, ids, token_mult)
        if "error" in res["summary"]:
            print("FAILED", json.dumps(res["summary"])[:3000])
            return
        with open(out / "cut" / f"{name}.jsonl", "w") as f:
            for r in res["rows"]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (out / "cut" / f"{name}.summary.json").write_text(json.dumps(res["summary"], indent=1))
        print(name, "done", res["summary"]["n"])
        return
    res = run_strata.remote(pack, limit)
    if "error" in res["summary"]:
        print("FAILED", json.dumps(res["summary"])[:3000])
        return
    with open(out / f"{name}{suffix}.jsonl", "w") as f:
        for r in res["rows"]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / f"{name}{suffix}.summary.json").write_text(json.dumps(res["summary"], indent=1))
    print(json.dumps(res["summary"])[:1500])
