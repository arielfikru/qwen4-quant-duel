"""Tables + paired bootstrap from results/*.jsonl. Writes results/table.md and results/summary.json.

Score = mean of six track accuracies (each track weighted equally). CIs: stratified bootstrap over items,
10,000 resamples, paired on the same items when two arms are compared.

Answers that hit the token cap in the first pass were rerun with 4x the cap (results/cut/<arm>.jsonl); those rows
replace the first-pass rows. Run with --first-pass to get the table without the rerun.
"""
import sys
import glob
import json
import pathlib
import random

TRACKS = ["math", "mmlupro", "indommlu", "gpqa", "lcb", "tools"]
NAMES = {"math": "MATH L4-5", "mmlupro": "MMLU-Pro", "indommlu": "IndoMMLU", "gpqa": "GPQA-D", "lcb": "LiveCodeBench",
         "tools": "BFCL tools"}
R = pathlib.Path("results")
B = 10000

arms = {}
for f in sorted(glob.glob("results/*.summary.json")):
    if ".limit" in f:
        continue
    s = json.load(open(f))
    full = {}
    for l in open(f.replace(".summary.json", ".jsonl")):
        r = json.loads(l)
        full[r["id"]] = r
    cut = pathlib.Path(f"results/cut/{s['arm']}.jsonl")
    if cut.exists() and "--first-pass" not in sys.argv:
        for l in open(cut):
            r = json.loads(l)
            full[r["id"]] = r
    s = dict(s)
    s["acc"] = {t: sum(r["ok"] for r in full.values() if r["track"] == t) / sum(r["track"] == t for r in full.values())
                for t in TRACKS}
    s["truncated"] = {t: sum(r["finish"] == "length" for r in full.values() if r["track"] == t) for t in TRACKS}
    arms[s["arm"]] = (s, {i: r["ok"] for i, r in full.items()})

ids = sorted(next(iter(arms.values()))[1])
for a, (s, rows) in arms.items():
    assert sorted(rows) == ids, f"{a} has a different item set"
track_of = {}
for a, (s, rows) in arms.items():
    for l in open(f"results/{a}.jsonl"):
        r = json.loads(l)
        track_of[r["id"]] = r["track"]
    break
by_track = {t: [i for i in ids if track_of[i] == t] for t in TRACKS}
rng = random.Random(0)
boot_idx = [{t: [rng.choice(v) for _ in v] for t, v in by_track.items()} for _ in range(B)]


def macro(rows, sample=None):
    sample = sample or by_track
    return sum(sum(rows[i] for i in v) / len(v) for v in sample.values()) / len(sample)


boots = {a: [macro(rows, bi) for bi in boot_idx] for a, (s, rows) in arms.items()}
is_dense = lambda a: not (a.startswith("qwen4") or a.startswith("strata"))
order = sorted(arms, key=lambda a: -macro(arms[a][1]))


def q(xs, p):
    xs = sorted(xs)
    return xs[int(p * (len(xs) - 1))]


hdr = ("| Arm | Group | VRAM MiB | tok/s | tok/s +MTP | " + " | ".join(NAMES[t] for t in TRACKS)
       + " | **Score** | 95% CI | cut off |")
lines = [hdr, "|" + "---|" * (hdr.count("|") - 1)]
summary = {}
for a in order:
    s, rows = arms[a]
    m = macro(rows)
    lo, hi = q(boots[a], .025), q(boots[a], .975)
    grp = "dense" if is_dense(a) else ("Strata" if a.startswith("strata") else "Qwen4 GGUF")
    mtp = s.get("speed_mtp", {}).get("tok_s_median", "–")
    lines.append(f"| {a} | {grp} | {s['vram_after_load_mib'].split(',')[0].strip()} | "
                 f"{s.get('speed_plain', {}).get('tok_s_median', '–')} | {mtp} | "
                 + " | ".join(f"{s['acc'][t] * 100:.1f}" for t in TRACKS)
                 + f" | **{m * 100:.1f}** | {lo * 100:.1f}–{hi * 100:.1f} | {sum(s['truncated'].values())} |")
    summary[a] = {"score": m, "ci": [lo, hi], "group": grp, **s}

pair = ["", "### Each low-bit Qwen4 arm vs each dense arm (paired bootstrap on the same items)", "",
        "| Qwen4 arm | Dense arm | Δ score (pts) | 95% CI | Verdict |", "|---|---|---:|---|---|"]
for qa in [a for a in order if not is_dense(a)]:
    for d in [a for a in order if is_dense(a)]:
        diff = [x - y for x, y in zip(boots[qa], boots[d])]
        delta = macro(arms[qa][1]) - macro(arms[d][1])
        lo, hi = q(diff, .025), q(diff, .975)
        verdict = "Qwen4 better" if lo > 0 else ("dense better" if hi < 0 else "no clear difference")
        pair.append(f"| {qa} | {d} | {delta * 100:+.1f} | {lo * 100:+.1f} to {hi * 100:+.1f} | {verdict} |")
        summary[qa].setdefault("vs", {})[d] = {"delta": delta, "ci": [lo, hi], "verdict": verdict}

# Leave one track out: does the verdict against Gemma 4 hang on a single track?
gemmas = [a for a in order if a.startswith("gemma")]
loo = ["", "### Leave one track out: Qwen4 minus Gemma 4 12B, score over the other five tracks", "",
       "Δ in points; `*` = 95% paired CI excludes 0 (2,000 resamples).", "",
       "| Qwen4 arm | vs | " + " | ".join(f"without {NAMES[t]}" for t in TRACKS) + " |",
       "|---|---|" + "---:|" * len(TRACKS)]
for qa in [a for a in order if not is_dense(a)]:
    for g in gemmas:
        cells = []
        for t in TRACKS:
            keep = {k: v for k, v in by_track.items() if k != t}
            d0 = macro(arms[qa][1], keep) - macro(arms[g][1], keep)
            diffs = []
            for bi in boot_idx[:2000]:
                sub = {k: v for k, v in bi.items() if k != t}
                diffs.append(macro(arms[qa][1], sub) - macro(arms[g][1], sub))
            lo, hi = q(diffs, .025), q(diffs, .975)
            cells.append(f"{d0 * 100:+.1f}{'*' if lo > 0 or hi < 0 else ''}")
        loo.append(f"| {qa} | {g} | " + " | ".join(cells) + " |")
pair += loo

tag = "table_first_pass" if "--first-pass" in sys.argv else "table"
(R / f"{tag}.md").write_text("\n".join(lines + pair) + "\n")
if tag == "table":
    (R / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
print("\n".join(lines))
print(f"\n{len(pair) - 5} paired comparisons in results/table.md")
