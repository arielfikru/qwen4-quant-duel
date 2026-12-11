#!/usr/bin/env bash
# Rerun the benchmark on Modal and rebuild results/table.md.
#
#   ./reproduce.sh            quick check: Gemma 4 12B Q4_K_M, Qwen4 IQ1_M, IQ2_M, Q2_K_XL (about $8, 2-3 h)
#   ./reproduce.sh all        every arm in the table, Strata included (about $20, 4-5 h with 6 GPUs at a time)
#   ./reproduce.sh qwen4-iq1-s,gemma4-12b-q4km   any comma-separated list of arm names from bench.py
#
# Needs: uv, a Modal account (modal setup), HF_TOKEN with access to huggingface.co/datasets/Idavidrein/gpqa.
set -euo pipefail
cd "$(dirname "$0")"

QUICK="gemma4-12b-q4km,qwen4-iq1-m,qwen4-iq2-m,qwen4-q2-k-xl"
ARMS="${1:-$QUICK}"

command -v uv >/dev/null || { echo "install uv: https://docs.astral.sh/uv/"; exit 1; }
uv tool install -q modal 2>/dev/null || true
modal profile current >/dev/null || { echo "run: modal setup"; exit 1; }
[ -n "${HF_TOKEN:-}" ] || { echo "set HF_TOKEN (a Hugging Face token that accepted the GPQA terms)"; exit 1; }

echo "== 1/5 build the two item files that are not in the repo"
[ -f data/gpqa.jsonl ] || uv run --no-project python3 prep_gpqa.py
[ -f data/lcb.jsonl ] || modal run prep_lcb.py
(cd data && shasum -a 256 -c SHA256SUMS) || { echo "item files differ from the published run; stop"; exit 1; }

echo "== 2/5 smoke test: 4 items per track on one arm"
SMOKE="${ARMS%%,*}"; [ "$SMOKE" = all ] && SMOKE=qwen4-iq1-m
modal run bench.py --arms "$SMOKE" --limit 4

echo "== 3/5 full run (the published results move to results/published/ first)"
if [ ! -d results/published ]; then
  mkdir -p results/published
  mv results/*.jsonl results/*.json results/*.md results/cut results/published/ 2>/dev/null || true
fi
modal run bench.py --arms "$ARMS"
if [ "$ARMS" = all ]; then modal run strata_bench.py --pack Compact; fi

echo "== 4/5 rerun answers that hit the token cap, with 4x the cap"
modal run bench.py --arms "$ARMS" --cut
if [ "$ARMS" = all ]; then modal run strata_bench.py --pack Compact --cut; fi

echo "== 5/5 tables"
uv run --no-project python3 analyze.py
echo "your run: results/table.md   published run: results/published/table.md"
