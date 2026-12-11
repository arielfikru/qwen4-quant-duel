# qwen4-quant-duel

Does Qwen4-35B-A3B at 1, 2 or 3 bits beat Gemma 4 12B at Q4_K_M? Both run on one 24 GB GPU, on the same 1,523 questions.

Short answer: no Qwen4 quant at 3 bits or below beats Gemma 4 12B Q4_K_M. The 1-bit quants, the two smallest 2-bit quants and Strata Compact lose to it. The rest tie. Qwen4 decodes 1.5 to 2.8 times faster.

Every script, every question (except two sets that can't be republished, which a script rebuilds) and every model answer is in this repo. [Rerun it](#rerun-it) with one command, or hand [`AGENTS.md`](AGENTS.md) to a coding agent.

## Result

![Scoreboard: Qwen4-35B-A3B quants vs Gemma 4 12B Q4_K_M](results/scoreboard.png)

The image is built from `results/summary.json` by `make_scoreboard.py`.

Score is the mean accuracy over six tracks. Speed is single-stream decode on an NVIDIA A10G.

| Arm | Files (GB) | VRAM (GiB) | tok/s | tok/s with MTP | MATH | MMLU-Pro | IndoMMLU | GPQA | LiveCodeBench | Tools | **Score** | 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Qwen4 UD-IQ3_XXS | 28.7 | 17.0 | 82 | 137 | 80.0 | 81.3 | 78.3 | 78.8 | 39.4 | 82.0 | **73.3** | 71.1–75.5 |
| Qwen4 UD-Q2_K_XL | 27.7 | 16.0 | 91 | 144 | 80.0 | 80.3 | 76.0 | 74.2 | 41.7 | 81.5 | **72.3** | 70.0–74.6 |
| **Gemma 4 12B Q4_K_M** | 7.1 | 11.3 | 54 | – | 77.3 | 76.0 | 76.7 | 61.6 | 56.0 | 85.8 | **72.2** | 69.8–74.5 |
| Qwen4 UD-IQ3_S | 29.8 | 18.0 | 86 | 138 | 79.3 | 79.0 | 78.0 | 76.8 | 38.9 | 79.0 | **71.8** | 69.5–74.1 |
| Qwen4 UD-Q3_K_XL | 30.9 | 19.0 | 83 | 137 | 76.7 | 80.7 | 76.3 | 75.3 | 37.1 | 81.0 | **71.2** | 68.8–73.5 |
| Qwen4 UD-IQ2_M | 26.6 | 15.0 | 90 | 144 | 78.0 | 80.0 | 76.0 | 71.2 | 37.1 | 81.8 | **70.7** | 68.3–73.0 |
| Qwen4 UD-IQ2_XS | 24.5 | 13.0 | 79 | 132 | 74.0 | 77.0 | 76.7 | 70.7 | 38.9 | 84.8 | **70.3** | 68.0–72.7 |
| Qwen4 UD-IQ2_S | 25.5 | 14.0 | 84 | 135 | 76.0 | 77.0 | 74.3 | 71.2 | 37.7 | 82.5 | **69.8** | 67.5–72.2 |
| Qwen4 UD-IQ2_XXS | 23.4 | 12.0 | 90 | 142 | 79.3 | 76.7 | 74.0 | 66.7 | 33.7 | 85.2 | **69.3** | 67.0–71.5 |
| Qwen4 UD-IQ1_M | 22.4 | 11.1 | 98 | 146 | 78.0 | 76.0 | 73.0 | 65.2 | 34.3 | 82.5 | **68.2** | 65.8–70.5 |
| Qwen4 UD-IQ1_S | 21.3 | 10.1 | 99 | 150 | 79.3 | 72.0 | 71.3 | 61.1 | 32.6 | 86.0 | **67.1** | 64.7–69.4 |
| Qwen4 Strata Compact | 23.0 | 15.2 | 96 | 149 | 66.7 | 71.3 | 73.7 | 53.5 | 28.6 | 76.0 | **61.6** | 59.1–64.1 |

Qwen4 file sizes include its 11.5 GB n-gram table, which stays off the GPU, so VRAM follows the main weights rather than the file size. Strata Compact is the 11.49 GB pack plus the 11.52 GB PLE-Q4 table.

Each Qwen4 arm against Gemma 4 12B Q4_K_M, paired on the same questions. "Loses" means the whole 95% CI of the difference is below 0.

| Qwen4 arm | Difference (points) | 95% CI | Verdict |
|---|---:|---|---|
| IQ3_XXS | +1.1 | −1.1 to +3.3 | tie |
| Q2_K_XL | +0.1 | −2.3 to +2.4 | tie |
| IQ3_S | −0.4 | −2.8 to +1.9 | tie |
| Q3_K_XL | −1.1 | −3.4 to +1.3 | tie |
| IQ2_M | −1.5 | −3.8 to +0.8 | tie |
| IQ2_XS | −1.9 | −4.2 to +0.4 | tie |
| IQ2_S | −2.4 | −4.7 to −0.1 | **loses** |
| IQ2_XXS | −3.0 | −5.4 to −0.5 | **loses** |
| IQ1_M | −4.1 | −6.5 to −1.7 | **loses** |
| IQ1_S | −5.2 | −7.6 to −2.9 | **loses** |
| Strata Compact | −10.6 | −13.3 to −8.1 | **loses** |

### Coding decides it

Gemma 4 leads LiveCodeBench by 14 to 23 points. Qwen4 at IQ2_M and above leads GPQA by 10 to 17 points. Take one track out and recompute the difference:

| Qwen4 arm | without MATH | without MMLU-Pro | without IndoMMLU | without GPQA | without LiveCodeBench | without Tools |
|---|---:|---:|---:|---:|---:|---:|
| IQ3_XXS | +0.8 | +0.2 | +1.0 | −2.1 | **+4.6** | +2.1 |
| Q2_K_XL | −0.4 | −0.8 | +0.2 | **−2.4** | **+2.9** | +0.9 |
| IQ3_S | −0.9 | −1.1 | −0.7 | **−3.5** | **+2.9** | +0.9 |
| Q3_K_XL | −1.1 | −2.2 | −1.2 | **−4.0** | +2.5 | −0.3 |
| IQ2_M | −2.0 | **−2.7** | −1.7 | **−3.8** | +1.9 | −1.1 |
| IQ2_XS | −1.6 | −2.5 | −2.3 | **−4.1** | +1.2 | −2.1 |
| IQ2_S | **−2.7** | **−3.1** | −2.5 | **−4.8** | +0.7 | −2.3 |
| IQ2_XXS | **−3.9** | **−3.7** | **−3.0** | **−4.6** | +0.9 | **−3.4** |
| IQ1_M | **−5.0** | **−4.9** | **−4.2** | **−5.6** | −0.5 | **−4.2** |
| IQ1_S | **−6.6** | **−5.4** | **−5.1** | **−6.1** | −1.5 | **−6.3** |
| Strata Compact | **−10.6** | **−11.8** | **−12.1** | **−11.1** | **−7.2** | **−10.8** |

Bold means the 95% CI excludes 0. Without LiveCodeBench, Q2_K_XL, IQ3_S and IQ3_XXS beat Gemma 4, and the 1-bit losses become ties. Without GPQA, Gemma 4 beats every Qwen4 arm except IQ3_XXS. Strata Compact loses whichever track is left out.

So the answer depends on the work. For code, Gemma 4 12B Q4_K_M is the better pick against any Qwen4 quant up to 3 bits. For knowledge and science questions, Qwen4 at Q2_K_XL, IQ3_S or IQ3_XXS is better. At 1 bit Qwen4 loses overall and only ties once coding is left out. Strata Compact loses either way.

## What was run

| | |
|---|---|
| GPU | one NVIDIA A10G, 24 GB, on [Modal](https://modal.com) |
| Runtime | llama.cpp `llama-server` (`ghcr.io/ggml-org/llama.cpp:server-cuda`), every layer on the GPU (`-ngl 999`). Strata Compact: the official image `ghcr.io/niko1221/strata:latest-cuda12`, `--tune skip`, otherwise default settings |
| Qwen4 | [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), the 10 UD quants from IQ1_S to Q3_K_XL; [`strata-engine/Qwen4-35B-A3B-Strata`](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) Compact pack + `PLE-Q4.gguf` |
| Gemma 4 | [`unsloth/gemma-4-12b-it-GGUF`](https://huggingface.co/unsloth/gemma-4-12b-it-GGUF), `gemma-4-12b-it-Q4_K_M.gguf` |
| Decoding | greedy (`temperature 0`, `seed 0`), thinking off for both models (`enable_thinking=false`, `reasoning_effort=off`) |
| Quality pass | 8 parallel slots, 4,096 tokens of context each, `--cache-ram 0` |
| Cut-off rerun | every answer that hit the token cap is asked again with 4× the cap (4 slots, 12,288 tokens each) and replaces the first answer |
| Speed | 16 prompts from the test set (4 each from MATH, MMLU-Pro, GPQA, LiveCodeBench), 256 tokens each, 1 slot, median tok/s. MTP: `--spec-type draft-mtp --spec-draft-n-max 2` (llama.cpp), `--mtp on` (Strata) |

| Track | Questions | Source | Scoring |
|---|---:|---|---|
| MATH | 150 | MATH-500, levels 4 and 5 of a seeded 300-question sample | last `\boxed{}` against the answer, with `math-verify` |
| MMLU-Pro | 300 | seeded sample | last `Answer: X`, 10 options |
| IndoMMLU | 300 | seeded sample | last `Jawaban: X` |
| GPQA | 198 | GPQA Diamond, all questions, options shuffled with a fixed seed | last `Answer: X` |
| LiveCodeBench | 175 | `code_generation_lite` test6 (problems from 2025-01 to 2025-04) | the code runs against up to 20 tests, 6 s each |
| Tools | 400 | BFCL v3: simple, multiple, parallel, irrelevance, 100 each | function name and argument values, checked as in BFCL's AST check |

Answers that can't be parsed, or that still hit the cap after the rerun, count as wrong. The 95% CIs come from a bootstrap with 10,000 resamples, stratified by track and paired on the same questions when two arms are compared.

## Rerun it

You need [uv](https://docs.astral.sh/uv/), a [Modal](https://modal.com) account and a Hugging Face token. The models download inside Modal, so your own machine needs no GPU.

1. Get the code.
   ```sh
   git clone https://github.com/arielfikru/qwen4-quant-duel && cd qwen4-quant-duel
   ```
2. Log in to Modal. New accounts get free monthly credit.
   ```sh
   uv tool install modal && modal setup
   ```
3. Open [huggingface.co/datasets/Idavidrein/gpqa](https://huggingface.co/datasets/Idavidrein/gpqa), log in, accept the terms, then export a token from that account.
   ```sh
   export HF_TOKEN=hf_...
   ```
4. Run.
   ```sh
   ./reproduce.sh          # quick check: Gemma 4 Q4_K_M, IQ1_M, IQ2_M, Q2_K_XL
   ./reproduce.sh all      # every arm in the table, Strata included
   ```
5. Compare `results/table.md` (your run) with `results/published/table.md` (this run).

| Run | GPU time | Cost on Modal (estimate) | Wall time |
|---|---:|---:|---:|
| quick (4 arms) | about 6 h | about $8 | 2.5 to 3 h |
| all (12 arms) | about 15 h | about $20 | 4 to 5 h |

The estimates come from this run's timings. `reproduce.sh` does five things:

1. Builds the GPQA and LiveCodeBench question files and checks them against `data/SHA256SUMS`, so you know you have the same questions.
2. Runs a 4-question smoke test on one arm.
3. Moves the published results to `results/published/` and runs the arms.
4. Reruns cut-off answers with 4× the token cap.
5. Writes `results/table.md`.

To run other arms, pass their names from `ARMS` in `bench.py`, for example `./reproduce.sh qwen4-iq1-s,gemma4-12b-q4km`.

Expect your numbers to land within a point or two of the published ones, not to match exactly. GPU kernels, llama.cpp builds and the 6 s test timeout vary between runs.

To check a single answer without rerunning anything: `results/<arm>.jsonl` holds every first-pass answer with its verdict, `results/cut/<arm>.jsonl` holds the reruns, and `python3 analyze.py` rebuilds the tables from those files.

## Files

| File | What it does |
|---|---|
| `reproduce.sh` | the five steps above |
| `bench.py` | Modal runner for the llama.cpp arms: download, serve, ask, grade, speed test |
| `strata_bench.py` | the same for Strata Compact, in the official Strata image |
| `prep.py`, `prep_tools.py` | build `data/items.jsonl` (MATH, MMLU-Pro, IndoMMLU) and `data/tools.jsonl` (BFCL); both are committed |
| `prep_gpqa.py`, `prep_lcb.py` | build `data/gpqa.jsonl` and `data/lcb.jsonl`; not committed, see below |
| `make_scoreboard.py` | renders `results/scoreboard.png` from `results/summary.json` |
| `analyze.py` | tables, bootstrap CIs, paired and leave-one-track-out comparisons |
| `regrade_lcb.py` | regrades stored LiveCodeBench answers (used once, see Limits) |
| `results/` | per-question answers and verdicts, summaries, `table.md`, `table_first_pass.md` |

GPQA's authors ask that the questions not be republished, so `data/gpqa.jsonl` is not here and GPQA answers in `results/` keep only the verdict. LiveCodeBench encodes its hidden tests to keep them out of training data, so the decoded `data/lcb.jsonl` is not here either. The two scripts rebuild the exact files, and `data/SHA256SUMS` lets you check that. `data/items.jsonl` also holds HumanEval and MATH levels 1 to 3 from a pilot run; `load_items()` in `bench.py` leaves them out.

Revisions used:

| Input | Revision |
|---|---|
| `unsloth/Qwen4-35B-A3B-GGUF` | `3260a77d6f04ad2a5b227b1915b6a1d148140fad` |
| `strata-engine/Qwen4-35B-A3B-Strata` | `7075570aadec5c33168c9295521d032bc2b83c48` |
| `unsloth/gemma-4-12b-it-GGUF` | `fc034cfff751157913579611efad8462ac1be606` |
| `HuggingFaceH4/MATH-500` | `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be` |
| `TIGER-Lab/MMLU-Pro` | `b189ec765aa7ed75c8acfea42df31fdae71f97be` |
| `indolem/IndoMMLU` | `df6d6d348d7f8a0b1c98b56f4443977b60fae0f5` |
| `livecodebench/code_generation_lite` | `0fe84c3912ea0c4d4a78037083943e8f0c4dd505` |
| `gorilla-llm/Berkeley-Function-Calling-Leaderboard` | `61fc0608cfd831fcfbbaa676ebdfef0ed963eeda` |
| llama.cpp image tag, resolved 2026-12-11 after the run | `sha256:70e728349485052fab2736f1b0c168834557e599a118f7b549d4ad5427d8c3a1` |
| Strata image tag, resolved 2026-12-11 after the run | `sha256:670fb5d4f5c68897023c0a83447e84919236618da972f53a82f109386b4b1e83` |

The scripts download the latest revision of each input. The image tags move over time and the exact build that ran was not recorded, so treat the two image digests as the closest pin available.

## Limits

- **Thinking was off** for both models. With thinking on, both would score differently, mostly on MATH, GPQA and LiveCodeBench, and use far more tokens.
- **Token cap.** The first pass capped answers at 768 to 2,048 tokens, and Gemma 4 hit the cap most often (141 answers). Before the 4× rerun, Q2_K_XL, IQ3_S and IQ3_XXS beat Gemma 4; after it they tie. `results/table_first_pass.md` has the first-pass table. After the rerun Gemma 4 still has 64 answers at the cap, 47 of them on LiveCodeBench. About half repeat themselves; the rest are long answers still in progress, so its coding score may be a little low.
- **Gemma 4 ran without MTP.** It has an MTP head that was not used, so its speed is a lower bound.
- **One seed, greedy decoding.** Differences of 1 to 2 points are noise; use the paired CIs.
- **LiveCodeBench test6 is from early 2025,** before both models were released, so either may have seen those problems in training.
- **Strata Compact ran with the Q4 PLE table.** On machines with a lot of RAM Strata picks the Q8 table, which was not tested. Strata's Balanced and Ultra packs were not tested.
- **Strata Compact's score was checked for harness errors.** In the first pass, of 226 questions that IQ2_M got right and Strata Compact got wrong, 183 were complete answers in the right format with the wrong choice, 41 were cut off and 2 had no answer to parse.
- **LiveCodeBench grader bug.** The first grader imported `from math import *` without restoring Python's builtins, which broke `pow(a, b, mod)`. `regrade_lcb.py` regraded every stored answer with the fixed grader, and no arm moved by more than 2 problems.
- **Container reuse.** Modal reused a container between arms once, so UD-Q2_K_XL first loaded another arm's file. That result was thrown away and rerun after the fix (one model folder per arm, in `run_arm`). File size and VRAM match the intended model for every result here.
