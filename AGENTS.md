# Instructions for a coding agent

Your user wants to check the claim in `README.md`: that Qwen4-35B-A3B at 1 to 3 bits does not beat Gemma 4 12B Q4_K_M. Rerun the benchmark and report whether your numbers agree with `results/table.md`.

## Before you spend money

1. Read `README.md`, `reproduce.sh`, `bench.py` and `analyze.py`. Each is short.
2. Tell your user the cost before the first `modal run`: the quick run is about 6 GPU-hours (about $8 on Modal, 2.5 to 3 hours wall time); `all` is about 15 GPU-hours (about $20, 4 to 5 hours). Wait for their go-ahead.
3. Your user has to do two things you can't:
   - run `modal setup` (a browser login)
   - accept the terms at https://huggingface.co/datasets/Idavidrein/gpqa and give you an `HF_TOKEN` from that account

## Run

```sh
./reproduce.sh          # quick: gemma4-12b-q4km, qwen4-iq1-m, qwen4-iq2-m, qwen4-q2-k-xl
./reproduce.sh all      # every arm, Strata Compact included
```

`reproduce.sh` stops on its own if the rebuilt question files differ from `data/SHA256SUMS`. If that happens, report it; do not change the checksums.

The run takes hours. Run it in the background and check on it, rather than blocking on it.

## Check the run before you trust it

For each arm, open `results/<arm>.summary.json`:

- `size_gb` should match the file sizes in the README table (for example 22.35 for `qwen4-iq1-m`, 7.12 for `gemma4-12b-q4km`). A much larger number means a container held another arm's files.
- `vram_after_load_mib` should be close to the README's VRAM column.
- `errors` should be 0 and `had_reasoning` should be 0 (thinking off).
- `n` should be 1523.

If an arm fails, read its `results/<arm>.error.json`, fix the cause, delete that arm's files in `results/`, and rerun only that arm: `modal run bench.py --arms <arm>` then `modal run bench.py --arms <arm> --cut`.

## Report

Compare `results/table.md` (your run) with `results/published/table.md` (the published run). For each arm, give your score, the published score and the difference, then the verdict against `gemma4-12b-q4km` from the paired table in each file. Scores within about 2 points of each other agree; GPU kernels, llama.cpp builds and test timeouts vary between runs. Say plainly whether the README's conclusion holds on your run, and quote any arm whose verdict changed.

Do not edit `results/published/`, the graders in `bench.py`, or `data/`. If you think a grader is wrong, show a question where it gives the wrong verdict, regrade with your fix as a separate table, and report both tables.
