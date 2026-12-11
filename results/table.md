| Arm | Group | VRAM MiB | tok/s | tok/s +MTP | MATH L4-5 | MMLU-Pro | IndoMMLU | GPQA-D | LiveCodeBench | BFCL tools | **Score** | 95% CI | cut off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen4-iq3-xxs | Qwen4 GGUF | 17395 | 82.3 | 137.0 | 80.0 | 81.3 | 78.3 | 78.8 | 39.4 | 82.0 | **73.3** | 71.1–75.5 | 4 |
| qwen4-q2-k-xl | Qwen4 GGUF | 16417 | 91.2 | 144.0 | 80.0 | 80.3 | 76.0 | 74.2 | 41.7 | 81.5 | **72.3** | 70.0–74.6 | 6 |
| gemma4-12b-q4km | dense | 11569 | 53.8 | – | 77.3 | 76.0 | 76.7 | 61.6 | 56.0 | 85.8 | **72.2** | 69.8–74.5 | 64 |
| qwen4-iq3-s | Qwen4 GGUF | 18385 | 85.9 | 137.6 | 79.3 | 79.0 | 78.0 | 76.8 | 38.9 | 79.0 | **71.8** | 69.5–74.1 | 5 |
| qwen4-q3-k-xl | Qwen4 GGUF | 19469 | 83.2 | 137.0 | 76.7 | 80.7 | 76.3 | 75.3 | 37.1 | 81.0 | **71.2** | 68.8–73.5 | 1 |
| qwen4-iq2-m | Qwen4 GGUF | 15399 | 90.0 | 143.7 | 78.0 | 80.0 | 76.0 | 71.2 | 37.1 | 81.8 | **70.7** | 68.3–73.0 | 6 |
| qwen4-iq2-xs | Qwen4 GGUF | 13359 | 78.8 | 131.7 | 74.0 | 77.0 | 76.7 | 70.7 | 38.9 | 84.8 | **70.3** | 68.0–72.7 | 16 |
| qwen4-iq2-s | Qwen4 GGUF | 14375 | 84.4 | 134.7 | 76.0 | 77.0 | 74.3 | 71.2 | 37.7 | 82.5 | **69.8** | 67.5–72.2 | 0 |
| qwen4-iq2-xxs | Qwen4 GGUF | 12332 | 90.1 | 142.2 | 79.3 | 76.7 | 74.0 | 66.7 | 33.7 | 85.2 | **69.3** | 67.0–71.5 | 11 |
| qwen4-iq1-m | Qwen4 GGUF | 11331 | 98.3 | 145.9 | 78.0 | 76.0 | 73.0 | 65.2 | 34.3 | 82.5 | **68.2** | 65.8–70.5 | 16 |
| qwen4-iq1-s | Qwen4 GGUF | 10305 | 98.8 | 149.5 | 79.3 | 72.0 | 71.3 | 61.1 | 32.6 | 86.0 | **67.1** | 64.7–69.4 | 50 |
| strata-compact | Strata | 15529 | 96.3 | 149.4 | 66.7 | 71.3 | 73.7 | 53.5 | 28.6 | 76.0 | **61.6** | 59.1–64.1 | 45 |

### Each low-bit Qwen4 arm vs each dense arm (paired bootstrap on the same items)

| Qwen4 arm | Dense arm | Δ score (pts) | 95% CI | Verdict |
|---|---|---:|---|---|
| qwen4-iq3-xxs | gemma4-12b-q4km | +1.1 | -1.1 to +3.3 | no clear difference |
| qwen4-q2-k-xl | gemma4-12b-q4km | +0.1 | -2.3 to +2.4 | no clear difference |
| qwen4-iq3-s | gemma4-12b-q4km | -0.4 | -2.8 to +1.9 | no clear difference |
| qwen4-q3-k-xl | gemma4-12b-q4km | -1.1 | -3.4 to +1.3 | no clear difference |
| qwen4-iq2-m | gemma4-12b-q4km | -1.5 | -3.8 to +0.8 | no clear difference |
| qwen4-iq2-xs | gemma4-12b-q4km | -1.9 | -4.2 to +0.4 | no clear difference |
| qwen4-iq2-s | gemma4-12b-q4km | -2.4 | -4.7 to -0.1 | dense better |
| qwen4-iq2-xxs | gemma4-12b-q4km | -3.0 | -5.4 to -0.5 | dense better |
| qwen4-iq1-m | gemma4-12b-q4km | -4.1 | -6.5 to -1.7 | dense better |
| qwen4-iq1-s | gemma4-12b-q4km | -5.2 | -7.6 to -2.9 | dense better |
| strata-compact | gemma4-12b-q4km | -10.6 | -13.3 to -8.1 | dense better |

### Leave one track out: Qwen4 minus Gemma 4 12B, score over the other five tracks

Δ in points; `*` = 95% paired CI excludes 0 (2,000 resamples).

| Qwen4 arm | vs | without MATH L4-5 | without MMLU-Pro | without IndoMMLU | without GPQA-D | without LiveCodeBench | without BFCL tools |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen4-iq3-xxs | gemma4-12b-q4km | +0.8 | +0.2 | +1.0 | -2.1 | +4.6* | +2.1 |
| qwen4-q2-k-xl | gemma4-12b-q4km | -0.4 | -0.8 | +0.2 | -2.4* | +2.9* | +0.9 |
| qwen4-iq3-s | gemma4-12b-q4km | -0.9 | -1.1 | -0.7 | -3.5* | +2.9* | +0.9 |
| qwen4-q3-k-xl | gemma4-12b-q4km | -1.1 | -2.2 | -1.2 | -4.0* | +2.5 | -0.3 |
| qwen4-iq2-m | gemma4-12b-q4km | -2.0 | -2.7* | -1.7 | -3.8* | +1.9 | -1.1 |
| qwen4-iq2-xs | gemma4-12b-q4km | -1.6 | -2.5 | -2.3 | -4.1* | +1.2 | -2.1 |
| qwen4-iq2-s | gemma4-12b-q4km | -2.7* | -3.1* | -2.5 | -4.8* | +0.7 | -2.3 |
| qwen4-iq2-xxs | gemma4-12b-q4km | -3.9* | -3.7* | -3.0* | -4.6* | +0.9 | -3.4* |
| qwen4-iq1-m | gemma4-12b-q4km | -5.0* | -4.9* | -4.2* | -5.6* | -0.5 | -4.2* |
| qwen4-iq1-s | gemma4-12b-q4km | -6.6* | -5.4* | -5.1* | -6.1* | -1.5 | -6.3* |
| strata-compact | gemma4-12b-q4km | -10.6* | -11.8* | -12.1* | -11.1* | -7.2* | -10.8* |
