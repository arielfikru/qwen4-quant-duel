| Arm | Group | VRAM MiB | tok/s | tok/s +MTP | MATH L4-5 | MMLU-Pro | IndoMMLU | GPQA-D | LiveCodeBench | BFCL tools | **Score** | 95% CI | cut off |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen4-iq3-xxs | Qwen4 GGUF | 17395 | 82.3 | 137.0 | 77.3 | 80.7 | 77.7 | 76.8 | 39.4 | 82.0 | **72.3** | 70.0–74.6 | 38 |
| qwen4-q2-k-xl | Qwen4 GGUF | 16417 | 91.2 | 144.0 | 77.3 | 79.0 | 75.7 | 73.2 | 41.1 | 81.5 | **71.3** | 69.0–73.6 | 42 |
| qwen4-iq3-s | Qwen4 GGUF | 18385 | 85.9 | 137.6 | 78.0 | 78.3 | 77.7 | 75.3 | 39.4 | 79.0 | **71.3** | 68.9–73.6 | 38 |
| qwen4-q3-k-xl | Qwen4 GGUF | 19469 | 83.2 | 137.0 | 75.3 | 79.7 | 76.3 | 74.2 | 35.4 | 80.8 | **70.3** | 67.9–72.6 | 33 |
| qwen4-iq2-m | Qwen4 GGUF | 15399 | 90.0 | 143.7 | 75.3 | 76.7 | 75.7 | 69.7 | 36.6 | 81.8 | **69.3** | 66.9–71.7 | 51 |
| qwen4-iq2-xs | Qwen4 GGUF | 13359 | 78.8 | 131.7 | 72.0 | 75.0 | 76.7 | 68.2 | 36.6 | 84.8 | **68.9** | 66.5–71.2 | 60 |
| gemma4-12b-q4km | dense | 11569 | 53.8 | – | 72.0 | 69.7 | 76.7 | 61.1 | 46.3 | 85.8 | **68.6** | 66.1–71.0 | 141 |
| qwen4-iq2-s | Qwen4 GGUF | 14375 | 84.4 | 134.7 | 72.7 | 74.0 | 74.3 | 70.2 | 37.1 | 82.5 | **68.5** | 66.1–70.8 | 38 |
| qwen4-iq2-xxs | Qwen4 GGUF | 12332 | 90.1 | 142.2 | 77.3 | 75.7 | 73.7 | 65.2 | 32.6 | 85.2 | **68.3** | 65.9–70.6 | 55 |
| qwen4-iq1-m | Qwen4 GGUF | 11331 | 98.3 | 145.9 | 75.3 | 75.3 | 73.0 | 60.6 | 33.1 | 82.5 | **66.7** | 64.2–69.0 | 65 |
| qwen4-iq1-s | Qwen4 GGUF | 10305 | 98.8 | 149.5 | 65.3 | 69.3 | 71.3 | 52.5 | 31.4 | 86.0 | **62.7** | 60.2–65.1 | 161 |
| strata-compact | Strata | 15529 | 96.3 | 149.4 | 60.7 | 69.0 | 73.7 | 48.5 | 27.4 | 76.0 | **59.2** | 56.7–61.7 | 114 |

### Each low-bit Qwen4 arm vs each dense arm (paired bootstrap on the same items)

| Qwen4 arm | Dense arm | Δ score (pts) | 95% CI | Verdict |
|---|---|---:|---|---|
| qwen4-iq3-xxs | gemma4-12b-q4km | +3.7 | +1.5 to +6.0 | Qwen4 better |
| qwen4-q2-k-xl | gemma4-12b-q4km | +2.7 | +0.4 to +5.1 | Qwen4 better |
| qwen4-iq3-s | gemma4-12b-q4km | +2.7 | +0.3 to +5.0 | Qwen4 better |
| qwen4-q3-k-xl | gemma4-12b-q4km | +1.7 | -0.6 to +4.0 | no clear difference |
| qwen4-iq2-m | gemma4-12b-q4km | +0.7 | -1.6 to +3.0 | no clear difference |
| qwen4-iq2-xs | gemma4-12b-q4km | +0.3 | -2.0 to +2.6 | no clear difference |
| qwen4-iq2-s | gemma4-12b-q4km | -0.1 | -2.4 to +2.2 | no clear difference |
| qwen4-iq2-xxs | gemma4-12b-q4km | -0.3 | -2.8 to +2.1 | no clear difference |
| qwen4-iq1-m | gemma4-12b-q4km | -1.9 | -4.3 to +0.4 | no clear difference |
| qwen4-iq1-s | gemma4-12b-q4km | -5.9 | -8.4 to -3.5 | dense better |
| strata-compact | gemma4-12b-q4km | -9.4 | -11.9 to -6.8 | dense better |

### Leave one track out: Qwen4 minus Gemma 4 12B, score over the other five tracks

Δ in points; `*` = 95% paired CI excludes 0 (2,000 resamples).

| Qwen4 arm | vs | without MATH L4-5 | without MMLU-Pro | without IndoMMLU | without GPQA-D | without LiveCodeBench | without BFCL tools |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen4-iq3-xxs | gemma4-12b-q4km | +3.4* | +2.3 | +4.3* | +1.3 | +5.8* | +5.2* |
| qwen4-q2-k-xl | gemma4-12b-q4km | +2.2 | +1.4 | +3.5* | +0.9 | +4.3* | +4.1* |
| qwen4-iq3-s | gemma4-12b-q4km | +2.0 | +1.5 | +3.0* | +0.4 | +4.6* | +4.6* |
| qwen4-q3-k-xl | gemma4-12b-q4km | +1.4 | +0.1 | +2.1 | -0.6 | +4.2* | +3.1* |
| qwen4-iq2-m | gemma4-12b-q4km | +0.2 | -0.6 | +1.0 | -0.9 | +2.8* | +1.6 |
| qwen4-iq2-xs | gemma4-12b-q4km | +0.3 | -0.7 | +0.3 | -1.1 | +2.3 | +0.5 |
| qwen4-iq2-s | gemma4-12b-q4km | -0.3 | -1.0 | +0.3 | -1.9 | +1.7 | +0.5 |
| qwen4-iq2-xxs | gemma4-12b-q4km | -1.4 | -1.6 | +0.2 | -1.2 | +2.4 | -0.3 |
| qwen4-iq1-m | gemma4-12b-q4km | -3.0* | -3.4* | -1.6 | -2.2 | +0.3 | -1.7 |
| qwen4-iq1-s | gemma4-12b-q4km | -5.8* | -7.0* | -6.0* | -5.4* | -4.1* | -7.2* |
| strata-compact | gemma4-12b-q4km | -9.0* | -11.1* | -10.6* | -8.7* | -7.5* | -9.3* |
