# LASER Win Summary

Serving CSV: `full-results/serving-20260909-qwen235b/qwen235b-gsm8k/summary/qwen235b_n2x4-tp4dp2_comm-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=13 (openai_gsm8k, median, n=1/1) | 0.50% | 1816.63 | 1825.67 |
| laser-comm-only-32-22 @ ar=9 (openai_gsm8k, median, n=1/1) | 0.41% | 1718.32 | 1725.44 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.11% | 1272.99 | 1271.57 |
| laser-comm-only-32-22 @ ar=4 (openai_gsm8k, median, n=1/1) | -0.35% | 879.843 | 876.774 |
| laser-comm-only-32-22 @ ar=2 (openai_gsm8k, median, n=1/1) | -0.55% | 459.904 | 457.356 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=13 (openai_gsm8k, median, n=1/1) | 0.50% | 2524.49 | 2537.06 |
| laser-comm-only-32-22 @ ar=9 (openai_gsm8k, median, n=1/1) | 0.41% | 2386.96 | 2396.85 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.11% | 1769.11 | 1767.13 |
| laser-comm-only-32-22 @ ar=4 (openai_gsm8k, median, n=1/1) | -0.35% | 1223.16 | 1218.89 |
| laser-comm-only-32-22 @ ar=2 (openai_gsm8k, median, n=1/1) | -0.55% | 638.174 | 634.638 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=13 (openai_gsm8k, median, n=1/1) | 0.56% | 382.393 | 380.261 |
| laser-comm-only-32-22 @ ar=9 (openai_gsm8k, median, n=1/1) | 0.47% | 377.602 | 375.839 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.37% | 256.334 | 257.293 |
| laser-comm-only-32-22 @ ar=4 (openai_gsm8k, median, n=1/1) | -1.61% | 192.403 | 195.492 |
| laser-comm-only-32-22 @ ar=2 (openai_gsm8k, median, n=1/1) | -3.45% | 138.259 | 143.024 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=9 (openai_gsm8k, median, n=1/1) | 0.85% | 100105 | 99249.8 |
| laser-comm-only-32-22 @ ar=13 (openai_gsm8k, median, n=1/1) | 0.84% | 172863 | 171406 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.38% | 65810.2 | 66057.8 |
| laser-comm-only-32-22 @ ar=4 (openai_gsm8k, median, n=1/1) | -1.68% | 49395 | 50226.5 |
| laser-comm-only-32-22 @ ar=2 (openai_gsm8k, median, n=1/1) | -3.42% | 35525.6 | 36738.9 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=9 (openai_gsm8k, median, n=1/1) | 3.59% | 6264.69 | 6039.95 |
| laser-comm-only-32-22 @ ar=13 (openai_gsm8k, median, n=1/1) | 1.24% | 75331.7 | 74400.8 |
| laser-comm-only-32-22 @ ar=4 (openai_gsm8k, median, n=1/1) | 0.76% | 335.549 | 332.992 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.24% | 420.667 | 421.674 |
| laser-comm-only-32-22 @ ar=2 (openai_gsm8k, median, n=1/1) | -1.94% | 252.274 | 257.177 |
