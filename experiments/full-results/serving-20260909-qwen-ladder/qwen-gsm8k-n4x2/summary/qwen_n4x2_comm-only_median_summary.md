# LASER Win Summary

Serving CSV: `full-results/serving-20260909-qwen-eager-ladder/qwen-gsm8k-n4x2/summary/qwen_n4x2_comm-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | -0.16% | 13868.7 | 13846.7 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.17% | 1420.17 | 1417.75 |
| laser-comm-only-32-22 @ ar=12 (openai_gsm8k, median, n=1/1) | -0.29% | 2762.23 | 2754.25 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | -0.39% | 12264.1 | 12216.5 |
| laser-comm-only-32-22 @ ar=24 (openai_gsm8k, median, n=1/1) | -0.45% | 5552.11 | 5526.98 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | -0.16% | 19271 | 19240.7 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.17% | 1971.79 | 1968.43 |
| laser-comm-only-32-22 @ ar=12 (openai_gsm8k, median, n=1/1) | -0.29% | 3838.88 | 3827.79 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | -0.39% | 17039 | 16973.2 |
| laser-comm-only-32-22 @ ar=24 (openai_gsm8k, median, n=1/1) | -0.45% | 7714.71 | 7679.79 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=88 (openai_gsm8k, median, n=1/1) | -0.22% | 187.675 | 188.089 |
| laser-comm-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | -0.42% | 101.563 | 101.992 |
| laser-comm-only-32-22 @ ar=74 (openai_gsm8k, median, n=1/1) | -1.54% | 149.015 | 151.307 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -4.50% | 33.5563 | 35.0667 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | -5.40% | 73.1262 | 77.0719 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | -0.74% | 26103 | 26295.5 |
| laser-comm-only-32-22 @ ar=88 (openai_gsm8k, median, n=1/1) | -1.79% | 62100.8 | 63211.4 |
| laser-comm-only-32-22 @ ar=74 (openai_gsm8k, median, n=1/1) | -2.67% | 39640.1 | 40699.7 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -4.46% | 8622.01 | 9006.14 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | -5.42% | 18805.4 | 19824.4 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | -1.82% | 227.41 | 231.546 |
| laser-comm-only-32-22 @ ar=88 (openai_gsm8k, median, n=1/1) | -2.60% | 10993.8 | 11279.7 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | -4.93% | 154.787 | 162.424 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -5.35% | 64.0976 | 67.5248 |
| laser-comm-only-32-22 @ ar=40 (openai_gsm8k, median, n=1/1) | -6.39% | 110.741 | 117.823 |
