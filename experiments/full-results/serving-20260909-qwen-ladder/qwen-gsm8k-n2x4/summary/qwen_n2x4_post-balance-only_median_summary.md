# LASER Win Summary

Serving CSV: `full-results/serving-20260909-qwen-eager-ladder/qwen-gsm8k-n2x4/summary/qwen_n2x4_post-balance-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=88 (openai_gsm8k, median, n=1/1) | 12.99% | 14701.5 | 16611 |
| laser-pb-only-32-22 @ ar=74 (openai_gsm8k, median, n=1/1) | 2.79% | 16147.9 | 16597.8 |
| laser-pb-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | 0.45% | 14019.8 | 14082.9 |
| laser-pb-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | -0.09% | 12169.2 | 12158.2 |
| laser-pb-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.30% | 1420.25 | 1416.02 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=88 (openai_gsm8k, median, n=1/1) | 12.99% | 20428 | 23081.7 |
| laser-pb-only-32-22 @ ar=74 (openai_gsm8k, median, n=1/1) | 2.78% | 22437.6 | 23062.2 |
| laser-pb-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | 0.45% | 19480.9 | 19568.4 |
| laser-pb-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | -0.09% | 16908.1 | 16892.4 |
| laser-pb-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.30% | 1971.9 | 1966.02 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=88 (openai_gsm8k, median, n=1/1) | 39.59% | 173.029 | 104.529 |
| laser-pb-only-32-22 @ ar=74 (openai_gsm8k, median, n=1/1) | 32.31% | 124.31 | 84.1482 |
| laser-pb-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | 18.87% | 84.8493 | 68.8371 |
| laser-pb-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | 6.84% | 64.7453 | 60.3152 |
| laser-pb-only-32-22 @ ar=48 (openai_gsm8k, median, n=1/1) | -0.07% | 56.5215 | 56.5623 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=88 (openai_gsm8k, median, n=1/1) | 39.65% | 64556.5 | 38961.4 |
| laser-pb-only-32-22 @ ar=74 (openai_gsm8k, median, n=1/1) | 30.14% | 32252.6 | 22532.8 |
| laser-pb-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | 18.78% | 21804.8 | 17708.8 |
| laser-pb-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | 6.92% | 16677.5 | 15523.1 |
| laser-pb-only-32-22 @ ar=48 (openai_gsm8k, median, n=1/1) | 0.03% | 14540.5 | 14536.3 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | 15.04% | 180.787 | 153.592 |
| laser-pb-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | 6.10% | 142.967 | 134.253 |
| laser-pb-only-32-22 @ ar=48 (openai_gsm8k, median, n=1/1) | 1.56% | 121.679 | 119.784 |
| laser-pb-only-32-22 @ ar=40 (openai_gsm8k, median, n=1/1) | -4.84% | 101.189 | 106.085 |
| laser-pb-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -8.47% | 62.6139 | 67.9177 |
