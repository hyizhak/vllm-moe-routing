# LASER Win Summary

Serving CSV: `full-results/serving-20260909-qwen-ladder/qwen-gsm8k-n2x4/summary/qwen_n2x4_comm-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_gsm8k, median, n=1/1) | 1.12% | 16147.9 | 16329.2 |
| laser-comm-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | 0.07% | 14019.8 | 14029.8 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.18% | 1420.25 | 1417.69 |
| laser-comm-only-32-22 @ ar=12 (openai_gsm8k, median, n=1/1) | -0.23% | 2762.17 | 2755.73 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | -0.26% | 12169.2 | 12138.1 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_gsm8k, median, n=1/1) | 1.12% | 22437.6 | 22689 |
| laser-comm-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | 0.07% | 19480.9 | 19494.7 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.18% | 1971.9 | 1968.34 |
| laser-comm-only-32-22 @ ar=12 (openai_gsm8k, median, n=1/1) | -0.23% | 3838.81 | 3829.86 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | -0.26% | 16908.1 | 16864.7 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_gsm8k, median, n=1/1) | 11.88% | 124.31 | 109.54 |
| laser-comm-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | 6.27% | 84.8493 | 79.5252 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | 1.07% | 64.7453 | 64.0557 |
| laser-comm-only-32-22 @ ar=48 (openai_gsm8k, median, n=1/1) | -2.66% | 56.5215 | 58.0249 |
| laser-comm-only-32-22 @ ar=40 (openai_gsm8k, median, n=1/1) | -3.74% | 49.7268 | 51.5872 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_gsm8k, median, n=1/1) | 12.04% | 32252.6 | 28368.1 |
| laser-comm-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | 5.98% | 21804.8 | 20500.5 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | 1.19% | 16677.5 | 16479 |
| laser-comm-only-32-22 @ ar=48 (openai_gsm8k, median, n=1/1) | -2.61% | 14540.5 | 14920.6 |
| laser-comm-only-32-22 @ ar=40 (openai_gsm8k, median, n=1/1) | -3.77% | 12780.4 | 13262 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_gsm8k, median, n=1/1) | 8.79% | 501.685 | 457.569 |
| laser-comm-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | 5.89% | 180.787 | 170.137 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | 0.22% | 142.967 | 142.659 |
| laser-comm-only-32-22 @ ar=48 (openai_gsm8k, median, n=1/1) | -1.66% | 121.679 | 123.696 |
| laser-comm-only-32-22 @ ar=40 (openai_gsm8k, median, n=1/1) | -3.96% | 101.189 | 105.199 |
