# LASER Win Summary

Serving CSV: `full-results/serving-20260909-qwen-ladder/tfix015-ablation/qwen-gsm8k-n2x4/summary/qwen_n2x4-t015_comm-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_gsm8k, median, n=1/1) | 2.93% | 16147.9 | 16620.3 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | 0.30% | 12169.2 | 12205.5 |
| laser-comm-only-32-22 @ ar=48 (openai_gsm8k, median, n=1/1) | -0.01% | 11052.7 | 11051.1 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.16% | 1420.25 | 1417.97 |
| laser-comm-only-32-22 @ ar=40 (openai_gsm8k, median, n=1/1) | -0.23% | 9355.18 | 9334.12 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_gsm8k, median, n=1/1) | 2.92% | 22437.6 | 23093.6 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | 0.30% | 16908.1 | 16958 |
| laser-comm-only-32-22 @ ar=48 (openai_gsm8k, median, n=1/1) | -0.01% | 15358.1 | 15355.9 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.16% | 1971.9 | 1968.73 |
| laser-comm-only-32-22 @ ar=40 (openai_gsm8k, median, n=1/1) | -0.23% | 12999.7 | 12970.5 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_gsm8k, median, n=1/1) | 30.95% | 124.31 | 85.833 |
| laser-comm-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | 21.62% | 84.8493 | 66.5032 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | 10.75% | 64.7453 | 57.7852 |
| laser-comm-only-32-22 @ ar=48 (openai_gsm8k, median, n=1/1) | 3.19% | 56.5215 | 54.7192 |
| laser-comm-only-32-22 @ ar=40 (openai_gsm8k, median, n=1/1) | 1.13% | 49.7268 | 49.1659 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_gsm8k, median, n=1/1) | 30.77% | 32252.6 | 22329.9 |
| laser-comm-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | 21.41% | 21804.8 | 17135.9 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | 10.83% | 16677.5 | 14872.2 |
| laser-comm-only-32-22 @ ar=48 (openai_gsm8k, median, n=1/1) | 3.20% | 14540.5 | 14074.5 |
| laser-comm-only-32-22 @ ar=40 (openai_gsm8k, median, n=1/1) | 1.08% | 12780.4 | 12641.8 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_gsm8k, median, n=1/1) | 29.14% | 501.685 | 355.499 |
| laser-comm-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | 17.94% | 180.787 | 148.348 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | 10.19% | 142.967 | 128.398 |
| laser-comm-only-32-22 @ ar=48 (openai_gsm8k, median, n=1/1) | 4.39% | 121.679 | 116.34 |
| laser-comm-only-32-22 @ ar=40 (openai_gsm8k, median, n=1/1) | 0.92% | 101.189 | 100.259 |
