# LASER Win Summary

Serving CSV: `full-results/serving-20260909-qwen-eager-ladder/qwen-humaneval-n4x2/summary/qwen_n4x2_comm-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 0.81% | 13490.7 | 13600.1 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 0.04% | 12186.4 | 12191 |
| laser-comm-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | -0.06% | 1419.43 | 1418.61 |
| laser-comm-only-32-22 @ ar=12 (openai_openai_humaneval, median, n=1/1) | -0.21% | 2761.46 | 2755.69 |
| laser-comm-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | -0.25% | 10955.1 | 10927.5 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 0.81% | 23060.5 | 23247.9 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 0.04% | 20828.7 | 20836.7 |
| laser-comm-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | -0.06% | 2423.17 | 2421.77 |
| laser-comm-only-32-22 @ ar=12 (openai_openai_humaneval, median, n=1/1) | -0.21% | 4717.94 | 4708.07 |
| laser-comm-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | -0.26% | 18725.4 | 18676.6 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 2.78% | 143.617 | 139.622 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 1.59% | 109.81 | 108.065 |
| laser-comm-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 0.31% | 86.8333 | 86.5667 |
| laser-comm-only-32-22 @ ar=40 (openai_openai_humaneval, median, n=1/1) | -3.19% | 69.3191 | 71.5279 |
| laser-comm-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | -3.32% | 34.8681 | 36.0267 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 3.06% | 37233.9 | 36094.6 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 1.64% | 28263.6 | 27799.6 |
| laser-comm-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 0.37% | 22356.7 | 22273.3 |
| laser-comm-only-32-22 @ ar=40 (openai_openai_humaneval, median, n=1/1) | -3.18% | 17820 | 18386.2 |
| laser-comm-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | -3.33% | 8963.01 | 9261.1 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 2.10% | 650.612 | 636.94 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 1.77% | 246.919 | 242.542 |
| laser-comm-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | -1.74% | 189.422 | 192.711 |
| laser-comm-only-32-22 @ ar=40 (openai_openai_humaneval, median, n=1/1) | -2.26% | 147.679 | 151.021 |
| laser-comm-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | -3.50% | 71.8523 | 74.3683 |
