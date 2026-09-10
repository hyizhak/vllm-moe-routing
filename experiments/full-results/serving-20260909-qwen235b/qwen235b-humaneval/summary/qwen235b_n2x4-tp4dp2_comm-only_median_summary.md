# LASER Win Summary

Serving CSV: `full-results/serving-20260909-qwen235b/qwen235b-humaneval/summary/qwen235b_n2x4-tp4dp2_comm-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=9 (openai_openai_humaneval, median, n=1/1) | 0.66% | 1420.31 | 1429.73 |
| laser-comm-only-32-22 @ ar=13 (openai_openai_humaneval, median, n=1/1) | 0.61% | 1464.82 | 1473.69 |
| laser-comm-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | 0.08% | 1251.75 | 1252.69 |
| laser-comm-only-32-22 @ ar=4 (openai_openai_humaneval, median, n=1/1) | -0.27% | 875.438 | 873.042 |
| laser-comm-only-32-22 @ ar=2 (openai_openai_humaneval, median, n=1/1) | -0.44% | 458.867 | 456.835 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=9 (openai_openai_humaneval, median, n=1/1) | 0.66% | 2425.7 | 2441.6 |
| laser-comm-only-32-22 @ ar=13 (openai_openai_humaneval, median, n=1/1) | 0.62% | 2503.47 | 2519.02 |
| laser-comm-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | 0.08% | 2138.99 | 2140.6 |
| laser-comm-only-32-22 @ ar=4 (openai_openai_humaneval, median, n=1/1) | -0.27% | 1496.01 | 1491.91 |
| laser-comm-only-32-22 @ ar=2 (openai_openai_humaneval, median, n=1/1) | -0.44% | 782.195 | 778.732 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | 1.27% | 345.694 | 341.316 |
| laser-comm-only-32-22 @ ar=9 (openai_openai_humaneval, median, n=1/1) | 0.82% | 394.273 | 391.024 |
| laser-comm-only-32-22 @ ar=13 (openai_openai_humaneval, median, n=1/1) | 0.69% | 394.489 | 391.768 |
| laser-comm-only-32-22 @ ar=4 (openai_openai_humaneval, median, n=1/1) | -0.50% | 229.704 | 230.864 |
| laser-comm-only-32-22 @ ar=2 (openai_openai_humaneval, median, n=1/1) | -2.50% | 151.474 | 155.259 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | 1.13% | 88799.7 | 87795 |
| laser-comm-only-32-22 @ ar=9 (openai_openai_humaneval, median, n=1/1) | 1.12% | 145286 | 143652 |
| laser-comm-only-32-22 @ ar=13 (openai_openai_humaneval, median, n=1/1) | 1.08% | 241198 | 238598 |
| laser-comm-only-32-22 @ ar=4 (openai_openai_humaneval, median, n=1/1) | -0.51% | 59004.6 | 59307.5 |
| laser-comm-only-32-22 @ ar=2 (openai_openai_humaneval, median, n=1/1) | -2.33% | 38976 | 39885.2 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | 2.78% | 694.977 | 675.641 |
| laser-comm-only-32-22 @ ar=9 (openai_openai_humaneval, median, n=1/1) | 1.60% | 44648.6 | 43932.9 |
| laser-comm-only-32-22 @ ar=13 (openai_openai_humaneval, median, n=1/1) | 1.34% | 140546 | 138669 |
| laser-comm-only-32-22 @ ar=4 (openai_openai_humaneval, median, n=1/1) | -0.22% | 410.762 | 411.656 |
| laser-comm-only-32-22 @ ar=2 (openai_openai_humaneval, median, n=1/1) | -0.53% | 305.134 | 306.76 |
