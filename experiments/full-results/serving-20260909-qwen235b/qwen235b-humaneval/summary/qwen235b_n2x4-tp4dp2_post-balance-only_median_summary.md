# LASER Win Summary

Serving CSV: `full-results/serving-20260909-qwen235b/qwen235b-humaneval/summary/qwen235b_n2x4-tp4dp2_post-balance-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=13 (openai_openai_humaneval, median, n=1/1) | 6.02% | 1464.82 | 1552.98 |
| laser-pb-only-32-22 @ ar=9 (openai_openai_humaneval, median, n=1/1) | 5.40% | 1420.31 | 1497 |
| laser-pb-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | 0.77% | 1251.75 | 1261.41 |
| laser-pb-only-32-22 @ ar=4 (openai_openai_humaneval, median, n=1/1) | -0.26% | 875.438 | 873.134 |
| laser-pb-only-32-22 @ ar=2 (openai_openai_humaneval, median, n=1/1) | -0.61% | 458.867 | 456.078 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=13 (openai_openai_humaneval, median, n=1/1) | 6.03% | 2503.47 | 2654.48 |
| laser-pb-only-32-22 @ ar=9 (openai_openai_humaneval, median, n=1/1) | 5.40% | 2425.7 | 2556.67 |
| laser-pb-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | 0.77% | 2138.99 | 2155.5 |
| laser-pb-only-32-22 @ ar=4 (openai_openai_humaneval, median, n=1/1) | -0.26% | 1496.01 | 1492.07 |
| laser-pb-only-32-22 @ ar=2 (openai_openai_humaneval, median, n=1/1) | -0.61% | 782.195 | 777.442 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | 10.38% | 345.694 | 309.819 |
| laser-pb-only-32-22 @ ar=13 (openai_openai_humaneval, median, n=1/1) | 6.24% | 394.489 | 369.873 |
| laser-pb-only-32-22 @ ar=9 (openai_openai_humaneval, median, n=1/1) | 6.09% | 394.273 | 370.278 |
| laser-pb-only-32-22 @ ar=4 (openai_openai_humaneval, median, n=1/1) | 1.96% | 229.704 | 225.209 |
| laser-pb-only-32-22 @ ar=2 (openai_openai_humaneval, median, n=1/1) | -4.24% | 151.474 | 157.898 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=9 (openai_openai_humaneval, median, n=1/1) | 10.29% | 145286 | 130338 |
| laser-pb-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | 10.28% | 88799.7 | 79672.3 |
| laser-pb-only-32-22 @ ar=13 (openai_openai_humaneval, median, n=1/1) | 9.45% | 241198 | 218415 |
| laser-pb-only-32-22 @ ar=4 (openai_openai_humaneval, median, n=1/1) | 1.93% | 59004.6 | 57864.2 |
| laser-pb-only-32-22 @ ar=2 (openai_openai_humaneval, median, n=1/1) | -4.05% | 38976 | 40552.6 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=9 (openai_openai_humaneval, median, n=1/1) | 19.61% | 44648.6 | 35892.2 |
| laser-pb-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | 12.77% | 694.977 | 606.22 |
| laser-pb-only-32-22 @ ar=13 (openai_openai_humaneval, median, n=1/1) | 11.82% | 140546 | 123940 |
| laser-pb-only-32-22 @ ar=4 (openai_openai_humaneval, median, n=1/1) | 2.90% | 410.762 | 398.862 |
| laser-pb-only-32-22 @ ar=2 (openai_openai_humaneval, median, n=1/1) | -0.90% | 305.134 | 307.881 |
