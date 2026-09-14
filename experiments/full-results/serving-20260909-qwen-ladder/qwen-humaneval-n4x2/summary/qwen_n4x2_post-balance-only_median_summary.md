# LASER Win Summary

Serving CSV: `full-results/serving-20260909-qwen-ladder/qwen-humaneval-n4x2/summary/qwen_n4x2_post-balance-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 13.93% | 14067.1 | 16026.5 |
| laser-pb-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 3.62% | 13492.1 | 13980 |
| laser-pb-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 0.70% | 12187.3 | 12272.3 |
| laser-pb-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | -0.16% | 10944.8 | 10927.5 |
| laser-pb-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | -0.32% | 1419.56 | 1415.06 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 13.93% | 24047.8 | 27398.7 |
| laser-pb-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 3.62% | 23062.3 | 23896.5 |
| laser-pb-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 0.71% | 20830.4 | 20977.7 |
| laser-pb-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | -0.15% | 18707.2 | 18678.4 |
| laser-pb-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | -0.32% | 2423.4 | 2415.72 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 27.08% | 144.112 | 105.088 |
| laser-pb-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 18.26% | 109.91 | 89.8361 |
| laser-pb-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 16.01% | 159.226 | 133.726 |
| laser-pb-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 10.16% | 87.1465 | 78.2948 |
| laser-pb-only-32-22 @ ar=40 (openai_openai_humaneval, median, n=1/1) | 0.54% | 69.5049 | 69.127 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 27.85% | 37603.9 | 27132.6 |
| laser-pb-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 26.15% | 48297.4 | 35667.9 |
| laser-pb-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 18.30% | 28272.4 | 23099.2 |
| laser-pb-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 10.08% | 22424.7 | 20163.6 |
| laser-pb-only-32-22 @ ar=40 (openai_openai_humaneval, median, n=1/1) | 0.53% | 17868.5 | 17773.5 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 88.45% | 9463.1 | 1092.86 |
| laser-pb-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 54.64% | 682.337 | 309.497 |
| laser-pb-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 24.56% | 257.841 | 194.527 |
| laser-pb-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 8.10% | 189.41 | 174.069 |
| laser-pb-only-32-22 @ ar=40 (openai_openai_humaneval, median, n=1/1) | 1.55% | 147.118 | 144.843 |
