# LASER Win Summary

Serving CSV: `full-results/serving-20260909-qwen-ladder/qwen-humaneval-n4x2/summary/qwen_n4x2_comm-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 1.21% | 14067.1 | 14236.7 |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 0.95% | 13492.1 | 13620.3 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 0.16% | 12187.3 | 12206.7 |
| laser-comm-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | -0.14% | 1419.56 | 1417.61 |
| laser-comm-only-32-22 @ ar=12 (openai_openai_humaneval, median, n=1/1) | -0.29% | 2762.28 | 2754.26 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 1.20% | 24047.8 | 24337.2 |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 0.94% | 23062.3 | 23279.7 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 0.16% | 20830.4 | 20864 |
| laser-comm-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | -0.14% | 2423.4 | 2420.07 |
| laser-comm-only-32-22 @ ar=12 (openai_openai_humaneval, median, n=1/1) | -0.29% | 4719.34 | 4705.63 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 3.31% | 144.112 | 139.339 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 2.01% | 109.91 | 107.704 |
| laser-comm-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 1.67% | 159.226 | 156.573 |
| laser-comm-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 1.34% | 87.1465 | 85.9759 |
| laser-comm-only-32-22 @ ar=40 (openai_openai_humaneval, median, n=1/1) | -2.83% | 69.5049 | 71.471 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 4.16% | 37603.9 | 36040.4 |
| laser-comm-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 4.08% | 48297.4 | 46324.9 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 1.98% | 28272.4 | 27713.5 |
| laser-comm-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 1.16% | 22424.7 | 22164.2 |
| laser-comm-only-32-22 @ ar=40 (openai_openai_humaneval, median, n=1/1) | -2.84% | 17868.5 | 18375.3 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 10.47% | 9463.1 | 8472.42 |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 7.10% | 682.337 | 633.897 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 6.83% | 257.841 | 240.242 |
| laser-comm-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | -1.05% | 189.41 | 191.391 |
| laser-comm-only-32-22 @ ar=6 (openai_openai_humaneval, median, n=1/1) | -2.16% | 73.6752 | 75.2699 |
