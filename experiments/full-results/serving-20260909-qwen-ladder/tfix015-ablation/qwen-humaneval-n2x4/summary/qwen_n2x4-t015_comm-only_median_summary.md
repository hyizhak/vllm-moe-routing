# LASER Win Summary

Serving CSV: `full-results/serving-20260909-qwen-eager-ladder/tfix015-ablation/qwen-humaneval-n2x4/summary/qwen_n2x4-t015_comm-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 10.72% | 14738.2 | 16318.1 |
| laser-comm-only-32-22 @ ar=88 (openai_openai_humaneval, median, n=1/1) | 4.16% | 15078.1 | 15705.7 |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 2.01% | 13802.6 | 14079.6 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 0.10% | 12266.9 | 12278.6 |
| laser-comm-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | -0.13% | 10968.8 | 10954.6 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 10.72% | 25195.4 | 27896.7 |
| laser-comm-only-32-22 @ ar=88 (openai_openai_humaneval, median, n=1/1) | 4.17% | 25776.1 | 26850.3 |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 2.01% | 23593.9 | 24067.8 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 0.09% | 20966.9 | 20986.5 |
| laser-comm-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | -0.13% | 18749.4 | 18724.5 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 24.98% | 122.88 | 92.1811 |
| laser-comm-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 18.00% | 150.201 | 123.163 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 16.93% | 90.3377 | 75.0453 |
| laser-comm-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 9.59% | 73.9297 | 66.8409 |
| laser-comm-only-32-22 @ ar=88 (openai_openai_humaneval, median, n=1/1) | 5.06% | 151.638 | 143.972 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 25.15% | 31800.4 | 23801.1 |
| laser-comm-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 23.40% | 42119.4 | 32264.9 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 17.05% | 23275.2 | 19307.2 |
| laser-comm-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 9.59% | 19031.8 | 17205.9 |
| laser-comm-only-32-22 @ ar=88 (openai_openai_humaneval, median, n=1/1) | 7.28% | 61289.6 | 56830.1 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 86.67% | 5860.25 | 781.422 |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 47.59% | 419.574 | 219.919 |
| laser-comm-only-32-22 @ ar=88 (openai_openai_humaneval, median, n=1/1) | 19.61% | 18903.2 | 15195.8 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 16.69% | 200.278 | 166.845 |
| laser-comm-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 11.58% | 166.275 | 147.016 |
