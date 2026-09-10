# LASER Win Summary

Serving CSV: `full-results/serving-20260909-qwen-eager-ladder/qwen-humaneval-n2x4/summary/qwen_n2x4_comm-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=88 (openai_openai_humaneval, median, n=1/1) | 10.04% | 14906.9 | 16403.1 |
| laser-comm-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 7.60% | 14738.2 | 15859.1 |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 1.56% | 13802.6 | 14017.4 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 0.15% | 12266.9 | 12284.9 |
| laser-comm-only-32-22 @ ar=24 (openai_openai_humaneval, median, n=1/1) | -0.13% | 5544.96 | 5537.8 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=88 (openai_openai_humaneval, median, n=1/1) | 10.03% | 25485.2 | 28042 |
| laser-comm-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 7.61% | 25195.4 | 27112 |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 1.56% | 23593.9 | 23960.9 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 0.15% | 20966.9 | 20997.6 |
| laser-comm-only-32-22 @ ar=24 (openai_openai_humaneval, median, n=1/1) | -0.14% | 9477.46 | 9464.4 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 16.88% | 122.88 | 102.132 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 12.23% | 90.3377 | 79.2857 |
| laser-comm-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 10.82% | 150.201 | 133.953 |
| laser-comm-only-32-22 @ ar=88 (openai_openai_humaneval, median, n=1/1) | 7.24% | 152.466 | 141.431 |
| laser-comm-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 6.25% | 73.9297 | 69.3064 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=88 (openai_openai_humaneval, median, n=1/1) | 21.02% | 62558.8 | 49410.4 |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 17.11% | 31800.4 | 26359 |
| laser-comm-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 15.26% | 42119.4 | 35692.9 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 12.20% | 23275.2 | 20436.1 |
| laser-comm-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 6.41% | 19031.8 | 17812.6 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 78.51% | 5860.25 | 1259.19 |
| laser-comm-only-32-22 @ ar=88 (openai_openai_humaneval, median, n=1/1) | 34.86% | 19590.4 | 12761.8 |
| laser-comm-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 32.69% | 419.574 | 282.425 |
| laser-comm-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 12.66% | 200.278 | 174.916 |
| laser-comm-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 6.55% | 166.275 | 155.379 |
