# LASER Win Summary

Serving CSV: `full-results/serving-20260909-qwen-eager-ladder/qwen-humaneval-n2x4/summary/qwen_n2x4_post-balance-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 8.47% | 14738.2 | 15986.5 |
| laser-pb-only-32-22 @ ar=88 (openai_openai_humaneval, median, n=1/1) | 7.46% | 14906.9 | 16019 |
| laser-pb-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 2.23% | 13802.6 | 14110.2 |
| laser-pb-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | -0.10% | 12266.9 | 12254.2 |
| laser-pb-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | -0.27% | 10968.8 | 10938.7 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 8.47% | 25195.4 | 27329.3 |
| laser-pb-only-32-22 @ ar=88 (openai_openai_humaneval, median, n=1/1) | 7.45% | 25485.2 | 27384.9 |
| laser-pb-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 2.22% | 23593.9 | 24117 |
| laser-pb-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | -0.11% | 20966.9 | 20944.7 |
| laser-pb-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | -0.28% | 18749.4 | 18697.6 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 27.13% | 122.88 | 89.5449 |
| laser-pb-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 26.21% | 150.201 | 110.828 |
| laser-pb-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 17.09% | 90.3377 | 74.899 |
| laser-pb-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 7.24% | 73.9297 | 68.5764 |
| laser-pb-only-32-22 @ ar=88 (openai_openai_humaneval, median, n=1/1) | 5.76% | 152.466 | 143.682 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 28.37% | 42119.4 | 30169 |
| laser-pb-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 27.45% | 31800.4 | 23071.5 |
| laser-pb-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 17.06% | 23275.2 | 19305.3 |
| laser-pb-only-32-22 @ ar=88 (openai_openai_humaneval, median, n=1/1) | 12.76% | 62558.8 | 54573.6 |
| laser-pb-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 7.31% | 19031.8 | 17640.6 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=74 (openai_openai_humaneval, median, n=1/1) | 86.19% | 5860.25 | 809.465 |
| laser-pb-only-32-22 @ ar=62 (openai_openai_humaneval, median, n=1/1) | 50.19% | 419.574 | 208.994 |
| laser-pb-only-32-22 @ ar=88 (openai_openai_humaneval, median, n=1/1) | 21.37% | 19590.4 | 15403.8 |
| laser-pb-only-32-22 @ ar=54 (openai_openai_humaneval, median, n=1/1) | 17.27% | 200.278 | 165.694 |
| laser-pb-only-32-22 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 8.48% | 166.275 | 152.175 |
