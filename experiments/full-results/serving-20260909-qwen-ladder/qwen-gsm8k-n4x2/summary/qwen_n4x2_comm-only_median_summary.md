# LASER Win Summary

Serving CSV: `full-results/serving-20260909-qwen-ladder/qwen-gsm8k-n4x2/summary/qwen_n4x2_comm-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | -0.15% | 13863.8 | 13843.5 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.17% | 1419.98 | 1417.5 |
| laser-comm-only-32-22 @ ar=12 (openai_gsm8k, median, n=1/1) | -0.31% | 2761.89 | 2753.23 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | -0.40% | 12277.8 | 12228.1 |
| laser-comm-only-32-22 @ ar=24 (openai_gsm8k, median, n=1/1) | -0.47% | 5550.18 | 5524.27 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | -0.14% | 19264.1 | 19236.2 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.17% | 1971.53 | 1968.08 |
| laser-comm-only-32-22 @ ar=12 (openai_gsm8k, median, n=1/1) | -0.31% | 3838.42 | 3826.37 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | -0.40% | 17058.2 | 16989.6 |
| laser-comm-only-32-22 @ ar=24 (openai_gsm8k, median, n=1/1) | -0.47% | 7712.02 | 7676.01 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_gsm8k, median, n=1/1) | 0.96% | 149.972 | 148.531 |
| laser-comm-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | -0.85% | 101.474 | 102.339 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | -4.44% | 74.0898 | 77.3799 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -4.50% | 33.751 | 35.269 |
| laser-comm-only-32-22 @ ar=48 (openai_gsm8k, median, n=1/1) | -6.70% | 62.5712 | 66.7662 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=74 (openai_gsm8k, median, n=1/1) | -0.09% | 39465.4 | 39500 |
| laser-comm-only-32-22 @ ar=62 (openai_gsm8k, median, n=1/1) | -1.22% | 26114.4 | 26432.7 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -4.47% | 8673.33 | 9060.74 |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | -4.53% | 19034.5 | 19897.7 |
| laser-comm-only-32-22 @ ar=48 (openai_gsm8k, median, n=1/1) | -6.72% | 16087.9 | 17169.1 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=54 (openai_gsm8k, median, n=1/1) | -4.09% | 157.73 | 164.188 |
| laser-comm-only-32-22 @ ar=48 (openai_gsm8k, median, n=1/1) | -6.08% | 135.638 | 143.891 |
| laser-comm-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | -6.17% | 64.5314 | 68.513 |
| laser-comm-only-32-22 @ ar=12 (openai_gsm8k, median, n=1/1) | -6.73% | 66.9084 | 71.4083 |
| laser-comm-only-32-22 @ ar=40 (openai_gsm8k, median, n=1/1) | -6.83% | 110.596 | 118.155 |
