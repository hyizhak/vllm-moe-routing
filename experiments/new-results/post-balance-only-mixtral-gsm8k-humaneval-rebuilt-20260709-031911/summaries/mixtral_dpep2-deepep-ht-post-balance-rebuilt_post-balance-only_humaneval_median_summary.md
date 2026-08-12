# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/post-balance-only-mixtral-gsm8k-humaneval-rebuilt-20260709-031911/summaries/mixtral_dpep2-deepep-ht-post-balance-rebuilt_post-balance-only_humaneval_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-post-balance-only-6-3 @ ar=10 (openai_openai_humaneval, median, n=1/1) | 5.62% | 1545.73 | 1632.58 |
| laser-post-balance-only-6-4 @ ar=10 (openai_openai_humaneval, median, n=1/1) | 4.88% | 1545.73 | 1621.16 |
| laser-post-balance-only-6-5 @ ar=10 (openai_openai_humaneval, median, n=1/1) | 4.77% | 1545.73 | 1619.39 |
| laser-post-balance-only-6-4 @ ar=2 (openai_openai_humaneval, median, n=1/1) | 0.99% | 406.573 | 410.578 |
| laser-post-balance-only-6-5 @ ar=2 (openai_openai_humaneval, median, n=1/1) | 0.78% | 406.573 | 409.754 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-post-balance-only-6-3 @ ar=10 (openai_openai_humaneval, median, n=1/1) | 5.62% | 2801.25 | 2958.63 |
| laser-post-balance-only-6-4 @ ar=10 (openai_openai_humaneval, median, n=1/1) | 4.88% | 2801.25 | 2937.95 |
| laser-post-balance-only-6-5 @ ar=10 (openai_openai_humaneval, median, n=1/1) | 4.77% | 2801.25 | 2934.73 |
| laser-post-balance-only-6-4 @ ar=2 (openai_openai_humaneval, median, n=1/1) | 0.99% | 738.827 | 746.106 |
| laser-post-balance-only-6-5 @ ar=2 (openai_openai_humaneval, median, n=1/1) | 0.78% | 738.827 | 744.608 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-post-balance-only-6-4 @ ar=8 (openai_openai_humaneval, median, n=1/1) | 6.50% | 151.458 | 141.608 |
| laser-post-balance-only-6-5 @ ar=8 (openai_openai_humaneval, median, n=1/1) | 5.94% | 151.458 | 142.458 |
| laser-post-balance-only-6-3 @ ar=8 (openai_openai_humaneval, median, n=1/1) | 5.58% | 151.458 | 143.007 |
| laser-post-balance-only-6-5 @ ar=6 (openai_openai_humaneval, median, n=1/1) | 1.11% | 128.257 | 126.829 |
| laser-post-balance-only-6-3 @ ar=10 (openai_openai_humaneval, median, n=1/1) | 0.83% | 188.669 | 187.095 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-post-balance-only-6-4 @ ar=8 (openai_openai_humaneval, median, n=1/1) | 6.93% | 39125.9 | 36415.7 |
| laser-post-balance-only-6-5 @ ar=8 (openai_openai_humaneval, median, n=1/1) | 6.38% | 39125.9 | 36628.2 |
| laser-post-balance-only-6-3 @ ar=8 (openai_openai_humaneval, median, n=1/1) | 6.03% | 39125.9 | 36765.7 |
| laser-post-balance-only-6-5 @ ar=6 (openai_openai_humaneval, median, n=1/1) | 0.75% | 33129 | 32879.6 |
| laser-post-balance-only-6-3 @ ar=10 (openai_openai_humaneval, median, n=1/1) | 0.09% | 48447 | 48405.4 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-post-balance-only-6-3 @ ar=8 (openai_openai_humaneval, median, n=1/1) | 40.70% | 504.105 | 298.959 |
| laser-post-balance-only-6-5 @ ar=8 (openai_openai_humaneval, median, n=1/1) | 40.20% | 504.105 | 301.434 |
| laser-post-balance-only-6-4 @ ar=8 (openai_openai_humaneval, median, n=1/1) | 39.37% | 504.105 | 305.629 |
| laser-post-balance-only-6-4 @ ar=4 (openai_openai_humaneval, median, n=1/1) | 0.89% | 222.354 | 220.375 |
| laser-post-balance-only-6-3 @ ar=4 (openai_openai_humaneval, median, n=1/1) | 0.54% | 222.354 | 221.164 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/post-balance-only-mixtral-gsm8k-humaneval-rebuilt-20260709-031911/summaries/mixtral_dpep2-deepep-ht-post-balance-rebuilt_post-balance-only_humaneval_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5003 | 0.00% |
| arc_easy | topk | 0.5004 | 0.00% |
| gsm8k | topk | 0.5004 | 0.00% |
| humaneval | topk | 0.4998 | 0.00% |
| mmlu | topk | 0.5006 | 0.00% |
