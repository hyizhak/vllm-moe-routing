# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/post-balance-only-mixtral-gsm8k-humaneval-rebuilt-20260709-031911/summaries/mixtral_dpep2-deepep-ht-post-balance-rebuilt_post-balance-only_gsm8k_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-post-balance-only-6-3 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.35% | 1118.44 | 1114.49 |
| laser-post-balance-only-6-5 @ ar=10 (openai_gsm8k, median, n=1/1) | -0.37% | 1721.14 | 1714.82 |
| laser-post-balance-only-6-3 @ ar=10 (openai_gsm8k, median, n=1/1) | -0.42% | 1721.14 | 1713.93 |
| laser-post-balance-only-6-5 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.45% | 1118.44 | 1113.41 |
| laser-post-balance-only-6-4 @ ar=10 (openai_gsm8k, median, n=1/1) | -0.47% | 1721.14 | 1713.02 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-post-balance-only-6-3 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.35% | 1609.96 | 1604.26 |
| laser-post-balance-only-6-5 @ ar=10 (openai_gsm8k, median, n=1/1) | -0.37% | 2478.34 | 2469.25 |
| laser-post-balance-only-6-3 @ ar=10 (openai_gsm8k, median, n=1/1) | -0.42% | 2478.34 | 2467.96 |
| laser-post-balance-only-6-5 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.45% | 1609.96 | 1602.72 |
| laser-post-balance-only-6-4 @ ar=10 (openai_gsm8k, median, n=1/1) | -0.47% | 2478.34 | 2466.66 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-post-balance-only-6-5 @ ar=10 (openai_gsm8k, median, n=1/1) | 0.26% | 148.27 | 147.888 |
| laser-post-balance-only-6-3 @ ar=10 (openai_gsm8k, median, n=1/1) | 0.23% | 148.27 | 147.922 |
| laser-post-balance-only-6-4 @ ar=10 (openai_gsm8k, median, n=1/1) | -0.12% | 148.27 | 148.451 |
| laser-post-balance-only-6-4 @ ar=4 (openai_gsm8k, median, n=1/1) | -0.64% | 86.4381 | 86.9873 |
| laser-post-balance-only-6-3 @ ar=2 (openai_gsm8k, median, n=1/1) | -1.38% | 76.3802 | 77.4335 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-post-balance-only-6-5 @ ar=10 (openai_gsm8k, median, n=1/1) | 0.27% | 38096.8 | 37993 |
| laser-post-balance-only-6-3 @ ar=10 (openai_gsm8k, median, n=1/1) | 0.24% | 38096.8 | 38006.7 |
| laser-post-balance-only-6-4 @ ar=10 (openai_gsm8k, median, n=1/1) | -0.12% | 38096.8 | 38141.2 |
| laser-post-balance-only-6-4 @ ar=4 (openai_gsm8k, median, n=1/1) | -0.34% | 22296.1 | 22372.8 |
| laser-post-balance-only-6-3 @ ar=4 (openai_gsm8k, median, n=1/1) | -1.35% | 22296.1 | 22597.3 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-post-balance-only-6-4 @ ar=4 (openai_gsm8k, median, n=1/1) | 24.93% | 254.4 | 190.986 |
| laser-post-balance-only-6-3 @ ar=4 (openai_gsm8k, median, n=1/1) | 10.07% | 254.4 | 228.778 |
| laser-post-balance-only-6-5 @ ar=4 (openai_gsm8k, median, n=1/1) | 8.11% | 254.4 | 233.776 |
| laser-post-balance-only-6-5 @ ar=10 (openai_gsm8k, median, n=1/1) | 2.28% | 288.017 | 281.451 |
| laser-post-balance-only-6-3 @ ar=8 (openai_gsm8k, median, n=1/1) | 1.20% | 244.117 | 241.188 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/post-balance-only-mixtral-gsm8k-humaneval-rebuilt-20260709-031911/summaries/mixtral_dpep2-deepep-ht-post-balance-rebuilt_post-balance-only_gsm8k_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5003 | 0.00% |
| arc_easy | topk | 0.5004 | 0.00% |
| gsm8k | topk | 0.5004 | 0.00% |
| humaneval | topk | 0.4998 | 0.00% |
| mmlu | topk | 0.5006 | 0.00% |
