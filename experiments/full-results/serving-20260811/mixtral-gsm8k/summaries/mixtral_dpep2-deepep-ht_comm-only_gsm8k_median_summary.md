# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/mixtral-gsm8k/summaries/mixtral_dpep2-deepep-ht_comm-only_gsm8k_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=3/3) | 4.50% | 1729.39 | 1807.15 |
| laser-comm-only-6-4 @ ar=10 (openai_gsm8k, median, n=3/3) | 3.86% | 1729.39 | 1796.21 |
| laser-comm-only-6-4 @ ar=8 (openai_gsm8k, median, n=3/3) | 2.66% | 1460.31 | 1499.2 |
| laser-comm-only-6-3 @ ar=10 (openai_gsm8k, median, n=3/3) | 2.28% | 1729.39 | 1768.83 |
| laser-comm-only-6-3 @ ar=8 (openai_gsm8k, median, n=3/3) | 1.70% | 1460.31 | 1485.07 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=3/3) | 4.48% | 2490.23 | 2601.81 |
| laser-comm-only-6-4 @ ar=10 (openai_gsm8k, median, n=3/3) | 3.86% | 2490.23 | 2586.45 |
| laser-comm-only-6-4 @ ar=8 (openai_gsm8k, median, n=3/3) | 2.66% | 2101.22 | 2157.18 |
| laser-comm-only-6-3 @ ar=10 (openai_gsm8k, median, n=3/3) | 2.28% | 2490.23 | 2547.02 |
| laser-comm-only-6-3 @ ar=8 (openai_gsm8k, median, n=3/3) | 1.70% | 2101.22 | 2136.84 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=3/3) | 14.55% | 145.381 | 124.227 |
| laser-comm-only-6-4 @ ar=10 (openai_gsm8k, median, n=3/3) | 12.36% | 145.381 | 127.409 |
| laser-comm-only-6-4 @ ar=8 (openai_gsm8k, median, n=3/3) | 11.77% | 119.297 | 105.261 |
| laser-comm-only-6-5 @ ar=6 (openai_gsm8k, median, n=3/3) | 10.27% | 99.5172 | 89.2958 |
| laser-comm-only-6-4 @ ar=6 (openai_gsm8k, median, n=3/3) | 9.26% | 99.5172 | 90.2994 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=3/3) | 14.59% | 37380.4 | 31925 |
| laser-comm-only-6-4 @ ar=10 (openai_gsm8k, median, n=3/3) | 12.20% | 37380.4 | 32818.8 |
| laser-comm-only-6-4 @ ar=8 (openai_gsm8k, median, n=3/3) | 11.80% | 30629.2 | 27014.5 |
| laser-comm-only-6-5 @ ar=6 (openai_gsm8k, median, n=3/3) | 10.37% | 25588.3 | 22933.7 |
| laser-comm-only-6-4 @ ar=6 (openai_gsm8k, median, n=3/3) | 9.31% | 25588.3 | 23206.7 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=8 (openai_gsm8k, median, n=3/3) | 15.74% | 235.062 | 198.07 |
| laser-comm-only-6-5 @ ar=6 (openai_gsm8k, median, n=3/3) | 13.48% | 194.995 | 168.705 |
| laser-comm-only-6-4 @ ar=8 (openai_gsm8k, median, n=3/3) | 12.77% | 235.062 | 205.048 |
| laser-comm-only-6-4 @ ar=10 (openai_gsm8k, median, n=3/3) | 12.24% | 276.372 | 242.545 |
| laser-comm-only-6-4 @ ar=6 (openai_gsm8k, median, n=3/3) | 11.41% | 194.995 | 172.738 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/mixtral-gsm8k/summaries/mixtral_dpep2-deepep-ht_comm-only_gsm8k_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5003 | 0.00% |
| arc_challenge | laser-comm-only-6-3 | 0.4535 | 9.36% |
| arc_challenge | laser-comm-only-6-4 | 0.4397 | 12.12% |
| arc_challenge | laser-comm-only-6-5 | 0.4350 | 13.05% |
| arc_easy | topk | 0.5004 | 0.00% |
| arc_easy | laser-comm-only-6-3 | 0.4547 | 9.14% |
| arc_easy | laser-comm-only-6-4 | 0.4422 | 11.64% |
| arc_easy | laser-comm-only-6-5 | 0.4377 | 12.53% |
| gsm8k | topk | 0.5004 | 0.00% |
| gsm8k | laser-comm-only-6-3 | 0.4464 | 10.78% |
| gsm8k | laser-comm-only-6-4 | 0.4284 | 14.38% |
| gsm8k | laser-comm-only-6-5 | 0.4226 | 15.55% |
| humaneval | topk | 0.4998 | 0.00% |
| humaneval | laser-comm-only-6-3 | 0.4460 | 10.77% |
| humaneval | laser-comm-only-6-4 | 0.4260 | 14.77% |
| humaneval | laser-comm-only-6-5 | 0.4208 | 15.82% |
| mmlu | topk | 0.5006 | 0.00% |
| mmlu | laser-comm-only-6-3 | 0.4522 | 9.68% |
| mmlu | laser-comm-only-6-4 | 0.4370 | 12.70% |
| mmlu | laser-comm-only-6-5 | 0.4323 | 13.66% |
