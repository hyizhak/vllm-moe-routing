# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/mixtral-clean-restart/mixtral-gsm8k/summaries/mixtral_dpep2-deepep-ht_comm-only_gsm8k_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=3/3) | 5.10% | 1719.58 | 1807.24 |
| laser-comm-only-6-4 @ ar=10 (openai_gsm8k, median, n=3/3) | 4.52% | 1719.58 | 1797.32 |
| laser-comm-only-6-3 @ ar=10 (openai_gsm8k, median, n=3/3) | 2.79% | 1719.58 | 1767.54 |
| laser-comm-only-6-5 @ ar=4 (openai_gsm8k, median, n=3/3) | 2.76% | 705.894 | 725.372 |
| laser-comm-only-6-3 @ ar=8 (openai_gsm8k, median, n=3/3) | 1.83% | 1458.89 | 1485.61 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=3/3) | 5.08% | 2476.11 | 2601.94 |
| laser-comm-only-6-4 @ ar=10 (openai_gsm8k, median, n=3/3) | 4.52% | 2476.11 | 2588.04 |
| laser-comm-only-6-3 @ ar=10 (openai_gsm8k, median, n=3/3) | 2.79% | 2476.11 | 2545.17 |
| laser-comm-only-6-5 @ ar=4 (openai_gsm8k, median, n=3/3) | 2.76% | 1014.86 | 1042.86 |
| laser-comm-only-6-3 @ ar=8 (openai_gsm8k, median, n=3/3) | 1.83% | 2099.16 | 2137.61 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=3/3) | 17.29% | 150.089 | 124.14 |
| laser-comm-only-6-4 @ ar=10 (openai_gsm8k, median, n=3/3) | 15.08% | 150.089 | 127.455 |
| laser-comm-only-6-5 @ ar=6 (openai_gsm8k, median, n=3/3) | 10.72% | 99.8594 | 89.1514 |
| laser-comm-only-6-3 @ ar=10 (openai_gsm8k, median, n=3/3) | 9.90% | 150.089 | 135.234 |
| laser-comm-only-6-4 @ ar=6 (openai_gsm8k, median, n=3/3) | 9.38% | 99.8594 | 90.4882 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=3/3) | 17.11% | 38517.1 | 31927.3 |
| laser-comm-only-6-4 @ ar=10 (openai_gsm8k, median, n=3/3) | 14.73% | 38517.1 | 32841.9 |
| laser-comm-only-6-5 @ ar=6 (openai_gsm8k, median, n=3/3) | 10.70% | 25641.2 | 22898.4 |
| laser-comm-only-6-3 @ ar=10 (openai_gsm8k, median, n=3/3) | 9.82% | 38517.1 | 34734.6 |
| laser-comm-only-6-4 @ ar=6 (openai_gsm8k, median, n=3/3) | 9.33% | 25641.2 | 23248.2 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=8 (openai_gsm8k, median, n=3/3) | 15.81% | 236.01 | 198.693 |
| laser-comm-only-6-4 @ ar=8 (openai_gsm8k, median, n=3/3) | 13.78% | 236.01 | 203.486 |
| laser-comm-only-6-5 @ ar=6 (openai_gsm8k, median, n=3/3) | 13.71% | 195.461 | 168.659 |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=3/3) | 13.22% | 280.133 | 243.111 |
| laser-comm-only-6-4 @ ar=10 (openai_gsm8k, median, n=3/3) | 12.77% | 280.133 | 244.354 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/mixtral-clean-restart/mixtral-gsm8k/summaries/mixtral_dpep2-deepep-ht_comm-only_gsm8k_median_remote_fraction.csv`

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
