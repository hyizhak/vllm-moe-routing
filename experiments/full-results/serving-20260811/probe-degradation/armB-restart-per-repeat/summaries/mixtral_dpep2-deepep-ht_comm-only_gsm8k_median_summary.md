# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/probe-degradation/armB-restart-per-repeat/summaries/mixtral_dpep2-deepep-ht_comm-only_gsm8k_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=4/4) | 6.87% | 1675.98 | 1791.15 |
| laser-comm-only-6-5 @ ar=2 (openai_gsm8k, median, n=4/4) | 0.00% | 399.044 | 399.048 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=4/4) | 6.87% | 2413.32 | 2579.16 |
| laser-comm-only-6-5 @ ar=2 (openai_gsm8k, median, n=4/4) | 0.00% | 577.65 | 577.656 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=4/4) | 11.93% | 159.215 | 140.222 |
| laser-comm-only-6-5 @ ar=2 (openai_gsm8k, median, n=4/4) | 2.92% | 74.1912 | 72.0224 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=4/4) | 12.11% | 40935.3 | 35977.3 |
| laser-comm-only-6-5 @ ar=2 (openai_gsm8k, median, n=4/4) | 2.77% | 19063.5 | 18535 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=4/4) | 8.07% | 284.305 | 261.372 |
| laser-comm-only-6-5 @ ar=2 (openai_gsm8k, median, n=4/4) | 6.02% | 144.305 | 135.619 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/probe-degradation/armB-restart-per-repeat/summaries/mixtral_dpep2-deepep-ht_comm-only_gsm8k_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5003 | 0.00% |
| arc_challenge | laser-comm-only-6-5 | 0.4350 | 13.05% |
| arc_easy | topk | 0.5004 | 0.00% |
| arc_easy | laser-comm-only-6-5 | 0.4377 | 12.53% |
| gsm8k | topk | 0.5004 | 0.00% |
| gsm8k | laser-comm-only-6-5 | 0.4226 | 15.55% |
| humaneval | topk | 0.4998 | 0.00% |
| humaneval | laser-comm-only-6-5 | 0.4208 | 15.82% |
| mmlu | topk | 0.5006 | 0.00% |
| mmlu | laser-comm-only-6-5 | 0.4323 | 13.66% |
