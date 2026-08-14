# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/probe-degradation/armA-shared-server/summaries/mixtral_dpep2-deepep-ht_comm-only_gsm8k_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=4/4) | 2.61% | 1725.73 | 1770.7 |
| laser-comm-only-6-5 @ ar=2 (openai_gsm8k, median, n=4/4) | -1.88% | 413.526 | 405.735 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=4/4) | 2.61% | 2484.96 | 2549.72 |
| laser-comm-only-6-5 @ ar=2 (openai_gsm8k, median, n=4/4) | -1.88% | 598.615 | 587.336 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=2 (openai_gsm8k, median, n=4/4) | 0.11% | 71.8698 | 71.7898 |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=4/4) | -0.21% | 146.971 | 147.283 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=2 (openai_gsm8k, median, n=4/4) | 0.56% | 18567.1 | 18463.3 |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=4/4) | -0.27% | 37772.3 | 37874.3 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_gsm8k, median, n=4/4) | 6.29% | 275.334 | 258.003 |
| laser-comm-only-6-5 @ ar=2 (openai_gsm8k, median, n=4/4) | 4.67% | 141.835 | 135.211 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/probe-degradation/armA-shared-server/summaries/mixtral_dpep2-deepep-ht_comm-only_gsm8k_median_remote_fraction.csv`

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
