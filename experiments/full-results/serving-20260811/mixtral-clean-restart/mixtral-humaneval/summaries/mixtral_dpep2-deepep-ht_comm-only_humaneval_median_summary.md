# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/mixtral-clean-restart/mixtral-humaneval/summaries/mixtral_dpep2-deepep-ht_comm-only_humaneval_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_openai_humaneval, median, n=3/3) | 15.38% | 1522.27 | 1756.43 |
| laser-comm-only-6-4 @ ar=10 (openai_openai_humaneval, median, n=3/3) | 14.69% | 1522.27 | 1745.85 |
| laser-comm-only-6-3 @ ar=10 (openai_openai_humaneval, median, n=3/3) | 13.00% | 1522.27 | 1720.19 |
| laser-comm-only-6-5 @ ar=6 (openai_openai_humaneval, median, n=3/3) | 10.13% | 1022.25 | 1125.8 |
| laser-comm-only-6-4 @ ar=6 (openai_openai_humaneval, median, n=3/3) | 9.42% | 1022.25 | 1118.58 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_openai_humaneval, median, n=3/3) | 15.38% | 2758.74 | 3183.08 |
| laser-comm-only-6-4 @ ar=10 (openai_openai_humaneval, median, n=3/3) | 14.69% | 2758.74 | 3163.91 |
| laser-comm-only-6-3 @ ar=10 (openai_openai_humaneval, median, n=3/3) | 13.00% | 2758.74 | 3117.42 |
| laser-comm-only-6-5 @ ar=6 (openai_openai_humaneval, median, n=3/3) | 10.13% | 1861.55 | 2050.12 |
| laser-comm-only-6-4 @ ar=6 (openai_openai_humaneval, median, n=3/3) | 9.42% | 1861.55 | 2036.97 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 18.84% | 162.572 | 131.948 |
| laser-comm-only-6-5 @ ar=4 (openai_openai_humaneval, median, n=3/3) | 16.84% | 105.16 | 87.4479 |
| laser-comm-only-6-4 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 16.83% | 162.572 | 135.215 |
| laser-comm-only-6-5 @ ar=6 (openai_openai_humaneval, median, n=3/3) | 16.78% | 127.236 | 105.893 |
| laser-comm-only-6-4 @ ar=4 (openai_openai_humaneval, median, n=3/3) | 16.09% | 105.16 | 88.2371 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 24.51% | 44897.4 | 33893.3 |
| laser-comm-only-6-4 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 22.62% | 44897.4 | 34740.4 |
| laser-comm-only-6-3 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 18.62% | 44897.4 | 36535.5 |
| laser-comm-only-6-5 @ ar=4 (openai_openai_humaneval, median, n=3/3) | 16.68% | 27003.3 | 22499 |
| laser-comm-only-6-5 @ ar=6 (openai_openai_humaneval, median, n=3/3) | 16.63% | 32702.7 | 27265.7 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=4 (openai_openai_humaneval, median, n=3/3) | 18.84% | 230.97 | 187.466 |
| laser-comm-only-6-4 @ ar=4 (openai_openai_humaneval, median, n=3/3) | 17.46% | 230.97 | 190.646 |
| laser-comm-only-6-5 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 17.25% | 329.499 | 272.657 |
| laser-comm-only-6-4 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 15.50% | 329.499 | 278.423 |
| laser-comm-only-6-3 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 12.16% | 329.499 | 289.444 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/mixtral-clean-restart/mixtral-humaneval/summaries/mixtral_dpep2-deepep-ht_comm-only_humaneval_median_remote_fraction.csv`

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
