# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/mixtral-humaneval/summaries/mixtral_dpep2-deepep-ht_comm-only_humaneval_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_openai_humaneval, median, n=3/3) | 4.22% | 1697.4 | 1769.1 |
| laser-comm-only-6-5 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 3.27% | 1425.28 | 1471.83 |
| laser-comm-only-6-4 @ ar=10 (openai_openai_humaneval, median, n=3/3) | 2.90% | 1697.4 | 1746.54 |
| laser-comm-only-6-5 @ ar=6 (openai_openai_humaneval, median, n=3/3) | 1.73% | 1104.89 | 1123.98 |
| laser-comm-only-6-4 @ ar=6 (openai_openai_humaneval, median, n=3/3) | 1.55% | 1104.89 | 1121.96 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=10 (openai_openai_humaneval, median, n=3/3) | 4.21% | 3076.11 | 3205.54 |
| laser-comm-only-6-5 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 3.27% | 2583.92 | 2668.3 |
| laser-comm-only-6-4 @ ar=10 (openai_openai_humaneval, median, n=3/3) | 2.90% | 3076.11 | 3165.17 |
| laser-comm-only-6-5 @ ar=6 (openai_openai_humaneval, median, n=3/3) | 1.73% | 2012.04 | 2046.81 |
| laser-comm-only-6-4 @ ar=6 (openai_openai_humaneval, median, n=3/3) | 1.55% | 2012.04 | 2043.13 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=4 (openai_openai_humaneval, median, n=3/3) | 17.16% | 105.147 | 87.1069 |
| laser-comm-only-6-4 @ ar=4 (openai_openai_humaneval, median, n=3/3) | 15.91% | 105.147 | 88.4185 |
| laser-comm-only-6-5 @ ar=6 (openai_openai_humaneval, median, n=3/3) | 11.23% | 118.486 | 105.186 |
| laser-comm-only-6-3 @ ar=4 (openai_openai_humaneval, median, n=3/3) | 11.04% | 105.147 | 93.5368 |
| laser-comm-only-6-5 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 9.42% | 145.431 | 131.725 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=4 (openai_openai_humaneval, median, n=3/3) | 17.18% | 27044.7 | 22397.5 |
| laser-comm-only-6-4 @ ar=4 (openai_openai_humaneval, median, n=3/3) | 15.85% | 27044.7 | 22759 |
| laser-comm-only-6-5 @ ar=6 (openai_openai_humaneval, median, n=3/3) | 11.25% | 30463.7 | 27037 |
| laser-comm-only-6-3 @ ar=4 (openai_openai_humaneval, median, n=3/3) | 10.78% | 27044.7 | 24128 |
| laser-comm-only-6-5 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 9.31% | 37290.9 | 33817.5 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=4 (openai_openai_humaneval, median, n=3/3) | 17.93% | 226.399 | 185.797 |
| laser-comm-only-6-4 @ ar=4 (openai_openai_humaneval, median, n=3/3) | 13.18% | 226.399 | 196.558 |
| laser-comm-only-6-5 @ ar=6 (openai_openai_humaneval, median, n=3/3) | 8.42% | 245.101 | 224.474 |
| laser-comm-only-6-3 @ ar=4 (openai_openai_humaneval, median, n=3/3) | 7.51% | 226.399 | 209.388 |
| laser-comm-only-6-5 @ ar=2 (openai_openai_humaneval, median, n=3/3) | 7.31% | 177.919 | 164.919 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/mixtral-humaneval/summaries/mixtral_dpep2-deepep-ht_comm-only_humaneval_median_remote_fraction.csv`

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
