# LASER Win Summary

Serving CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-27257185/comm-only/summaries/mixtral_dpep4-deepep-ht_comm-only_vs_topk_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 1.40% | 21964.1 | 22272.1 |
| laser-comm-only-6-5 @ ar=96 (openai_gsm8k, median, n=1/1) | 0.18% | 20343.4 | 20380.6 |
| laser-comm-only-6-5 @ ar=80 (openai_gsm8k, median, n=1/1) | 0.15% | 17316 | 17342 |
| laser-comm-only-6-3 @ ar=96 (openai_gsm8k, median, n=1/1) | 0.06% | 20343.4 | 20355.8 |
| laser-comm-only-6-4 @ ar=96 (openai_gsm8k, median, n=1/1) | 0.06% | 20343.4 | 20354.6 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 1.41% | 31588.5 | 32034 |
| laser-comm-only-6-5 @ ar=96 (openai_gsm8k, median, n=1/1) | 0.19% | 29257.8 | 29312.7 |
| laser-comm-only-6-5 @ ar=80 (openai_gsm8k, median, n=1/1) | 0.15% | 24903.2 | 24940.7 |
| laser-comm-only-6-3 @ ar=96 (openai_gsm8k, median, n=1/1) | 0.07% | 29257.8 | 29277.4 |
| laser-comm-only-6-4 @ ar=96 (openai_gsm8k, median, n=1/1) | 0.06% | 29257.8 | 29275.9 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=96 (openai_gsm8k, median, n=1/1) | 2.38% | 36.8742 | 35.9981 |
| laser-comm-only-6-5 @ ar=80 (openai_gsm8k, median, n=1/1) | 1.57% | 33.036 | 32.5186 |
| laser-comm-only-6-4 @ ar=96 (openai_gsm8k, median, n=1/1) | 1.33% | 36.8742 | 36.3836 |
| laser-comm-only-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 0.95% | 40.5053 | 40.1223 |
| laser-comm-only-6-3 @ ar=80 (openai_gsm8k, median, n=1/1) | 0.61% | 33.036 | 32.8353 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 4.39% | 17801.1 | 17019.6 |
| laser-comm-only-6-5 @ ar=96 (openai_gsm8k, median, n=1/1) | 2.80% | 9607.75 | 9339.13 |
| laser-comm-only-6-4 @ ar=96 (openai_gsm8k, median, n=1/1) | 1.64% | 9607.75 | 9449.76 |
| laser-comm-only-6-5 @ ar=80 (openai_gsm8k, median, n=1/1) | 1.59% | 8503.95 | 8368.59 |
| laser-comm-only-6-3 @ ar=80 (openai_gsm8k, median, n=1/1) | 0.63% | 8503.95 | 8450.15 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=96 (openai_gsm8k, median, n=1/1) | 22.07% | 204.816 | 159.611 |
| laser-comm-only-6-4 @ ar=96 (openai_gsm8k, median, n=1/1) | 16.05% | 204.816 | 171.936 |
| laser-comm-only-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 9.15% | 7472.22 | 6788.46 |
| laser-comm-only-6-5 @ ar=80 (openai_gsm8k, median, n=1/1) | 4.30% | 79.7675 | 76.3403 |
| laser-comm-only-6-3 @ ar=80 (openai_gsm8k, median, n=1/1) | 3.27% | 79.7675 | 77.1567 |

## Remote Fraction

Remote CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-27257185/comm-only/summaries/mixtral_dpep4-deepep-ht_comm-only_vs_topk_median_remote_fraction.csv`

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
| gsm8k | topk | 0.5001 | 0.00% |
| gsm8k | laser-comm-only-6-3 | 0.4468 | 10.66% |
| gsm8k | laser-comm-only-6-4 | 0.4283 | 14.35% |
| gsm8k | laser-comm-only-6-5 | 0.4235 | 15.33% |
| humaneval | topk | 0.5005 | 0.00% |
| humaneval | laser-comm-only-6-3 | 0.4460 | 10.89% |
| humaneval | laser-comm-only-6-4 | 0.4260 | 14.88% |
| humaneval | laser-comm-only-6-5 | 0.4208 | 15.92% |
| mmlu | topk | 0.5006 | 0.00% |
| mmlu | laser-comm-only-6-3 | 0.4522 | 9.68% |
| mmlu | laser-comm-only-6-4 | 0.4370 | 12.70% |
| mmlu | laser-comm-only-6-5 | 0.4323 | 13.66% |
