# LASER Win Summary

Serving CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-29087396/gsm8k/comm-only/summaries/mixtral_dpep4-deepep-ll_comm-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-4 @ ar=128 (openai_gsm8k, median, n=1/1) | 12.64% | 18493 | 20830.1 |
| laser-comm-only-6-4 @ ar=144 (openai_gsm8k, median, n=1/1) | 6.31% | 18779 | 19963.7 |
| laser-comm-only-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 4.46% | 18493 | 19317.3 |
| laser-comm-only-6-4 @ ar=112 (openai_gsm8k, median, n=1/1) | 3.36% | 18806.1 | 19437.2 |
| laser-comm-only-6-5 @ ar=112 (openai_gsm8k, median, n=1/1) | 3.02% | 18806.1 | 19374.3 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-4 @ ar=128 (openai_gsm8k, median, n=1/1) | 12.65% | 26594.5 | 29957.7 |
| laser-comm-only-6-4 @ ar=144 (openai_gsm8k, median, n=1/1) | 6.31% | 27008 | 28711.4 |
| laser-comm-only-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 4.46% | 26594.5 | 27779.7 |
| laser-comm-only-6-4 @ ar=112 (openai_gsm8k, median, n=1/1) | 3.36% | 27046.6 | 27954.9 |
| laser-comm-only-6-5 @ ar=112 (openai_gsm8k, median, n=1/1) | 3.03% | 27046.6 | 27865.3 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-4 @ ar=112 (openai_gsm8k, median, n=1/1) | 0.89% | 40.8795 | 40.5147 |
| laser-comm-only-6-4 @ ar=128 (openai_gsm8k, median, n=1/1) | 0.88% | 41.37 | 41.0054 |
| laser-comm-only-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 0.52% | 41.37 | 41.1529 |
| laser-comm-only-6-5 @ ar=112 (openai_gsm8k, median, n=1/1) | 0.38% | 40.8795 | 40.7234 |
| laser-comm-only-6-3 @ ar=96 (openai_gsm8k, median, n=1/1) | 0.03% | 37.8605 | 37.8475 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-4 @ ar=128 (openai_gsm8k, median, n=1/1) | 25.48% | 25705.1 | 19156.3 |
| laser-comm-only-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 9.83% | 25705.1 | 23177.8 |
| laser-comm-only-6-5 @ ar=112 (openai_gsm8k, median, n=1/1) | 9.14% | 19399.5 | 17627.3 |
| laser-comm-only-6-4 @ ar=112 (openai_gsm8k, median, n=1/1) | 8.56% | 19399.5 | 17738.3 |
| laser-comm-only-6-5 @ ar=128 (openai_gsm8k, median, n=1/1) | 6.97% | 25705.1 | 23913.7 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-4 @ ar=128 (openai_gsm8k, median, n=1/1) | 42.60% | 15155.8 | 8699.9 |
| laser-comm-only-6-5 @ ar=112 (openai_gsm8k, median, n=1/1) | 19.30% | 8975.25 | 7242.84 |
| laser-comm-only-6-4 @ ar=144 (openai_gsm8k, median, n=1/1) | 18.25% | 19436.3 | 15889.2 |
| laser-comm-only-6-4 @ ar=112 (openai_gsm8k, median, n=1/1) | 17.47% | 8975.25 | 7407.08 |
| laser-comm-only-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 16.31% | 15155.8 | 12683.8 |

## Remote Fraction

Remote CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-29087396/gsm8k/comm-only/summaries/mixtral_dpep4-deepep-ll_comm-only_median_remote_fraction.csv`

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
