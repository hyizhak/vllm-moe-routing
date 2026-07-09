# LASER Win Summary

Serving CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-27326617/comm-only/summaries/mixtral_dpep4-deepep-ht_comm-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-4 @ ar=112 (openai_gsm8k, median, n=1/1) | 2.30% | 21809.6 | 22311.6 |
| laser-comm-only-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 1.30% | 21481.2 | 21760.9 |
| laser-comm-only-6-5 @ ar=128 (openai_gsm8k, median, n=1/1) | 0.71% | 21481.2 | 21633.7 |
| laser-comm-only-6-5 @ ar=112 (openai_gsm8k, median, n=1/1) | 0.57% | 21809.6 | 21934.7 |
| laser-comm-only-6-3 @ ar=112 (openai_gsm8k, median, n=1/1) | -0.10% | 21809.6 | 21788.6 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-4 @ ar=112 (openai_gsm8k, median, n=1/1) | 2.30% | 31368.4 | 32090.7 |
| laser-comm-only-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 1.30% | 30894.4 | 31296.9 |
| laser-comm-only-6-5 @ ar=128 (openai_gsm8k, median, n=1/1) | 0.71% | 30894.4 | 31113.9 |
| laser-comm-only-6-5 @ ar=112 (openai_gsm8k, median, n=1/1) | 0.57% | 31368.4 | 31548.1 |
| laser-comm-only-6-3 @ ar=112 (openai_gsm8k, median, n=1/1) | -0.10% | 31368.4 | 31337.8 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=112 (openai_gsm8k, median, n=1/1) | 0.07% | 39.0395 | 39.0113 |
| laser-comm-only-6-5 @ ar=128 (openai_gsm8k, median, n=1/1) | -0.35% | 39.8368 | 39.977 |
| laser-comm-only-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | -0.55% | 39.8368 | 40.0572 |
| laser-comm-only-6-3 @ ar=112 (openai_gsm8k, median, n=1/1) | -0.70% | 39.0395 | 39.3143 |
| laser-comm-only-6-3 @ ar=144 (openai_gsm8k, median, n=1/1) | -1.09% | 58.5963 | 59.2372 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=112 (openai_gsm8k, median, n=1/1) | 6.98% | 13301.4 | 12373.5 |
| laser-comm-only-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 3.59% | 18998.6 | 18316.9 |
| laser-comm-only-6-3 @ ar=112 (openai_gsm8k, median, n=1/1) | 1.32% | 13301.4 | 13125.5 |
| laser-comm-only-6-5 @ ar=128 (openai_gsm8k, median, n=1/1) | 1.28% | 18998.6 | 18755.6 |
| laser-comm-only-6-4 @ ar=96 (openai_gsm8k, median, n=1/1) | -0.98% | 9324.49 | 9416.27 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-4 @ ar=112 (openai_gsm8k, median, n=1/1) | 49.73% | 3346.36 | 1682.17 |
| laser-comm-only-6-4 @ ar=96 (openai_gsm8k, median, n=1/1) | 35.00% | 230.043 | 149.534 |
| laser-comm-only-6-5 @ ar=112 (openai_gsm8k, median, n=1/1) | 27.51% | 3346.36 | 2425.61 |
| laser-comm-only-6-4 @ ar=144 (openai_gsm8k, median, n=1/1) | 10.92% | 16440.1 | 14644.5 |
| laser-comm-only-6-5 @ ar=144 (openai_gsm8k, median, n=1/1) | 10.37% | 16440.1 | 14735.1 |

## Remote Fraction

Remote CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-27326617/comm-only/summaries/mixtral_dpep4-deepep-ht_comm-only_median_remote_fraction.csv`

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
