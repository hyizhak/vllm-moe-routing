# LASER Win Summary

Serving CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-29087396/humaneval/comm-only/summaries/mixtral_dpep4-deepep-ll_comm-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-3 @ ar=144 (openai_openai_humaneval, median, n=1/1) | 5.65% | 17768.4 | 18771.8 |
| laser-comm-only-6-3 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 4.64% | 18359.3 | 19211.3 |
| laser-comm-only-6-4 @ ar=144 (openai_openai_humaneval, median, n=1/1) | 2.41% | 17768.4 | 18196.3 |
| laser-comm-only-6-5 @ ar=144 (openai_openai_humaneval, median, n=1/1) | 1.80% | 17768.4 | 18088.2 |
| laser-comm-only-6-3 @ ar=112 (openai_openai_humaneval, median, n=1/1) | 1.59% | 18820.1 | 19119.7 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-3 @ ar=144 (openai_openai_humaneval, median, n=1/1) | 5.65% | 32171.9 | 33990.2 |
| laser-comm-only-6-3 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 4.64% | 33246.5 | 34789.4 |
| laser-comm-only-6-4 @ ar=144 (openai_openai_humaneval, median, n=1/1) | 2.39% | 32171.9 | 32942.4 |
| laser-comm-only-6-5 @ ar=144 (openai_openai_humaneval, median, n=1/1) | 1.79% | 32171.9 | 32747.7 |
| laser-comm-only-6-3 @ ar=112 (openai_openai_humaneval, median, n=1/1) | 1.60% | 34069.5 | 34614.2 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-3 @ ar=144 (openai_openai_humaneval, median, n=1/1) | 5.48% | 60.5209 | 57.2039 |
| laser-comm-only-6-3 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 4.67% | 57.6358 | 54.9433 |
| laser-comm-only-6-4 @ ar=144 (openai_openai_humaneval, median, n=1/1) | 2.41% | 60.5209 | 59.0626 |
| laser-comm-only-6-5 @ ar=144 (openai_openai_humaneval, median, n=1/1) | 1.87% | 60.5209 | 59.3918 |
| laser-comm-only-6-3 @ ar=112 (openai_openai_humaneval, median, n=1/1) | 1.41% | 46.7617 | 46.1001 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-3 @ ar=144 (openai_openai_humaneval, median, n=1/1) | 11.64% | 39900.3 | 35255.3 |
| laser-comm-only-6-3 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 8.83% | 30754.9 | 28040.3 |
| laser-comm-only-6-5 @ ar=144 (openai_openai_humaneval, median, n=1/1) | 6.03% | 39900.3 | 37494.9 |
| laser-comm-only-6-4 @ ar=144 (openai_openai_humaneval, median, n=1/1) | 5.49% | 39900.3 | 37711.8 |
| laser-comm-only-6-5 @ ar=96 (openai_openai_humaneval, median, n=1/1) | 3.91% | 14122.3 | 13569.7 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-6-5 @ ar=96 (openai_openai_humaneval, median, n=1/1) | 17.81% | 2565.4 | 2108.41 |
| laser-comm-only-6-3 @ ar=144 (openai_openai_humaneval, median, n=1/1) | 15.53% | 24467.5 | 20668.3 |
| laser-comm-only-6-3 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 12.63% | 16057.8 | 14029.7 |
| laser-comm-only-6-4 @ ar=96 (openai_openai_humaneval, median, n=1/1) | 12.28% | 2565.4 | 2250.49 |
| laser-comm-only-6-3 @ ar=96 (openai_openai_humaneval, median, n=1/1) | 11.94% | 2565.4 | 2259.09 |

## Remote Fraction

Remote CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-29087396/humaneval/comm-only/summaries/mixtral_dpep4-deepep-ll_comm-only_median_remote_fraction.csv`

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
