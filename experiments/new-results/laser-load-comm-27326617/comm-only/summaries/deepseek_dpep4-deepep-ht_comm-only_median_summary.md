# LASER Win Summary

Serving CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-27326617/comm-only/summaries/deepseek_dpep4-deepep-ht_comm-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-12-9 @ ar=112 (openai_gsm8k, median, n=1/1) | 5.32% | 22071.7 | 23246.6 |
| laser-comm-only-12-8 @ ar=112 (openai_gsm8k, median, n=1/1) | 4.03% | 22071.7 | 22961.1 |
| laser-comm-only-12-7 @ ar=112 (openai_gsm8k, median, n=1/1) | 2.86% | 22071.7 | 22703.1 |
| laser-comm-only-12-9 @ ar=80 (openai_gsm8k, median, n=1/1) | 2.18% | 16918.9 | 17287.6 |
| laser-comm-only-12-8 @ ar=80 (openai_gsm8k, median, n=1/1) | 2.02% | 16918.9 | 17261.4 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-12-9 @ ar=112 (openai_gsm8k, median, n=1/1) | 5.32% | 31256.8 | 32920.6 |
| laser-comm-only-12-8 @ ar=112 (openai_gsm8k, median, n=1/1) | 4.03% | 31256.8 | 32517.4 |
| laser-comm-only-12-7 @ ar=112 (openai_gsm8k, median, n=1/1) | 2.86% | 31256.8 | 32152 |
| laser-comm-only-12-9 @ ar=80 (openai_gsm8k, median, n=1/1) | 2.17% | 23959.5 | 24480.1 |
| laser-comm-only-12-8 @ ar=80 (openai_gsm8k, median, n=1/1) | 2.02% | 23959.5 | 24443 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-12-9 @ ar=144 (openai_gsm8k, median, n=1/1) | 26.39% | 49.1836 | 36.2029 |
| laser-comm-only-12-7 @ ar=144 (openai_gsm8k, median, n=1/1) | 25.72% | 49.1836 | 36.5323 |
| laser-comm-only-12-8 @ ar=144 (openai_gsm8k, median, n=1/1) | 25.39% | 49.1836 | 36.6979 |
| laser-comm-only-12-9 @ ar=128 (openai_gsm8k, median, n=1/1) | 24.80% | 47.1841 | 35.4821 |
| laser-comm-only-12-8 @ ar=128 (openai_gsm8k, median, n=1/1) | 24.31% | 47.1841 | 35.7121 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-12-9 @ ar=128 (openai_gsm8k, median, n=1/1) | 16.72% | 19934.6 | 16601.2 |
| laser-comm-only-12-9 @ ar=144 (openai_gsm8k, median, n=1/1) | 16.47% | 27204.8 | 22724.1 |
| laser-comm-only-12-9 @ ar=112 (openai_gsm8k, median, n=1/1) | 15.73% | 11581.4 | 9759.64 |
| laser-comm-only-12-8 @ ar=128 (openai_gsm8k, median, n=1/1) | 14.82% | 19934.6 | 16980.3 |
| laser-comm-only-12-9 @ ar=64 (openai_gsm8k, median, n=1/1) | 12.36% | 9582.89 | 8397.97 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-12-9 @ ar=112 (openai_gsm8k, median, n=1/1) | 39.10% | 1946.66 | 1185.47 |
| laser-comm-only-12-9 @ ar=96 (openai_gsm8k, median, n=1/1) | 31.95% | 139.082 | 94.6463 |
| laser-comm-only-12-7 @ ar=96 (openai_gsm8k, median, n=1/1) | 23.87% | 139.082 | 105.886 |
| laser-comm-only-12-8 @ ar=112 (openai_gsm8k, median, n=1/1) | 16.22% | 1946.66 | 1630.91 |
| laser-comm-only-12-9 @ ar=32 (openai_gsm8k, median, n=1/1) | 10.56% | 69.3012 | 61.9837 |

## Remote Fraction

Remote CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-27326617/comm-only/summaries/deepseek_dpep4-deepep-ht_comm-only_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5001 | 0.00% |
| arc_challenge | laser-comm-only-12-7 | 0.4861 | 2.81% |
| arc_challenge | laser-comm-only-12-8 | 0.4759 | 4.84% |
| arc_challenge | laser-comm-only-12-9 | 0.4692 | 6.19% |
| arc_easy | topk | 0.4998 | 0.00% |
| arc_easy | laser-comm-only-12-7 | 0.4861 | 2.74% |
| arc_easy | laser-comm-only-12-8 | 0.4766 | 4.63% |
| arc_easy | laser-comm-only-12-9 | 0.4703 | 5.89% |
| gsm8k | topk | 0.4996 | 0.00% |
| gsm8k | laser-comm-only-12-7 | 0.4851 | 2.90% |
| gsm8k | laser-comm-only-12-8 | 0.4736 | 5.22% |
| gsm8k | laser-comm-only-12-9 | 0.4655 | 6.82% |
| humaneval | topk | 0.4998 | 0.00% |
| humaneval | laser-comm-only-12-7 | 0.4781 | 4.35% |
| humaneval | laser-comm-only-12-8 | 0.4602 | 7.93% |
| humaneval | laser-comm-only-12-9 | 0.4433 | 11.30% |
| mmlu | topk | 0.5009 | 0.00% |
| mmlu | laser-comm-only-12-7 | 0.4870 | 2.78% |
| mmlu | laser-comm-only-12-8 | 0.4772 | 4.74% |
| mmlu | laser-comm-only-12-9 | 0.4696 | 6.24% |
