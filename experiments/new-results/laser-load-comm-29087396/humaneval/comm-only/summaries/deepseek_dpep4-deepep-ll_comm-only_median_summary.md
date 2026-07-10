# LASER Win Summary

Serving CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-29087396/humaneval/comm-only/summaries/deepseek_dpep4-deepep-ll_comm-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-12-7 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 1.82% | 10142 | 10327 |
| laser-comm-only-12-9 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 1.52% | 10142 | 10296.4 |
| laser-comm-only-12-8 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 1.35% | 10142 | 10278.9 |
| laser-comm-only-12-7 @ ar=112 (openai_openai_humaneval, median, n=1/1) | 0.44% | 10623.5 | 10670.4 |
| laser-comm-only-12-7 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 0.42% | 10425.2 | 10468.5 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-12-7 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 1.81% | 18019 | 18345 |
| laser-comm-only-12-9 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 1.53% | 18019 | 18294 |
| laser-comm-only-12-8 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 1.34% | 18019 | 18260.8 |
| laser-comm-only-12-7 @ ar=112 (openai_openai_humaneval, median, n=1/1) | 0.43% | 18874.9 | 18956.6 |
| laser-comm-only-12-7 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 0.42% | 18520.3 | 18598.3 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-12-7 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 5.61% | 96.5365 | 91.1247 |
| laser-comm-only-12-9 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 5.34% | 96.5365 | 91.3769 |
| laser-comm-only-12-8 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 5.03% | 96.5365 | 91.6815 |
| laser-comm-only-12-7 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 0.30% | 98.909 | 98.6116 |
| laser-comm-only-12-7 @ ar=112 (openai_openai_humaneval, median, n=1/1) | 0.26% | 100.866 | 100.602 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-12-7 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 12.01% | 31468 | 27688.2 |
| laser-comm-only-12-9 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 11.83% | 31468 | 27745.6 |
| laser-comm-only-12-8 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 11.25% | 31468 | 27926.4 |
| laser-comm-only-12-8 @ ar=112 (openai_openai_humaneval, median, n=1/1) | 0.35% | 60195.4 | 59984.3 |
| laser-comm-only-12-8 @ ar=144 (openai_openai_humaneval, median, n=1/1) | 0.34% | 78865.5 | 78596 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-12-9 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 35.13% | 6851.15 | 4444.48 |
| laser-comm-only-12-7 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 35.03% | 6851.15 | 4451.44 |
| laser-comm-only-12-8 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 33.62% | 6851.15 | 4547.61 |
| laser-comm-only-12-8 @ ar=32 (openai_openai_humaneval, median, n=1/1) | 8.04% | 164.714 | 151.472 |
| laser-comm-only-12-8 @ ar=1 (openai_openai_humaneval, median, n=1/1) | 7.46% | 103.068 | 95.3823 |

## Remote Fraction

Remote CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-29087396/humaneval/comm-only/summaries/deepseek_dpep4-deepep-ll_comm-only_median_remote_fraction.csv`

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
| gsm8k | topk | 0.4997 | 0.00% |
| gsm8k | laser-comm-only-12-7 | 0.4851 | 2.92% |
| gsm8k | laser-comm-only-12-8 | 0.4736 | 5.24% |
| gsm8k | laser-comm-only-12-9 | 0.4664 | 6.66% |
| humaneval | topk | 0.4998 | 0.00% |
| humaneval | laser-comm-only-12-7 | 0.4781 | 4.35% |
| humaneval | laser-comm-only-12-8 | 0.4602 | 7.93% |
| humaneval | laser-comm-only-12-9 | 0.4433 | 11.30% |
| mmlu | topk | 0.5009 | 0.00% |
| mmlu | laser-comm-only-12-7 | 0.4870 | 2.78% |
| mmlu | laser-comm-only-12-8 | 0.4772 | 4.74% |
| mmlu | laser-comm-only-12-9 | 0.4696 | 6.24% |
