# LASER Win Summary

Serving CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-27326617/comm-only/summaries/qwen_dpep4-deepep-ht_comm-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-16-11 @ ar=1 (openai_gsm8k, median, n=1/1) | 0.19% | 166.555 | 166.866 |
| laser-comm-only-16-12 @ ar=1 (openai_gsm8k, median, n=1/1) | 0.18% | 166.555 | 166.862 |
| laser-comm-only-16-13 @ ar=1 (openai_gsm8k, median, n=1/1) | -0.56% | 166.555 | 165.628 |
| laser-comm-only-16-11 @ ar=96 (openai_gsm8k, median, n=1/1) | -0.63% | 19439.9 | 19316.9 |
| laser-comm-only-16-12 @ ar=96 (openai_gsm8k, median, n=1/1) | -0.71% | 19439.9 | 19301.2 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-16-11 @ ar=1 (openai_gsm8k, median, n=1/1) | 0.19% | 233.719 | 234.156 |
| laser-comm-only-16-12 @ ar=1 (openai_gsm8k, median, n=1/1) | 0.18% | 233.719 | 234.15 |
| laser-comm-only-16-13 @ ar=1 (openai_gsm8k, median, n=1/1) | -0.56% | 233.719 | 232.419 |
| laser-comm-only-16-11 @ ar=96 (openai_gsm8k, median, n=1/1) | -0.63% | 26979.3 | 26809.1 |
| laser-comm-only-16-12 @ ar=96 (openai_gsm8k, median, n=1/1) | -0.71% | 26979.3 | 26787.6 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-16-10 @ ar=144 (openai_gsm8k, median, n=1/1) | -3.66% | 58.821 | 60.9717 |
| laser-comm-only-16-11 @ ar=64 (openai_gsm8k, median, n=1/1) | -3.71% | 46.4966 | 48.2236 |
| laser-comm-only-16-12 @ ar=144 (openai_gsm8k, median, n=1/1) | -3.73% | 58.821 | 61.0166 |
| laser-comm-only-16-11 @ ar=144 (openai_gsm8k, median, n=1/1) | -3.91% | 58.821 | 61.1198 |
| laser-comm-only-16-12 @ ar=64 (openai_gsm8k, median, n=1/1) | -4.01% | 46.4966 | 48.3633 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-16-10 @ ar=144 (openai_gsm8k, median, n=1/1) | -1.78% | 31005.1 | 31557.7 |
| laser-comm-only-16-13 @ ar=144 (openai_gsm8k, median, n=1/1) | -2.08% | 31005.1 | 31648.5 |
| laser-comm-only-16-13 @ ar=112 (openai_gsm8k, median, n=1/1) | -3.40% | 17820 | 18425.5 |
| laser-comm-only-16-11 @ ar=64 (openai_gsm8k, median, n=1/1) | -3.72% | 11953.5 | 12398.3 |
| laser-comm-only-16-12 @ ar=64 (openai_gsm8k, median, n=1/1) | -4.01% | 11953.5 | 12433.3 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-16-13 @ ar=112 (openai_gsm8k, median, n=1/1) | 7.42% | 4137.43 | 3830.25 |
| laser-comm-only-16-10 @ ar=144 (openai_gsm8k, median, n=1/1) | -0.03% | 16005.8 | 16009.9 |
| laser-comm-only-16-13 @ ar=144 (openai_gsm8k, median, n=1/1) | -0.13% | 16005.8 | 16026.2 |
| laser-comm-only-16-14 @ ar=1 (openai_gsm8k, median, n=1/1) | -0.22% | 71.3071 | 71.4652 |
| laser-comm-only-16-13 @ ar=128 (openai_gsm8k, median, n=1/1) | -1.63% | 10353.5 | 10522.6 |

## Remote Fraction

Remote CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-27326617/comm-only/summaries/qwen_dpep4-deepep-ht_comm-only_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5000 | 0.00% |
| arc_challenge | laser-comm-only-16-10 | 0.4785 | 4.30% |
| arc_challenge | laser-comm-only-16-11 | 0.4710 | 5.80% |
| arc_challenge | laser-comm-only-16-12 | 0.4658 | 6.83% |
| arc_challenge | laser-comm-only-16-13 | 0.4607 | 7.86% |
| arc_challenge | laser-comm-only-16-14 | 0.4582 | 8.35% |
| arc_challenge | laser-comm-only-16-9 | 0.4876 | 2.47% |
| arc_easy | topk | 0.4997 | 0.00% |
| arc_easy | laser-comm-only-16-10 | 0.4781 | 4.32% |
| arc_easy | laser-comm-only-16-11 | 0.4707 | 5.81% |
| arc_easy | laser-comm-only-16-12 | 0.4654 | 6.86% |
| arc_easy | laser-comm-only-16-13 | 0.4605 | 7.84% |
| arc_easy | laser-comm-only-16-14 | 0.4577 | 8.40% |
| arc_easy | laser-comm-only-16-9 | 0.4871 | 2.52% |
| gsm8k | topk | 0.5000 | 0.00% |
| gsm8k | laser-comm-only-16-10 | 0.4685 | 6.30% |
| gsm8k | laser-comm-only-16-11 | 0.4561 | 8.79% |
| gsm8k | laser-comm-only-16-12 | 0.4457 | 10.86% |
| gsm8k | laser-comm-only-16-13 | 0.4374 | 12.52% |
| gsm8k | laser-comm-only-16-14 | 0.4305 | 13.90% |
| gsm8k | laser-comm-only-16-9 | 0.4831 | 3.37% |
| humaneval | topk | 0.4992 | 0.00% |
| humaneval | laser-comm-only-16-10 | 0.4742 | 5.00% |
| humaneval | laser-comm-only-16-11 | 0.4649 | 6.88% |
| humaneval | laser-comm-only-16-12 | 0.4567 | 8.52% |
| humaneval | laser-comm-only-16-13 | 0.4511 | 9.63% |
| humaneval | laser-comm-only-16-9 | 0.4864 | 2.56% |
| mmlu | topk | 0.4974 | 0.00% |
| mmlu | laser-comm-only-16-10 | 0.4786 | 3.78% |
| mmlu | laser-comm-only-16-11 | 0.4726 | 4.99% |
| mmlu | laser-comm-only-16-12 | 0.4683 | 5.86% |
| mmlu | laser-comm-only-16-13 | 0.4644 | 6.64% |
| mmlu | laser-comm-only-16-14 | 0.4616 | 7.20% |
| mmlu | laser-comm-only-16-9 | 0.4866 | 2.17% |
