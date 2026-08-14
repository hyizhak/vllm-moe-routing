# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/deepseek-humaneval/summaries/deepseek_dpep2-deepep-ht_comm-only_humaneval_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=20 (openai_openai_humaneval, median, n=3/3) | 7.64% | 3464.54 | 3729.11 |
| laser-comm-only-32-30 @ ar=20 (openai_openai_humaneval, median, n=3/3) | 6.67% | 3464.54 | 3695.61 |
| laser-comm-only-32-26 @ ar=20 (openai_openai_humaneval, median, n=3/3) | 6.50% | 3464.54 | 3689.75 |
| laser-comm-only-32-30 @ ar=16 (openai_openai_humaneval, median, n=3/3) | 5.78% | 3015.09 | 3189.3 |
| laser-comm-only-32-26 @ ar=16 (openai_openai_humaneval, median, n=3/3) | 5.72% | 3015.09 | 3187.62 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=20 (openai_openai_humaneval, median, n=3/3) | 7.63% | 6156.46 | 6626.44 |
| laser-comm-only-32-30 @ ar=20 (openai_openai_humaneval, median, n=3/3) | 6.67% | 6156.46 | 6567.08 |
| laser-comm-only-32-26 @ ar=20 (openai_openai_humaneval, median, n=3/3) | 6.50% | 6156.46 | 6556.67 |
| laser-comm-only-32-30 @ ar=16 (openai_openai_humaneval, median, n=3/3) | 5.77% | 5358.1 | 5667.51 |
| laser-comm-only-32-26 @ ar=16 (openai_openai_humaneval, median, n=3/3) | 5.72% | 5358.1 | 5664.53 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-26 @ ar=16 (openai_openai_humaneval, median, n=3/3) | 21.78% | 119.877 | 93.7654 |
| laser-comm-only-32-30 @ ar=16 (openai_openai_humaneval, median, n=3/3) | 21.46% | 119.877 | 94.1482 |
| laser-comm-only-32-22 @ ar=16 (openai_openai_humaneval, median, n=3/3) | 21.22% | 119.877 | 94.4418 |
| laser-comm-only-32-22 @ ar=20 (openai_openai_humaneval, median, n=3/3) | 20.57% | 152.315 | 120.985 |
| laser-comm-only-32-30 @ ar=12 (openai_openai_humaneval, median, n=3/3) | 20.13% | 81.0985 | 64.7726 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-26 @ ar=16 (openai_openai_humaneval, median, n=3/3) | 21.80% | 30842.7 | 24119.1 |
| laser-comm-only-32-30 @ ar=16 (openai_openai_humaneval, median, n=3/3) | 21.38% | 30842.7 | 24248.7 |
| laser-comm-only-32-22 @ ar=16 (openai_openai_humaneval, median, n=3/3) | 21.37% | 30842.7 | 24251.2 |
| laser-comm-only-32-22 @ ar=20 (openai_openai_humaneval, median, n=3/3) | 20.38% | 39138.6 | 31161 |
| laser-comm-only-32-30 @ ar=12 (openai_openai_humaneval, median, n=3/3) | 20.20% | 20845.7 | 16634 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-30 @ ar=16 (openai_openai_humaneval, median, n=3/3) | 22.11% | 244.386 | 190.354 |
| laser-comm-only-32-22 @ ar=16 (openai_openai_humaneval, median, n=3/3) | 20.15% | 244.386 | 195.139 |
| laser-comm-only-32-26 @ ar=16 (openai_openai_humaneval, median, n=3/3) | 19.87% | 244.386 | 195.816 |
| laser-comm-only-32-22 @ ar=12 (openai_openai_humaneval, median, n=3/3) | 18.57% | 171.408 | 139.582 |
| laser-comm-only-32-30 @ ar=12 (openai_openai_humaneval, median, n=3/3) | 17.63% | 171.408 | 141.195 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/deepseek-humaneval/summaries/deepseek_dpep2-deepep-ht_comm-only_humaneval_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5001 | 0.00% |
| arc_easy | topk | 0.4998 | 0.00% |
| gsm8k | topk | 0.4997 | 0.00% |
| humaneval | topk | 0.5002 | 0.00% |
| mmlu | topk | 0.5009 | 0.00% |
