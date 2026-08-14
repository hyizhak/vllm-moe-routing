# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/qwen-humaneval/summaries/qwen_dpep2-deepep-ht_comm-only_humaneval_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-26 @ ar=12 (openai_openai_humaneval, median, n=3/3) | 11.15% | 1987.67 | 2209.26 |
| laser-comm-only-32-30 @ ar=12 (openai_openai_humaneval, median, n=3/3) | 11.08% | 1987.67 | 2207.82 |
| laser-comm-only-32-22 @ ar=12 (openai_openai_humaneval, median, n=3/3) | 10.82% | 1987.67 | 2202.74 |
| laser-comm-only-32-26 @ ar=16 (openai_openai_humaneval, median, n=3/3) | 9.09% | 2587.47 | 2822.64 |
| laser-comm-only-32-30 @ ar=16 (openai_openai_humaneval, median, n=3/3) | 8.59% | 2587.47 | 2809.77 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-26 @ ar=12 (openai_openai_humaneval, median, n=3/3) | 11.16% | 3387.05 | 3764.99 |
| laser-comm-only-32-30 @ ar=12 (openai_openai_humaneval, median, n=3/3) | 11.09% | 3387.05 | 3762.53 |
| laser-comm-only-32-22 @ ar=12 (openai_openai_humaneval, median, n=3/3) | 10.83% | 3387.05 | 3753.87 |
| laser-comm-only-32-26 @ ar=16 (openai_openai_humaneval, median, n=3/3) | 9.08% | 4399.64 | 4799.26 |
| laser-comm-only-32-30 @ ar=16 (openai_openai_humaneval, median, n=3/3) | 8.59% | 4399.64 | 4777.45 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-26 @ ar=12 (openai_openai_humaneval, median, n=3/3) | 20.11% | 192.982 | 154.174 |
| laser-comm-only-32-22 @ ar=12 (openai_openai_humaneval, median, n=3/3) | 19.98% | 192.982 | 154.418 |
| laser-comm-only-32-30 @ ar=12 (openai_openai_humaneval, median, n=3/3) | 19.50% | 192.982 | 155.345 |
| laser-comm-only-32-26 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 18.97% | 119.994 | 97.226 |
| laser-comm-only-32-30 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 18.70% | 119.994 | 97.5507 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=12 (openai_openai_humaneval, median, n=3/3) | 20.20% | 49641.5 | 39613.6 |
| laser-comm-only-32-26 @ ar=12 (openai_openai_humaneval, median, n=3/3) | 20.06% | 49641.5 | 39682.5 |
| laser-comm-only-32-30 @ ar=12 (openai_openai_humaneval, median, n=3/3) | 19.80% | 49641.5 | 39815 |
| laser-comm-only-32-26 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 18.91% | 30805.2 | 24981.3 |
| laser-comm-only-32-30 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 18.55% | 30805.2 | 25089.7 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 19.74% | 259.599 | 208.363 |
| laser-comm-only-32-30 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 18.03% | 259.599 | 212.804 |
| laser-comm-only-32-26 @ ar=8 (openai_openai_humaneval, median, n=3/3) | 17.18% | 259.599 | 215.01 |
| laser-comm-only-32-26 @ ar=12 (openai_openai_humaneval, median, n=3/3) | 12.02% | 385.373 | 339.05 |
| laser-comm-only-32-22 @ ar=12 (openai_openai_humaneval, median, n=3/3) | 11.16% | 385.373 | 342.383 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/qwen-humaneval/summaries/qwen_dpep2-deepep-ht_comm-only_humaneval_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.4940 | 0.00% |
| arc_easy | topk | 0.4919 | 0.00% |
| gsm8k | topk | 0.4882 | 0.00% |
| humaneval | topk | 0.5077 | 0.00% |
| mmlu | topk | 0.4930 | 0.00% |
