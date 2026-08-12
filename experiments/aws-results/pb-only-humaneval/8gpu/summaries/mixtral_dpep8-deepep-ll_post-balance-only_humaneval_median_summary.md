# LASER Win Summary

Serving CSV: `/tmp/workspace/vllm-moe-routing/experiments/aws_results/pb-only-humaneval/8gpu/summaries/mixtral_dpep8-deepep-ll_post-balance-only_humaneval_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-6-5 @ ar=18 (openai_openai_humaneval, median, n=1/1) | 0.24% | 2950.25 | 2957.42 |
| laser-pb-only-6-5 @ ar=21 (openai_openai_humaneval, median, n=1/1) | 0.19% | 3140.33 | 3146.23 |
| laser-pb-only-6-5 @ ar=11 (openai_openai_humaneval, median, n=1/1) | 0.15% | 2262.64 | 2265.94 |
| laser-pb-only-6-5 @ ar=14 (openai_openai_humaneval, median, n=1/1) | 0.13% | 2613.05 | 2616.56 |
| laser-pb-only-6-5 @ ar=4 (openai_openai_humaneval, median, n=1/1) | -0.07% | 872.445 | 871.813 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-6-5 @ ar=18 (openai_openai_humaneval, median, n=1/1) | 0.24% | 5345.94 | 5358.93 |
| laser-pb-only-6-5 @ ar=21 (openai_openai_humaneval, median, n=1/1) | 0.23% | 5688.73 | 5701.64 |
| laser-pb-only-6-5 @ ar=11 (openai_openai_humaneval, median, n=1/1) | 0.15% | 4096.18 | 4102.15 |
| laser-pb-only-6-5 @ ar=14 (openai_openai_humaneval, median, n=1/1) | 0.13% | 4743.07 | 4749.45 |
| laser-pb-only-6-5 @ ar=4 (openai_openai_humaneval, median, n=1/1) | -0.07% | 1590.93 | 1589.77 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-6-5 @ ar=14 (openai_openai_humaneval, median, n=1/1) | 2.49% | 112.02 | 109.228 |
| laser-pb-only-6-5 @ ar=11 (openai_openai_humaneval, median, n=1/1) | 1.93% | 72.6897 | 71.2834 |
| laser-pb-only-6-5 @ ar=21 (openai_openai_humaneval, median, n=1/1) | 1.61% | 190.382 | 187.325 |
| laser-pb-only-6-5 @ ar=18 (openai_openai_humaneval, median, n=1/1) | 1.21% | 157.4 | 155.498 |
| laser-pb-only-6-5 @ ar=16 (openai_openai_humaneval, median, n=1/1) | 0.50% | 134.836 | 134.167 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-6-5 @ ar=14 (openai_openai_humaneval, median, n=1/1) | 2.50% | 28774.2 | 28055.5 |
| laser-pb-only-6-5 @ ar=11 (openai_openai_humaneval, median, n=1/1) | 1.94% | 18681.5 | 18319.4 |
| laser-pb-only-6-5 @ ar=21 (openai_openai_humaneval, median, n=1/1) | 1.61% | 48881.6 | 48093.4 |
| laser-pb-only-6-5 @ ar=18 (openai_openai_humaneval, median, n=1/1) | 1.21% | 40416.9 | 39928.7 |
| laser-pb-only-6-5 @ ar=16 (openai_openai_humaneval, median, n=1/1) | 0.51% | 34632 | 34456.1 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-6-5 @ ar=14 (openai_openai_humaneval, median, n=1/1) | 3.20% | 209.156 | 202.463 |
| laser-pb-only-6-5 @ ar=8 (openai_openai_humaneval, median, n=1/1) | 2.72% | 101.025 | 98.2764 |
| laser-pb-only-6-5 @ ar=21 (openai_openai_humaneval, median, n=1/1) | 2.64% | 334.262 | 325.433 |
| laser-pb-only-6-5 @ ar=11 (openai_openai_humaneval, median, n=1/1) | 2.38% | 145.594 | 142.124 |
| laser-pb-only-6-5 @ ar=16 (openai_openai_humaneval, median, n=1/1) | 2.12% | 248.789 | 243.519 |

## Remote Fraction

Remote CSV: `/tmp/workspace/vllm-moe-routing/experiments/aws_results/pb-only-humaneval/8gpu/summaries/mixtral_dpep8-deepep-ll_post-balance-only_humaneval_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5003 | 0.00% |
| arc_easy | topk | 0.5004 | 0.00% |
| gsm8k | topk | 0.5001 | 0.00% |
| humaneval | topk | 0.5005 | 0.00% |
| mmlu | topk | 0.5006 | 0.00% |
