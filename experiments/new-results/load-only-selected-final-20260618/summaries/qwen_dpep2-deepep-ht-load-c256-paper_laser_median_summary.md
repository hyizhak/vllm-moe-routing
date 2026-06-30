# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-selected-final-20260618/summaries/qwen_dpep2-deepep-ht-load-c256-paper_laser_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-9 @ ar=8 (openai_gsm8k, median, n=1/1) | -1.09% | 1741.96 | 1722.97 |
| laser-16-9 @ ar=2 (openai_gsm8k, median, n=1/1) | -1.23% | 430.697 | 425.387 |
| laser-16-9 @ ar=6 (openai_gsm8k, median, n=1/1) | -1.25% | 1352.99 | 1336.12 |
| laser-16-9 @ ar=10 (openai_gsm8k, median, n=1/1) | -1.25% | 2064.04 | 2038.25 |
| laser-16-9 @ ar=4 (openai_gsm8k, median, n=1/1) | -1.38% | 893.04 | 880.677 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-9 @ ar=8 (openai_gsm8k, median, n=1/1) | -1.09% | 2419.28 | 2392.9 |
| laser-16-9 @ ar=2 (openai_gsm8k, median, n=1/1) | -1.23% | 597.997 | 590.624 |
| laser-16-9 @ ar=6 (openai_gsm8k, median, n=1/1) | -1.25% | 1876.68 | 1853.28 |
| laser-16-9 @ ar=10 (openai_gsm8k, median, n=1/1) | -1.25% | 2865.56 | 2829.76 |
| laser-16-9 @ ar=4 (openai_gsm8k, median, n=1/1) | -1.38% | 1239.86 | 1222.7 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-9 @ ar=10 (openai_gsm8k, median, n=1/1) | -3.62% | 146.283 | 151.58 |
| laser-16-9 @ ar=8 (openai_gsm8k, median, n=1/1) | -4.20% | 103.302 | 107.637 |
| laser-16-9 @ ar=6 (openai_gsm8k, median, n=1/1) | -5.72% | 75.8077 | 80.141 |
| laser-16-9 @ ar=2 (openai_gsm8k, median, n=1/1) | -10.69% | 60.6558 | 67.142 |
| laser-16-9 @ ar=4 (openai_gsm8k, median, n=1/1) | -11.95% | 64.4363 | 72.1375 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-9 @ ar=10 (openai_gsm8k, median, n=1/1) | -3.61% | 37578.4 | 38936.2 |
| laser-16-9 @ ar=8 (openai_gsm8k, median, n=1/1) | -4.18% | 26545.8 | 27656.5 |
| laser-16-9 @ ar=6 (openai_gsm8k, median, n=1/1) | -5.70% | 19486.4 | 20596.3 |
| laser-16-9 @ ar=2 (openai_gsm8k, median, n=1/1) | -10.67% | 15578.6 | 17240.9 |
| laser-16-9 @ ar=4 (openai_gsm8k, median, n=1/1) | -11.90% | 16561.4 | 18532.7 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-9 @ ar=10 (openai_gsm8k, median, n=1/1) | -2.58% | 276.224 | 283.361 |
| laser-16-9 @ ar=8 (openai_gsm8k, median, n=1/1) | -2.68% | 203.658 | 209.121 |
| laser-16-9 @ ar=6 (openai_gsm8k, median, n=1/1) | -3.15% | 155.485 | 160.386 |
| laser-16-9 @ ar=4 (openai_gsm8k, median, n=1/1) | -5.77% | 130.163 | 137.674 |
| laser-16-9 @ ar=2 (openai_gsm8k, median, n=1/1) | -7.54% | 111.335 | 119.733 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-selected-final-20260618/summaries/qwen_dpep2-deepep-ht-load-c256-paper_laser_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5000 | 0.00% |
| arc_easy | topk | 0.4997 | 0.00% |
| gsm8k | topk | 0.5000 | 0.00% |
| humaneval | topk | 0.4992 | 0.00% |
| mmlu | topk | 0.4974 | 0.00% |
