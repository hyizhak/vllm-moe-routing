# LASER Win Summary

Serving CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-26897265/load/summaries/mixtral_dpep4-deepep-ht_laser_vs_topk_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-4 @ ar=128 (openai_gsm8k, median, n=1/1) | 3.85% | 19379.7 | 20126.7 |
| laser-6-5 @ ar=128 (openai_gsm8k, median, n=1/1) | 3.58% | 19379.7 | 20073.8 |
| laser-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 3.43% | 19379.7 | 20045.1 |
| laser-6-5 @ ar=80 (openai_gsm8k, median, n=1/1) | 0.15% | 16989.1 | 17015.1 |
| laser-6-4 @ ar=96 (openai_gsm8k, median, n=1/1) | 0.14% | 20014 | 20041 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-4 @ ar=128 (openai_gsm8k, median, n=1/1) | 3.86% | 27871.2 | 28946.4 |
| laser-6-5 @ ar=128 (openai_gsm8k, median, n=1/1) | 3.58% | 27871.2 | 28869.5 |
| laser-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 3.43% | 27871.2 | 28828.2 |
| laser-6-5 @ ar=80 (openai_gsm8k, median, n=1/1) | 0.16% | 24433.1 | 24471.6 |
| laser-6-4 @ ar=96 (openai_gsm8k, median, n=1/1) | 0.14% | 28783.6 | 28824.8 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-5 @ ar=128 (openai_gsm8k, median, n=1/1) | 6.64% | 81.1847 | 75.7929 |
| laser-6-4 @ ar=128 (openai_gsm8k, median, n=1/1) | 6.64% | 81.1847 | 75.7965 |
| laser-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 5.77% | 81.1847 | 76.4995 |
| laser-6-4 @ ar=96 (openai_gsm8k, median, n=1/1) | 5.18% | 44.2543 | 41.9616 |
| laser-6-5 @ ar=96 (openai_gsm8k, median, n=1/1) | 4.98% | 44.2543 | 42.0516 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-5 @ ar=128 (openai_gsm8k, median, n=1/1) | 9.88% | 30199.9 | 27216.3 |
| laser-6-4 @ ar=128 (openai_gsm8k, median, n=1/1) | 9.60% | 30199.9 | 27301.3 |
| laser-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 9.21% | 30199.9 | 27417.4 |
| laser-6-4 @ ar=96 (openai_gsm8k, median, n=1/1) | 5.57% | 11512.6 | 10870.8 |
| laser-6-5 @ ar=96 (openai_gsm8k, median, n=1/1) | 5.47% | 11512.6 | 10882.5 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-5 @ ar=96 (openai_gsm8k, median, n=1/1) | 30.04% | 227.758 | 159.343 |
| laser-6-4 @ ar=96 (openai_gsm8k, median, n=1/1) | 25.10% | 227.758 | 170.586 |
| laser-6-5 @ ar=128 (openai_gsm8k, median, n=1/1) | 16.94% | 9497.77 | 7889.15 |
| laser-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 16.72% | 9497.77 | 7910 |
| laser-6-4 @ ar=128 (openai_gsm8k, median, n=1/1) | 16.05% | 9497.77 | 7973.16 |

## Remote Fraction

Remote CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-26897265/load/summaries/mixtral_dpep4-deepep-ht_laser_vs_topk_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5003 | 0.00% |
| arc_easy | topk | 0.5004 | 0.00% |
| gsm8k | topk | 0.5001 | 0.00% |
| humaneval | topk | 0.5005 | 0.00% |
| mmlu | topk | 0.5006 | 0.00% |
