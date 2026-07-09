# LASER Win Summary

Serving CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-26998008/load/summaries/deepseek_tpep4-deepep-ht_laser_vs_topk_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-9 @ ar=80 (openai_gsm8k, median, n=1/1) | 0.99% | 16789.9 | 16955.8 |
| laser-12-7 @ ar=16 (openai_gsm8k, median, n=1/1) | 0.02% | 3888.56 | 3889.24 |
| laser-12-8 @ ar=16 (openai_gsm8k, median, n=1/1) | 0.01% | 3888.56 | 3889.05 |
| laser-12-7 @ ar=32 (openai_gsm8k, median, n=1/1) | 0.01% | 7560.92 | 7561.69 |
| laser-12-7 @ ar=1 (openai_gsm8k, median, n=1/1) | 0.01% | 197.662 | 197.676 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-9 @ ar=80 (openai_gsm8k, median, n=1/1) | 0.99% | 23775 | 24009.7 |
| laser-12-7 @ ar=16 (openai_gsm8k, median, n=1/1) | 0.02% | 5510.76 | 5511.72 |
| laser-12-8 @ ar=16 (openai_gsm8k, median, n=1/1) | 0.01% | 5510.76 | 5511.45 |
| laser-12-7 @ ar=32 (openai_gsm8k, median, n=1/1) | 0.01% | 10710 | 10711.1 |
| laser-12-7 @ ar=1 (openai_gsm8k, median, n=1/1) | 0.01% | 282.891 | 282.91 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-9 @ ar=80 (openai_gsm8k, median, n=1/1) | 1.22% | 27.4002 | 27.0646 |
| laser-12-7 @ ar=64 (openai_gsm8k, median, n=1/1) | 0.57% | 10.893 | 10.8313 |
| laser-12-7 @ ar=48 (openai_gsm8k, median, n=1/1) | 0.13% | 8.73635 | 8.7249 |
| laser-12-7 @ ar=16 (openai_gsm8k, median, n=1/1) | 0.04% | 6.80021 | 6.79739 |
| laser-12-7 @ ar=32 (openai_gsm8k, median, n=1/1) | -0.13% | 7.7012 | 7.71152 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-9 @ ar=80 (openai_gsm8k, median, n=1/1) | 3.52% | 9406.36 | 9074.93 |
| laser-12-7 @ ar=64 (openai_gsm8k, median, n=1/1) | 0.60% | 2809.45 | 2792.5 |
| laser-12-7 @ ar=48 (openai_gsm8k, median, n=1/1) | 0.13% | 2251.91 | 2248.89 |
| laser-12-7 @ ar=16 (openai_gsm8k, median, n=1/1) | 0.05% | 1751.86 | 1751.05 |
| laser-12-7 @ ar=1 (openai_gsm8k, median, n=1/1) | -0.10% | 1148.69 | 1149.79 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-9 @ ar=80 (openai_gsm8k, median, n=1/1) | 10.16% | 2419.32 | 2173.45 |
| laser-12-7 @ ar=64 (openai_gsm8k, median, n=1/1) | 3.83% | 31.7395 | 30.5241 |
| laser-12-8 @ ar=1 (openai_gsm8k, median, n=1/1) | 3.26% | 15.9448 | 15.4257 |
| laser-12-7 @ ar=1 (openai_gsm8k, median, n=1/1) | 2.96% | 15.9448 | 15.4731 |
| laser-12-8 @ ar=64 (openai_gsm8k, median, n=1/1) | 2.77% | 31.7395 | 30.8598 |

## Remote Fraction

Remote CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-26998008/load/summaries/deepseek_tpep4-deepep-ht_laser_vs_topk_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5001 | 0.00% |
| arc_easy | topk | 0.4998 | 0.00% |
| gsm8k | topk | 0.4996 | 0.00% |
| humaneval | topk | 0.4998 | 0.00% |
| mmlu | topk | 0.5009 | 0.00% |
