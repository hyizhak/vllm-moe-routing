# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-selected-final-20260618/summaries/mixtral_dpep2-deepep-ht-load-c256-paper_laser_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-3 @ ar=8 (openai_gsm8k, median, n=1/1) | 2.76% | 1572.54 | 1615.98 |
| laser-6-3 @ ar=6 (openai_gsm8k, median, n=1/1) | 2.22% | 1242.84 | 1270.43 |
| laser-6-3 @ ar=4 (openai_gsm8k, median, n=1/1) | -0.28% | 874.962 | 872.523 |
| laser-6-3 @ ar=2 (openai_gsm8k, median, n=1/1) | -0.63% | 428.163 | 425.447 |
| laser-6-3 @ ar=10 (openai_gsm8k, median, n=1/1) | -1.49% | 2021.74 | 1991.53 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-3 @ ar=8 (openai_gsm8k, median, n=1/1) | 2.76% | 2263.42 | 2325.94 |
| laser-6-3 @ ar=6 (openai_gsm8k, median, n=1/1) | 2.22% | 1786.82 | 1826.49 |
| laser-6-3 @ ar=4 (openai_gsm8k, median, n=1/1) | -0.28% | 1258.96 | 1255.45 |
| laser-6-3 @ ar=2 (openai_gsm8k, median, n=1/1) | -0.63% | 616.317 | 612.408 |
| laser-6-3 @ ar=10 (openai_gsm8k, median, n=1/1) | -1.49% | 2909.18 | 2865.71 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-3 @ ar=8 (openai_gsm8k, median, n=1/1) | 0.69% | 142.255 | 141.27 |
| laser-6-3 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.57% | 107.931 | 108.547 |
| laser-6-3 @ ar=2 (openai_gsm8k, median, n=1/1) | -1.25% | 76.1324 | 77.0876 |
| laser-6-3 @ ar=4 (openai_gsm8k, median, n=1/1) | -1.95% | 87.5876 | 89.2973 |
| laser-6-3 @ ar=10 (openai_gsm8k, median, n=1/1) | -10.95% | 147.351 | 163.486 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-3 @ ar=8 (openai_gsm8k, median, n=1/1) | 0.69% | 36536.1 | 36284.8 |
| laser-6-3 @ ar=6 (openai_gsm8k, median, n=1/1) | -0.61% | 27727.6 | 27896.8 |
| laser-6-3 @ ar=2 (openai_gsm8k, median, n=1/1) | -1.08% | 19616.4 | 19828.9 |
| laser-6-3 @ ar=4 (openai_gsm8k, median, n=1/1) | -1.81% | 22597.3 | 23005.9 |
| laser-6-3 @ ar=10 (openai_gsm8k, median, n=1/1) | -10.93% | 37850.7 | 41988.2 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-3 @ ar=2 (openai_gsm8k, median, n=1/1) | 15.33% | 202.675 | 171.613 |
| laser-6-3 @ ar=4 (openai_gsm8k, median, n=1/1) | 10.43% | 262.449 | 235.074 |
| laser-6-3 @ ar=8 (openai_gsm8k, median, n=1/1) | 0.06% | 260.981 | 260.834 |
| laser-6-3 @ ar=6 (openai_gsm8k, median, n=1/1) | -5.84% | 205.199 | 217.179 |
| laser-6-3 @ ar=10 (openai_gsm8k, median, n=1/1) | -8.30% | 276.304 | 299.244 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-selected-final-20260618/summaries/mixtral_dpep2-deepep-ht-load-c256-paper_laser_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5003 | 0.00% |
| arc_easy | topk | 0.5004 | 0.00% |
| gsm8k | topk | 0.5001 | 0.00% |
| humaneval | topk | 0.5005 | 0.00% |
| mmlu | topk | 0.5006 | 0.00% |
