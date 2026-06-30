# LASER Win Summary

Serving CSV: `experiments/new-results/load-only-pilot-20260618/summaries/mixtral_dpep2-deepep-ht-load-c256_laser_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-4 @ ar=8 (openai_gsm8k, median, n=1/1) | -1.17% | 1158.16 | 1144.64 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-4 @ ar=8 (openai_gsm8k, median, n=1/1) | -1.17% | 1667.87 | 1648.39 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-4 @ ar=8 (openai_gsm8k, median, n=1/1) | -1.40% | 107.722 | 109.235 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-4 @ ar=8 (openai_gsm8k, median, n=1/1) | -1.44% | 27691.9 | 28089.7 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-4 @ ar=8 (openai_gsm8k, median, n=1/1) | -5.39% | 222.701 | 234.697 |

## Remote Fraction

Remote CSV: `experiments/new-results/load-only-pilot-20260618/summaries/mixtral_dpep2-deepep-ht-load-c256_laser_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5003 | 0.00% |
| arc_easy | topk | 0.5004 | 0.00% |
| gsm8k | topk | 0.5001 | 0.00% |
| humaneval | topk | 0.5005 | 0.00% |
| mmlu | topk | 0.5006 | 0.00% |
