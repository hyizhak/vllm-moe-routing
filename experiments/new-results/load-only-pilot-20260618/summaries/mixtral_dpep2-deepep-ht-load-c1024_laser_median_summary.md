# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-pilot-20260618/summaries/mixtral_dpep2-deepep-ht-load-c1024_laser_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-4 @ ar=8 (openai_gsm8k, median, n=1/1) | -2.62% | 1166.13 | 1135.63 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-4 @ ar=8 (openai_gsm8k, median, n=1/1) | -2.62% | 1679.34 | 1635.42 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-4 @ ar=8 (openai_gsm8k, median, n=1/1) | -4.01% | 105.431 | 109.658 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-4 @ ar=8 (openai_gsm8k, median, n=1/1) | -3.93% | 27113.6 | 28178.2 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-4 @ ar=8 (openai_gsm8k, median, n=1/1) | 5.80% | 228.729 | 215.455 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-pilot-20260618/summaries/mixtral_dpep2-deepep-ht-load-c1024_laser_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5003 | 0.00% |
| arc_easy | topk | 0.5004 | 0.00% |
| gsm8k | topk | 0.5001 | 0.00% |
| humaneval | topk | 0.5005 | 0.00% |
| mmlu | topk | 0.5006 | 0.00% |
