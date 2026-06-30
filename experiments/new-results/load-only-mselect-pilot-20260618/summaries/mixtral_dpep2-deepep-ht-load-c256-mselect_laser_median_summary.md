# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-mselect-pilot-20260618/summaries/mixtral_dpep2-deepep-ht-load-c256-mselect_laser_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-3 @ ar=8 (openai_gsm8k, median, n=1/1) | -0.74% | 1157.42 | 1148.82 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-3 @ ar=8 (openai_gsm8k, median, n=1/1) | -0.74% | 1666.8 | 1654.41 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-3 @ ar=8 (openai_gsm8k, median, n=1/1) | -1.02% | 107.432 | 108.523 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-3 @ ar=8 (openai_gsm8k, median, n=1/1) | -1.04% | 27625.9 | 27912.9 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-3 @ ar=8 (openai_gsm8k, median, n=1/1) | -3.81% | 230.671 | 239.45 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-mselect-pilot-20260618/summaries/mixtral_dpep2-deepep-ht-load-c256-mselect_laser_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5003 | 0.00% |
| arc_easy | topk | 0.5004 | 0.00% |
| gsm8k | topk | 0.5001 | 0.00% |
| humaneval | topk | 0.5005 | 0.00% |
| mmlu | topk | 0.5006 | 0.00% |
