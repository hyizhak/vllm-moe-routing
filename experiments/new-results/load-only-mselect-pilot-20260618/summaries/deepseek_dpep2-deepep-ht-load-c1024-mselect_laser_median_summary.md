# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-mselect-pilot-20260618/summaries/deepseek_dpep2-deepep-ht-load-c1024-mselect_laser_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-7 @ ar=16 (openai_gsm8k, median, n=1/1) | 1.11% | 2753.94 | 2784.46 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-7 @ ar=16 (openai_gsm8k, median, n=1/1) | 1.11% | 3902.53 | 3945.78 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-7 @ ar=16 (openai_gsm8k, median, n=1/1) | 0.94% | 70.379 | 69.7169 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-7 @ ar=16 (openai_gsm8k, median, n=1/1) | 0.96% | 18091.1 | 17917.4 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-7 @ ar=16 (openai_gsm8k, median, n=1/1) | 3.35% | 144.449 | 139.615 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-mselect-pilot-20260618/summaries/deepseek_dpep2-deepep-ht-load-c1024-mselect_laser_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5001 | 0.00% |
| arc_easy | topk | 0.4998 | 0.00% |
| gsm8k | topk | 0.4996 | 0.00% |
| humaneval | topk | 0.4998 | 0.00% |
| mmlu | topk | 0.5009 | 0.00% |
