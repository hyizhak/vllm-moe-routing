# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-pilot-20260618/summaries/qwen_dpep2-deepep-ht-load-c256_laser_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-12 @ ar=8 (openai_gsm8k, median, n=1/1) | -3.55% | 1308.25 | 1261.84 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-12 @ ar=8 (openai_gsm8k, median, n=1/1) | -3.55% | 1817.11 | 1752.66 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-12 @ ar=8 (openai_gsm8k, median, n=1/1) | -8.00% | 77.7735 | 83.9979 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-12 @ ar=8 (openai_gsm8k, median, n=1/1) | -7.98% | 19994.5 | 21590.5 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-12 @ ar=8 (openai_gsm8k, median, n=1/1) | -5.46% | 162.221 | 171.076 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-pilot-20260618/summaries/qwen_dpep2-deepep-ht-load-c256_laser_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5000 | 0.00% |
| arc_easy | topk | 0.4997 | 0.00% |
| gsm8k | topk | 0.5000 | 0.00% |
| humaneval | topk | 0.4992 | 0.00% |
| mmlu | topk | 0.4974 | 0.00% |
