# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-mselect-pilot-20260618/summaries/qwen_dpep2-deepep-ht-load-c256-mselect_laser_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-9 @ ar=8 (openai_gsm8k, median, n=1/1) | -4.26% | 1299.39 | 1244.03 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-9 @ ar=8 (openai_gsm8k, median, n=1/1) | -4.26% | 1804.8 | 1727.91 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-9 @ ar=8 (openai_gsm8k, median, n=1/1) | -5.99% | 80.1068 | 84.9042 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-9 @ ar=8 (openai_gsm8k, median, n=1/1) | -5.99% | 20589.1 | 21821.5 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-9 @ ar=8 (openai_gsm8k, median, n=1/1) | -5.60% | 161.896 | 170.962 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-mselect-pilot-20260618/summaries/qwen_dpep2-deepep-ht-load-c256-mselect_laser_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5000 | 0.00% |
| arc_easy | topk | 0.4997 | 0.00% |
| gsm8k | topk | 0.5000 | 0.00% |
| humaneval | topk | 0.4992 | 0.00% |
| mmlu | topk | 0.4974 | 0.00% |
