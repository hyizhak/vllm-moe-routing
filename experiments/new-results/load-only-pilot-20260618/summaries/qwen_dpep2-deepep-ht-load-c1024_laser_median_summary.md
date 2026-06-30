# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-pilot-20260618/summaries/qwen_dpep2-deepep-ht-load-c1024_laser_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-12 @ ar=8 (openai_gsm8k, median, n=1/1) | -5.03% | 1307.9 | 1242.05 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-12 @ ar=8 (openai_gsm8k, median, n=1/1) | -5.03% | 1816.62 | 1725.16 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-12 @ ar=8 (openai_gsm8k, median, n=1/1) | -7.99% | 79.2942 | 85.6322 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-12 @ ar=8 (openai_gsm8k, median, n=1/1) | -7.98% | 20383.3 | 22009.8 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-12 @ ar=8 (openai_gsm8k, median, n=1/1) | -6.27% | 163.322 | 173.563 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-pilot-20260618/summaries/qwen_dpep2-deepep-ht-load-c1024_laser_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5000 | 0.00% |
| arc_easy | topk | 0.4997 | 0.00% |
| gsm8k | topk | 0.5000 | 0.00% |
| humaneval | topk | 0.4992 | 0.00% |
| mmlu | topk | 0.4974 | 0.00% |
