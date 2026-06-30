# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-pilot-20260618/summaries/deepseek_dpep2-deepep-ht-load-c1024_laser_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-8 @ ar=16 (openai_gsm8k, median, n=1/1) | 1.30% | 2777.52 | 2813.5 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-8 @ ar=16 (openai_gsm8k, median, n=1/1) | 1.30% | 3935.95 | 3986.94 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-8 @ ar=16 (openai_gsm8k, median, n=1/1) | 1.66% | 69.0189 | 67.8722 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-8 @ ar=16 (openai_gsm8k, median, n=1/1) | 1.65% | 17742.5 | 17450.3 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-8 @ ar=16 (openai_gsm8k, median, n=1/1) | -0.09% | 142.722 | 142.849 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-pilot-20260618/summaries/deepseek_dpep2-deepep-ht-load-c1024_laser_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5001 | 0.00% |
| arc_easy | topk | 0.4998 | 0.00% |
| gsm8k | topk | 0.4996 | 0.00% |
| humaneval | topk | 0.4998 | 0.00% |
| mmlu | topk | 0.5009 | 0.00% |
