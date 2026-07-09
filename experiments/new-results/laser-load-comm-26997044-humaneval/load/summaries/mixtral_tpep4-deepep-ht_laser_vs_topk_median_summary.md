# LASER Win Summary

Serving CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-26997044/load/summaries/mixtral_tpep4-deepep-ht_laser_vs_topk_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-5 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 3.20% | 13976.9 | 14423.6 |
| laser-6-5 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 2.93% | 11786.7 | 12131.6 |
| laser-6-3 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 2.34% | 11786.7 | 12062.2 |
| laser-6-4 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 2.26% | 13976.9 | 14292.3 |
| laser-6-3 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 1.59% | 13976.9 | 14199 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-5 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 3.20% | 25308.9 | 26117.9 |
| laser-6-5 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 2.94% | 21338.9 | 21966 |
| laser-6-3 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 2.35% | 21338.9 | 21840.2 |
| laser-6-4 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 2.26% | 25308.9 | 25880.1 |
| laser-6-3 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 1.59% | 25308.9 | 25710.7 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-4 @ ar=32 (openai_openai_humaneval, median, n=1/1) | 3.59% | 13.6732 | 13.1818 |
| laser-6-5 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 3.05% | 35.3299 | 34.2535 |
| laser-6-5 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 2.87% | 41.111 | 39.9292 |
| laser-6-3 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 2.28% | 41.111 | 40.1731 |
| laser-6-4 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 2.21% | 35.3299 | 34.5504 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-5 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 5.46% | 25854.9 | 24442.5 |
| laser-6-5 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 4.93% | 39499.6 | 37554.2 |
| laser-6-3 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 4.22% | 25854.9 | 24763.7 |
| laser-6-4 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 3.78% | 39499.6 | 38006 |
| laser-6-4 @ ar=32 (openai_openai_humaneval, median, n=1/1) | 3.62% | 3529.96 | 3402.17 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-5 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 7.23% | 15371.6 | 14260.5 |
| laser-6-4 @ ar=32 (openai_openai_humaneval, median, n=1/1) | 5.73% | 43.297 | 40.8176 |
| laser-6-3 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 5.54% | 15371.6 | 14519.5 |
| laser-6-5 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 5.48% | 30490.5 | 28819.6 |
| laser-6-4 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 4.25% | 30490.5 | 29195.6 |

## Remote Fraction

Remote CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-26997044/load/summaries/mixtral_tpep4-deepep-ht_laser_vs_topk_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5003 | 0.00% |
| arc_easy | topk | 0.5004 | 0.00% |
| gsm8k | topk | 0.5001 | 0.00% |
| humaneval | topk | 0.5005 | 0.00% |
| mmlu | topk | 0.5006 | 0.00% |
