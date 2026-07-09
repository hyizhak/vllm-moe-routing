# LASER Win Summary

Serving CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-26997044/load/summaries/deepseek_tpep4-deepep-ht_laser_vs_topk_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-8 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 1.44% | 13269.3 | 13460 |
| laser-12-7 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 0.83% | 16154.7 | 16288.4 |
| laser-12-7 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 0.48% | 12988.3 | 13050.8 |
| laser-12-9 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 0.38% | 13269.3 | 13320.3 |
| laser-12-9 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 0.20% | 11021.1 | 11043.2 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-8 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 1.43% | 23575.2 | 23913.1 |
| laser-12-7 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 0.83% | 28705.7 | 28943.3 |
| laser-12-7 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 0.48% | 23079.4 | 23191 |
| laser-12-9 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 0.38% | 23575.2 | 23665.7 |
| laser-12-9 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 0.20% | 19579.1 | 19618.4 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-9 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 3.30% | 20.2865 | 19.6168 |
| laser-12-8 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 1.52% | 36.3477 | 35.7969 |
| laser-12-7 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 0.86% | 30.5488 | 30.2856 |
| laser-12-7 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 0.56% | 35.5871 | 35.3877 |
| laser-12-9 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 0.38% | 36.3477 | 36.2103 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-8 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 3.69% | 20048.2 | 19307.8 |
| laser-12-9 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 3.07% | 5242.25 | 5081.43 |
| laser-12-7 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 1.44% | 30546.5 | 30107.4 |
| laser-12-7 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 1.04% | 12110.9 | 11984.5 |
| laser-12-9 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 0.84% | 20048.2 | 19879.2 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-8 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 5.57% | 10779.6 | 10179.6 |
| laser-12-7 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 2.49% | 3036.22 | 2960.63 |
| laser-12-7 @ ar=128 (openai_openai_humaneval, median, n=1/1) | 1.63% | 22756.5 | 22384.6 |
| laser-12-9 @ ar=80 (openai_openai_humaneval, median, n=1/1) | 1.24% | 10779.6 | 10645.6 |
| laser-12-8 @ ar=16 (openai_openai_humaneval, median, n=1/1) | 1.05% | 20.872 | 20.6531 |

## Remote Fraction

Remote CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-26997044/load/summaries/deepseek_tpep4-deepep-ht_laser_vs_topk_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5001 | 0.00% |
| arc_easy | topk | 0.4998 | 0.00% |
| gsm8k | topk | 0.4996 | 0.00% |
| humaneval | topk | 0.4998 | 0.00% |
| mmlu | topk | 0.5009 | 0.00% |
