# LASER Win Summary

Serving CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-26997044/load/summaries/qwen_tpep4-deepep-ht_laser_vs_topk_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-9 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 1.39% | 9157.96 | 9285.35 |
| laser-16-10 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 0.98% | 9157.96 | 9247.5 |
| laser-16-12 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 0.87% | 9157.96 | 9237.83 |
| laser-16-14 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 0.81% | 9157.96 | 9232.53 |
| laser-16-12 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 0.73% | 9699.54 | 9770.47 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-9 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 1.39% | 15567 | 15783.9 |
| laser-16-10 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 0.98% | 15567 | 15719.2 |
| laser-16-12 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 0.88% | 15567 | 15703.3 |
| laser-16-14 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 0.82% | 15567 | 15694.1 |
| laser-16-12 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 0.73% | 16488.1 | 16608.7 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-10 @ ar=16 (openai_openai_humaneval, median, n=1/1) | 1.87% | 11.0087 | 10.8023 |
| laser-16-11 @ ar=16 (openai_openai_humaneval, median, n=1/1) | 1.81% | 11.0087 | 10.8092 |
| laser-16-12 @ ar=16 (openai_openai_humaneval, median, n=1/1) | 1.79% | 11.0087 | 10.812 |
| laser-16-9 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 1.57% | 49.9021 | 49.1165 |
| laser-16-9 @ ar=16 (openai_openai_humaneval, median, n=1/1) | 1.57% | 11.0087 | 10.836 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-9 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 3.48% | 17580 | 16968.2 |
| laser-16-10 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 2.80% | 17580 | 17087.6 |
| laser-16-12 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 2.55% | 17580 | 17132.4 |
| laser-16-14 @ ar=48 (openai_openai_humaneval, median, n=1/1) | 2.49% | 17580 | 17142.7 |
| laser-16-12 @ ar=64 (openai_openai_humaneval, median, n=1/1) | 2.43% | 26501.6 | 25856.8 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-11 @ ar=16 (openai_openai_humaneval, median, n=1/1) | 26.37% | 39.3049 | 28.9399 |
| laser-16-12 @ ar=16 (openai_openai_humaneval, median, n=1/1) | 25.46% | 39.3049 | 29.296 |
| laser-16-10 @ ar=16 (openai_openai_humaneval, median, n=1/1) | 25.29% | 39.3049 | 29.3643 |
| laser-16-13 @ ar=16 (openai_openai_humaneval, median, n=1/1) | 24.02% | 39.3049 | 29.8639 |
| laser-16-14 @ ar=16 (openai_openai_humaneval, median, n=1/1) | 22.97% | 39.3049 | 30.2775 |

## Remote Fraction

Remote CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-26997044/load/summaries/qwen_tpep4-deepep-ht_laser_vs_topk_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5000 | 0.00% |
| arc_easy | topk | 0.4997 | 0.00% |
| gsm8k | topk | 0.5000 | 0.00% |
| humaneval | topk | 0.4992 | 0.00% |
| mmlu | topk | 0.4974 | 0.00% |
