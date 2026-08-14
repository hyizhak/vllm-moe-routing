# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/qwen-gsm8k/summaries/qwen_dpep2-deepep-ht_comm-only_gsm8k_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-30 @ ar=12 (openai_gsm8k, median, n=3/3) | 7.63% | 2091.54 | 2251.1 |
| laser-comm-only-32-30 @ ar=16 (openai_gsm8k, median, n=3/3) | 7.55% | 2576.36 | 2770.93 |
| laser-comm-only-32-22 @ ar=12 (openai_gsm8k, median, n=3/3) | 7.26% | 2091.54 | 2243.36 |
| laser-comm-only-32-26 @ ar=12 (openai_gsm8k, median, n=3/3) | 7.17% | 2091.54 | 2241.54 |
| laser-comm-only-32-22 @ ar=16 (openai_gsm8k, median, n=3/3) | 7.14% | 2576.36 | 2760.34 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-30 @ ar=12 (openai_gsm8k, median, n=3/3) | 7.63% | 2901.34 | 3122.68 |
| laser-comm-only-32-30 @ ar=16 (openai_gsm8k, median, n=3/3) | 7.55% | 3577.65 | 3847.83 |
| laser-comm-only-32-22 @ ar=12 (openai_gsm8k, median, n=3/3) | 7.26% | 2901.34 | 3111.94 |
| laser-comm-only-32-26 @ ar=12 (openai_gsm8k, median, n=3/3) | 7.17% | 2901.34 | 3109.42 |
| laser-comm-only-32-22 @ ar=16 (openai_gsm8k, median, n=3/3) | 7.13% | 3577.65 | 3832.89 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-30 @ ar=12 (openai_gsm8k, median, n=3/3) | 20.38% | 150.416 | 119.763 |
| laser-comm-only-32-26 @ ar=12 (openai_gsm8k, median, n=3/3) | 20.03% | 150.416 | 120.292 |
| laser-comm-only-32-22 @ ar=12 (openai_gsm8k, median, n=3/3) | 19.28% | 150.416 | 121.414 |
| laser-comm-only-32-30 @ ar=16 (openai_gsm8k, median, n=3/3) | 13.66% | 185.95 | 160.552 |
| laser-comm-only-32-22 @ ar=16 (openai_gsm8k, median, n=3/3) | 12.63% | 185.95 | 162.469 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-30 @ ar=12 (openai_gsm8k, median, n=3/3) | 20.32% | 38655.2 | 30798.9 |
| laser-comm-only-32-26 @ ar=12 (openai_gsm8k, median, n=3/3) | 20.19% | 38655.2 | 30851.1 |
| laser-comm-only-32-22 @ ar=12 (openai_gsm8k, median, n=3/3) | 19.21% | 38655.2 | 31229.9 |
| laser-comm-only-32-30 @ ar=16 (openai_gsm8k, median, n=3/3) | 13.83% | 47901.7 | 41275.2 |
| laser-comm-only-32-22 @ ar=16 (openai_gsm8k, median, n=3/3) | 12.89% | 47901.7 | 41728.9 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-26 @ ar=12 (openai_gsm8k, median, n=3/3) | 17.42% | 281.535 | 232.485 |
| laser-comm-only-32-22 @ ar=12 (openai_gsm8k, median, n=3/3) | 16.97% | 281.535 | 233.754 |
| laser-comm-only-32-30 @ ar=12 (openai_gsm8k, median, n=3/3) | 16.19% | 281.535 | 235.965 |
| laser-comm-only-32-30 @ ar=16 (openai_gsm8k, median, n=3/3) | 9.56% | 348.847 | 315.486 |
| laser-comm-only-32-30 @ ar=8 (openai_gsm8k, median, n=3/3) | 9.49% | 178.522 | 161.585 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/qwen-gsm8k/summaries/qwen_dpep2-deepep-ht_comm-only_gsm8k_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.4940 | 0.00% |
| arc_easy | topk | 0.4919 | 0.00% |
| gsm8k | topk | 0.4882 | 0.00% |
| humaneval | topk | 0.5077 | 0.00% |
| mmlu | topk | 0.4930 | 0.00% |
