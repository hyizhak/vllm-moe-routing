# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/deepseek-gsm8k/summaries/deepseek_dpep2-deepep-ht_comm-only_gsm8k_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=20 (openai_gsm8k, median, n=3/3) | 7.64% | 3672.16 | 3952.55 |
| laser-comm-only-32-26 @ ar=20 (openai_gsm8k, median, n=3/3) | 7.56% | 3672.16 | 3949.66 |
| laser-comm-only-32-30 @ ar=20 (openai_gsm8k, median, n=3/3) | 7.48% | 3672.16 | 3946.69 |
| laser-comm-only-32-26 @ ar=16 (openai_gsm8k, median, n=3/3) | 3.84% | 3187.67 | 3310 |
| laser-comm-only-32-22 @ ar=16 (openai_gsm8k, median, n=3/3) | 3.84% | 3187.67 | 3309.96 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-22 @ ar=20 (openai_gsm8k, median, n=3/3) | 7.64% | 5202.62 | 5600.13 |
| laser-comm-only-32-26 @ ar=20 (openai_gsm8k, median, n=3/3) | 7.56% | 5202.62 | 5596.04 |
| laser-comm-only-32-30 @ ar=20 (openai_gsm8k, median, n=3/3) | 7.48% | 5202.62 | 5591.57 |
| laser-comm-only-32-26 @ ar=16 (openai_gsm8k, median, n=3/3) | 3.84% | 4516.39 | 4689.71 |
| laser-comm-only-32-22 @ ar=16 (openai_gsm8k, median, n=3/3) | 3.83% | 4516.39 | 4689.48 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-26 @ ar=20 (openai_gsm8k, median, n=3/3) | 26.81% | 114.888 | 84.0815 |
| laser-comm-only-32-22 @ ar=20 (openai_gsm8k, median, n=3/3) | 26.24% | 114.888 | 84.7448 |
| laser-comm-only-32-30 @ ar=20 (openai_gsm8k, median, n=3/3) | 26.23% | 114.888 | 84.7583 |
| laser-comm-only-32-26 @ ar=16 (openai_gsm8k, median, n=3/3) | 22.03% | 82.8007 | 64.5562 |
| laser-comm-only-32-22 @ ar=16 (openai_gsm8k, median, n=3/3) | 21.21% | 82.8007 | 65.2366 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-26 @ ar=20 (openai_gsm8k, median, n=3/3) | 26.90% | 29584.5 | 21627.2 |
| laser-comm-only-32-30 @ ar=20 (openai_gsm8k, median, n=3/3) | 26.49% | 29584.5 | 21747.3 |
| laser-comm-only-32-22 @ ar=20 (openai_gsm8k, median, n=3/3) | 26.41% | 29584.5 | 21772.4 |
| laser-comm-only-32-26 @ ar=16 (openai_gsm8k, median, n=3/3) | 21.93% | 21266 | 16602.1 |
| laser-comm-only-32-30 @ ar=16 (openai_gsm8k, median, n=3/3) | 21.15% | 21266 | 16768.6 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-32-26 @ ar=20 (openai_gsm8k, median, n=3/3) | 24.40% | 218.15 | 164.916 |
| laser-comm-only-32-30 @ ar=20 (openai_gsm8k, median, n=3/3) | 23.93% | 218.15 | 165.946 |
| laser-comm-only-32-22 @ ar=20 (openai_gsm8k, median, n=3/3) | 23.69% | 218.15 | 166.479 |
| laser-comm-only-32-22 @ ar=16 (openai_gsm8k, median, n=3/3) | 17.06% | 156.341 | 129.671 |
| laser-comm-only-32-26 @ ar=16 (openai_gsm8k, median, n=3/3) | 16.39% | 156.341 | 130.718 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/deepseek-gsm8k/summaries/deepseek_dpep2-deepep-ht_comm-only_gsm8k_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5001 | 0.00% |
| arc_easy | topk | 0.4998 | 0.00% |
| gsm8k | topk | 0.4997 | 0.00% |
| humaneval | topk | 0.5002 | 0.00% |
| mmlu | topk | 0.5009 | 0.00% |
