# LASER Win Summary

Serving CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-26998008/load/summaries/qwen_tpep4-deepep-ht_laser_vs_topk_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-12 @ ar=64 (openai_gsm8k, median, n=1/1) | 3.24% | 11918 | 12304 |
| laser-16-13 @ ar=64 (openai_gsm8k, median, n=1/1) | 1.52% | 11918 | 12098.7 |
| laser-16-14 @ ar=64 (openai_gsm8k, median, n=1/1) | 1.32% | 11918 | 12075.8 |
| laser-16-10 @ ar=64 (openai_gsm8k, median, n=1/1) | 1.25% | 11918 | 12067.5 |
| laser-16-11 @ ar=128 (openai_gsm8k, median, n=1/1) | 1.09% | 14133.2 | 14287 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-12 @ ar=64 (openai_gsm8k, median, n=1/1) | 3.24% | 16539.6 | 17074.9 |
| laser-16-13 @ ar=64 (openai_gsm8k, median, n=1/1) | 1.52% | 16539.6 | 16790.4 |
| laser-16-14 @ ar=64 (openai_gsm8k, median, n=1/1) | 1.33% | 16539.6 | 16759 |
| laser-16-10 @ ar=64 (openai_gsm8k, median, n=1/1) | 1.26% | 16539.6 | 16747.4 |
| laser-16-11 @ ar=128 (openai_gsm8k, median, n=1/1) | 1.09% | 19612.8 | 19826.7 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-12 @ ar=64 (openai_gsm8k, median, n=1/1) | 3.07% | 38.6958 | 37.5097 |
| laser-16-11 @ ar=128 (openai_gsm8k, median, n=1/1) | 2.22% | 35.1168 | 34.3377 |
| laser-16-13 @ ar=64 (openai_gsm8k, median, n=1/1) | 1.42% | 38.6958 | 38.1476 |
| laser-16-10 @ ar=64 (openai_gsm8k, median, n=1/1) | 1.25% | 38.6958 | 38.2126 |
| laser-16-14 @ ar=64 (openai_gsm8k, median, n=1/1) | 1.24% | 38.6958 | 38.2149 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-12 @ ar=64 (openai_gsm8k, median, n=1/1) | 7.94% | 15315.9 | 14099.2 |
| laser-16-13 @ ar=64 (openai_gsm8k, median, n=1/1) | 4.09% | 15315.9 | 14689.9 |
| laser-16-10 @ ar=64 (openai_gsm8k, median, n=1/1) | 3.91% | 15315.9 | 14716.6 |
| laser-16-14 @ ar=64 (openai_gsm8k, median, n=1/1) | 3.90% | 15315.9 | 14719.1 |
| laser-16-11 @ ar=128 (openai_gsm8k, median, n=1/1) | 2.64% | 39855.3 | 38802.3 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-16-12 @ ar=64 (openai_gsm8k, median, n=1/1) | 16.78% | 5448.47 | 4534.24 |
| laser-16-13 @ ar=64 (openai_gsm8k, median, n=1/1) | 8.92% | 5448.47 | 4962.31 |
| laser-16-10 @ ar=64 (openai_gsm8k, median, n=1/1) | 8.74% | 5448.47 | 4972.4 |
| laser-16-14 @ ar=64 (openai_gsm8k, median, n=1/1) | 8.70% | 5448.47 | 4974.35 |
| laser-16-9 @ ar=64 (openai_gsm8k, median, n=1/1) | 5.47% | 5448.47 | 5150.52 |

## Remote Fraction

Remote CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-26998008/load/summaries/qwen_tpep4-deepep-ht_laser_vs_topk_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5000 | 0.00% |
| arc_easy | topk | 0.4997 | 0.00% |
| gsm8k | topk | 0.5000 | 0.00% |
| humaneval | topk | 0.4992 | 0.00% |
| mmlu | topk | 0.4974 | 0.00% |
