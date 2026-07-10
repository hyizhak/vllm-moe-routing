# LASER Win Summary

Serving CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-26998008/load/summaries/mixtral_tpep4-deepep-ht_laser_vs_topk_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-4 @ ar=128 (openai_gsm8k, median, n=1/1) | 2.88% | 15755.6 | 16209.2 |
| laser-6-4 @ ar=80 (openai_gsm8k, median, n=1/1) | 2.76% | 14849.1 | 15258.6 |
| laser-6-5 @ ar=80 (openai_gsm8k, median, n=1/1) | 2.26% | 14849.1 | 15184.3 |
| laser-6-3 @ ar=80 (openai_gsm8k, median, n=1/1) | 2.22% | 14849.1 | 15179.2 |
| laser-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 1.99% | 15755.6 | 16069.7 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-4 @ ar=128 (openai_gsm8k, median, n=1/1) | 2.88% | 22659.3 | 23311.2 |
| laser-6-4 @ ar=80 (openai_gsm8k, median, n=1/1) | 2.76% | 21355.5 | 21944.7 |
| laser-6-5 @ ar=80 (openai_gsm8k, median, n=1/1) | 2.26% | 21355.5 | 21837.8 |
| laser-6-3 @ ar=80 (openai_gsm8k, median, n=1/1) | 2.22% | 21355.5 | 21830.2 |
| laser-6-3 @ ar=128 (openai_gsm8k, median, n=1/1) | 1.99% | 22659.3 | 23110.7 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-5 @ ar=64 (openai_gsm8k, median, n=1/1) | 8.60% | 30.3229 | 27.7166 |
| laser-6-5 @ ar=48 (openai_gsm8k, median, n=1/1) | 3.60% | 13.5001 | 13.0135 |
| laser-6-3 @ ar=48 (openai_gsm8k, median, n=1/1) | 3.03% | 13.5001 | 13.0916 |
| laser-6-3 @ ar=64 (openai_gsm8k, median, n=1/1) | 2.99% | 30.3229 | 29.4174 |
| laser-6-4 @ ar=80 (openai_gsm8k, median, n=1/1) | 2.91% | 31.9417 | 31.0123 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-5 @ ar=64 (openai_gsm8k, median, n=1/1) | 10.33% | 7984.26 | 7159.1 |
| laser-6-4 @ ar=80 (openai_gsm8k, median, n=1/1) | 7.72% | 14109.8 | 13019.9 |
| laser-6-5 @ ar=80 (openai_gsm8k, median, n=1/1) | 6.80% | 14109.8 | 13149.7 |
| laser-6-3 @ ar=80 (openai_gsm8k, median, n=1/1) | 6.60% | 14109.8 | 13179.2 |
| laser-6-4 @ ar=128 (openai_gsm8k, median, n=1/1) | 5.15% | 32600 | 30920.5 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-6-5 @ ar=64 (openai_gsm8k, median, n=1/1) | 63.73% | 251.912 | 91.3759 |
| laser-6-3 @ ar=64 (openai_gsm8k, median, n=1/1) | 60.25% | 251.912 | 100.129 |
| laser-6-5 @ ar=48 (openai_gsm8k, median, n=1/1) | 19.06% | 40.1797 | 32.5219 |
| laser-6-4 @ ar=48 (openai_gsm8k, median, n=1/1) | 18.62% | 40.1797 | 32.6982 |
| laser-6-3 @ ar=48 (openai_gsm8k, median, n=1/1) | 15.12% | 40.1797 | 34.1029 |

## Remote Fraction

Remote CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-26998008/load/summaries/mixtral_tpep4-deepep-ht_laser_vs_topk_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5003 | 0.00% |
| arc_easy | topk | 0.5004 | 0.00% |
| gsm8k | topk | 0.5001 | 0.00% |
| humaneval | topk | 0.5005 | 0.00% |
| mmlu | topk | 0.5006 | 0.00% |
