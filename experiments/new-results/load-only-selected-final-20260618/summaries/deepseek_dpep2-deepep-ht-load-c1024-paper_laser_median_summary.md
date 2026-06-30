# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-selected-final-20260618/summaries/deepseek_dpep2-deepep-ht-load-c1024-paper_laser_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-8 @ ar=2 (openai_gsm8k, median, n=1/1) | 0.89% | 439.563 | 443.48 |
| laser-12-8 @ ar=4 (openai_gsm8k, median, n=1/1) | 0.80% | 911.519 | 918.799 |
| laser-12-8 @ ar=8 (openai_gsm8k, median, n=1/1) | 0.67% | 1806.84 | 1818.87 |
| laser-12-8 @ ar=12 (openai_gsm8k, median, n=1/1) | 0.66% | 2606.74 | 2623.99 |
| laser-12-8 @ ar=16 (openai_gsm8k, median, n=1/1) | 0.39% | 3452.48 | 3466.04 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-8 @ ar=2 (openai_gsm8k, median, n=1/1) | 0.89% | 622.833 | 628.382 |
| laser-12-8 @ ar=4 (openai_gsm8k, median, n=1/1) | 0.80% | 1291.45 | 1301.76 |
| laser-12-8 @ ar=8 (openai_gsm8k, median, n=1/1) | 0.67% | 2560.61 | 2577.71 |
| laser-12-8 @ ar=12 (openai_gsm8k, median, n=1/1) | 0.66% | 3692.68 | 3717.1 |
| laser-12-8 @ ar=16 (openai_gsm8k, median, n=1/1) | 0.42% | 4889.69 | 4910.06 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-8 @ ar=2 (openai_gsm8k, median, n=1/1) | 10.03% | 47.9782 | 43.1679 |
| laser-12-8 @ ar=4 (openai_gsm8k, median, n=1/1) | 8.71% | 49.0639 | 44.79 |
| laser-12-8 @ ar=8 (openai_gsm8k, median, n=1/1) | 7.25% | 52.7393 | 48.9171 |
| laser-12-8 @ ar=12 (openai_gsm8k, median, n=1/1) | 0.97% | 61.5828 | 60.9859 |
| laser-12-8 @ ar=24 (openai_gsm8k, median, n=1/1) | -0.90% | 141.406 | 142.679 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-8 @ ar=2 (openai_gsm8k, median, n=1/1) | 9.96% | 12318.1 | 11090.8 |
| laser-12-8 @ ar=4 (openai_gsm8k, median, n=1/1) | 8.70% | 12602.1 | 11506.3 |
| laser-12-8 @ ar=8 (openai_gsm8k, median, n=1/1) | 7.24% | 13556.4 | 12574.6 |
| laser-12-8 @ ar=12 (openai_gsm8k, median, n=1/1) | 0.98% | 15831.8 | 15676.9 |
| laser-12-8 @ ar=24 (openai_gsm8k, median, n=1/1) | -0.90% | 36326.7 | 36653.5 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-12-8 @ ar=4 (openai_gsm8k, median, n=1/1) | 6.58% | 90.8513 | 84.8743 |
| laser-12-8 @ ar=8 (openai_gsm8k, median, n=1/1) | 6.56% | 107.861 | 100.785 |
| laser-12-8 @ ar=12 (openai_gsm8k, median, n=1/1) | 2.10% | 128.149 | 125.452 |
| laser-12-8 @ ar=2 (openai_gsm8k, median, n=1/1) | 0.77% | 83.6131 | 82.9664 |
| laser-12-8 @ ar=24 (openai_gsm8k, median, n=1/1) | -0.82% | 268.329 | 270.52 |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/new-results/load-only-selected-final-20260618/summaries/deepseek_dpep2-deepep-ht-load-c1024-paper_laser_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5001 | 0.00% |
| arc_easy | topk | 0.4998 | 0.00% |
| gsm8k | topk | 0.4996 | 0.00% |
| humaneval | topk | 0.4998 | 0.00% |
| mmlu | topk | 0.5009 | 0.00% |
