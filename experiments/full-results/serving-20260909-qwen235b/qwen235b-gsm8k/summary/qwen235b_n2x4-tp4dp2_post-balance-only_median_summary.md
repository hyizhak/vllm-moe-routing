# LASER Win Summary

Serving CSV: `full-results/serving-20260909-qwen235b/qwen235b-gsm8k/summary/qwen235b_n2x4-tp4dp2_post-balance-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=13 (openai_gsm8k, median, n=1/1) | 4.19% | 1816.63 | 1892.71 |
| laser-pb-only-32-22 @ ar=9 (openai_gsm8k, median, n=1/1) | 3.45% | 1718.32 | 1777.52 |
| laser-pb-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | 0.00% | 1272.99 | 1273.03 |
| laser-pb-only-32-22 @ ar=4 (openai_gsm8k, median, n=1/1) | -0.43% | 879.843 | 876.072 |
| laser-pb-only-32-22 @ ar=1 (openai_gsm8k, median, n=1/1) | -0.59% | 231.609 | 230.253 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=13 (openai_gsm8k, median, n=1/1) | 4.19% | 2524.49 | 2630.19 |
| laser-pb-only-32-22 @ ar=9 (openai_gsm8k, median, n=1/1) | 3.45% | 2386.96 | 2469.2 |
| laser-pb-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | 0.00% | 1769.11 | 1769.15 |
| laser-pb-only-32-22 @ ar=4 (openai_gsm8k, median, n=1/1) | -0.43% | 1223.16 | 1217.91 |
| laser-pb-only-32-22 @ ar=1 (openai_gsm8k, median, n=1/1) | -0.59% | 322.265 | 320.378 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=9 (openai_gsm8k, median, n=1/1) | 4.96% | 377.602 | 358.864 |
| laser-pb-only-32-22 @ ar=13 (openai_gsm8k, median, n=1/1) | 4.65% | 382.393 | 364.626 |
| laser-pb-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | 1.93% | 256.334 | 251.394 |
| laser-pb-only-32-22 @ ar=4 (openai_gsm8k, median, n=1/1) | -1.65% | 192.403 | 195.57 |
| laser-pb-only-32-22 @ ar=2 (openai_gsm8k, median, n=1/1) | -5.87% | 138.259 | 146.379 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=13 (openai_gsm8k, median, n=1/1) | 7.54% | 172863 | 159832 |
| laser-pb-only-32-22 @ ar=9 (openai_gsm8k, median, n=1/1) | 6.46% | 100105 | 93642.2 |
| laser-pb-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | 1.92% | 65810.2 | 64543.4 |
| laser-pb-only-32-22 @ ar=4 (openai_gsm8k, median, n=1/1) | -1.69% | 49395 | 50229.8 |
| laser-pb-only-32-22 @ ar=2 (openai_gsm8k, median, n=1/1) | -5.76% | 35525.6 | 37570.6 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-32-22 @ ar=9 (openai_gsm8k, median, n=1/1) | 60.67% | 6264.69 | 2463.94 |
| laser-pb-only-32-22 @ ar=13 (openai_gsm8k, median, n=1/1) | 11.35% | 75331.7 | 66779.9 |
| laser-pb-only-32-22 @ ar=6 (openai_gsm8k, median, n=1/1) | 0.86% | 420.667 | 417.032 |
| laser-pb-only-32-22 @ ar=4 (openai_gsm8k, median, n=1/1) | 0.17% | 335.549 | 334.982 |
| laser-pb-only-32-22 @ ar=2 (openai_gsm8k, median, n=1/1) | -4.05% | 252.274 | 262.48 |
