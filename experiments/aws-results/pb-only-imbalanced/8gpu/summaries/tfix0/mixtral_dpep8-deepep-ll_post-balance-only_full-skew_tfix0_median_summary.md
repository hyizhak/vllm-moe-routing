# LASER Win Summary

Serving CSV: `experiments/aws-results/pb-only-imbalanced/8gpu/summaries/tfix0/mixtral_dpep8-deepep-ll_post-balance-only_full-skew_tfix0_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-6-5-tfix0 @ ar=21 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 3.68% | 2906.49 | 3013.39 |
| laser-pb-only-6-5-tfix0 @ ar=16 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 2.91% | 2618.22 | 2694.36 |
| laser-pb-only-6-5-tfix0 @ ar=18 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 2.70% | 2760.35 | 2834.95 |
| laser-pb-only-6-5-tfix0 @ ar=14 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 1.80% | 2471.82 | 2516.39 |
| laser-pb-only-6-5-tfix0 @ ar=11 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 1.49% | 2164.51 | 2196.81 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-6-5-tfix0 @ ar=21 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 3.68% | 5812.99 | 6026.77 |
| laser-pb-only-6-5-tfix0 @ ar=16 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 2.91% | 5236.43 | 5388.73 |
| laser-pb-only-6-5-tfix0 @ ar=18 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 2.70% | 5520.69 | 5669.89 |
| laser-pb-only-6-5-tfix0 @ ar=14 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 1.80% | 4943.65 | 5032.78 |
| laser-pb-only-6-5-tfix0 @ ar=11 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 1.49% | 4329.02 | 4393.63 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-6-5-tfix0 @ ar=11 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 10.24% | 98.7904 | 88.6756 |
| laser-pb-only-6-5-tfix0 @ ar=16 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 9.20% | 177.284 | 160.972 |
| laser-pb-only-6-5-tfix0 @ ar=21 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 7.98% | 240.017 | 220.858 |
| laser-pb-only-6-5-tfix0 @ ar=18 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 7.43% | 202.127 | 187.118 |
| laser-pb-only-6-5-tfix0 @ ar=8 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 6.42% | 58.9284 | 55.1478 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-6-5-tfix0 @ ar=11 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 10.29% | 25356.3 | 22748 |
| laser-pb-only-6-5-tfix0 @ ar=16 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 9.02% | 45508.2 | 41402.3 |
| laser-pb-only-6-5-tfix0 @ ar=21 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 8.04% | 61673.6 | 56717.1 |
| laser-pb-only-6-5-tfix0 @ ar=18 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 7.26% | 51874.9 | 48108.3 |
| laser-pb-only-6-5-tfix0 @ ar=8 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 6.35% | 15147.2 | 14184.9 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-6-5-tfix0 @ ar=4 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 13.06% | 86.8251 | 75.4855 |
| laser-pb-only-6-5-tfix0 @ ar=11 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 12.56% | 192.1 | 167.97 |
| laser-pb-only-6-5-tfix0 @ ar=18 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 10.63% | 343.108 | 306.645 |
| laser-pb-only-6-5-tfix0 @ ar=16 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 10.18% | 299.534 | 269.043 |
| laser-pb-only-6-5-tfix0 @ ar=21 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 10.12% | 401.228 | 360.633 |
