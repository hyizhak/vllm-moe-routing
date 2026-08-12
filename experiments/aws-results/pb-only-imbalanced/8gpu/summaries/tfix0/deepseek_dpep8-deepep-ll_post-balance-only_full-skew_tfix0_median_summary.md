# LASER Win Summary

Serving CSV: `experiments/aws-results/pb-only-imbalanced/8gpu/summaries/tfix0/deepseek_dpep8-deepep-ll_post-balance-only_full-skew_tfix0_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-12-9-tfix0 @ ar=16 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -6.04% | 1645.57 | 1546.14 |
| laser-pb-only-12-9-tfix0 @ ar=11 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -6.31% | 1467.07 | 1374.43 |
| laser-pb-only-12-9-tfix0 @ ar=4 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -6.52% | 861.292 | 805.104 |
| laser-pb-only-12-9-tfix0 @ ar=14 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -6.61% | 1597.45 | 1491.85 |
| laser-pb-only-12-9-tfix0 @ ar=8 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -6.87% | 1292.56 | 1203.7 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-12-9-tfix0 @ ar=16 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -6.04% | 3291.13 | 3092.29 |
| laser-pb-only-12-9-tfix0 @ ar=11 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -6.31% | 2934.14 | 2748.86 |
| laser-pb-only-12-9-tfix0 @ ar=4 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -6.52% | 1722.58 | 1610.21 |
| laser-pb-only-12-9-tfix0 @ ar=14 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -6.61% | 3194.91 | 2983.7 |
| laser-pb-only-12-9-tfix0 @ ar=8 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -6.87% | 2585.12 | 2407.39 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-12-9-tfix0 @ ar=16 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -7.03% | 389.546 | 416.921 |
| laser-pb-only-12-9-tfix0 @ ar=14 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -8.54% | 339.59 | 368.588 |
| laser-pb-only-12-9-tfix0 @ ar=11 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -12.70% | 256.537 | 289.107 |
| laser-pb-only-12-9-tfix0 @ ar=8 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -16.08% | 183.313 | 212.795 |
| laser-pb-only-12-9-tfix0 @ ar=4 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -51.41% | 58.8834 | 89.1577 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-12-9-tfix0 @ ar=16 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -6.76% | 100081 | 106842 |
| laser-pb-only-12-9-tfix0 @ ar=14 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -8.53% | 87216.4 | 94655.5 |
| laser-pb-only-12-9-tfix0 @ ar=11 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -12.44% | 65937.7 | 74143.2 |
| laser-pb-only-12-9-tfix0 @ ar=8 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -15.76% | 47169.7 | 54605 |
| laser-pb-only-12-9-tfix0 @ ar=4 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -51.77% | 15182.6 | 23042.1 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-pb-only-12-9-tfix0 @ ar=14 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 12.77% | 642.599 | 560.512 |
| laser-pb-only-12-9-tfix0 @ ar=16 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 10.66% | 713.28 | 637.221 |
| laser-pb-only-12-9-tfix0 @ ar=11 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | 4.27% | 487.036 | 466.261 |
| laser-pb-only-12-9-tfix0 @ ar=8 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -4.98% | 350.052 | 367.483 |
| laser-pb-only-12-9-tfix0 @ ar=4 (imbalanced-random_imb1.0_both_hot16756, median, n=1/1) | -58.96% | 133.614 | 212.4 |
