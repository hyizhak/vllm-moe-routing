# LASER Win Summary

Serving CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-29087396/gsm8k/comm-only/summaries/deepseek_dpep4-deepep-ll_comm-only_median_serving_wins.csv`

## Best Output Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-12-8 @ ar=96 (openai_gsm8k, median, n=1/1) | 0.70% | 12831.2 | 12920.4 |
| laser-comm-only-12-9 @ ar=128 (openai_gsm8k, median, n=1/1) | 0.69% | 13154.5 | 13244.9 |
| laser-comm-only-12-9 @ ar=80 (openai_gsm8k, median, n=1/1) | 0.59% | 12481.1 | 12554.4 |
| laser-comm-only-12-8 @ ar=144 (openai_gsm8k, median, n=1/1) | 0.57% | 13257.1 | 13332.3 |
| laser-comm-only-12-8 @ ar=128 (openai_gsm8k, median, n=1/1) | 0.54% | 13154.5 | 13225.4 |

## Best Total Token Throughput Gain

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-12-8 @ ar=96 (openai_gsm8k, median, n=1/1) | 0.69% | 18170 | 18296.2 |
| laser-comm-only-12-9 @ ar=128 (openai_gsm8k, median, n=1/1) | 0.69% | 18628.9 | 18756.6 |
| laser-comm-only-12-9 @ ar=80 (openai_gsm8k, median, n=1/1) | 0.59% | 17675.3 | 17780.2 |
| laser-comm-only-12-8 @ ar=144 (openai_gsm8k, median, n=1/1) | 0.57% | 18773 | 18879.9 |
| laser-comm-only-12-8 @ ar=128 (openai_gsm8k, median, n=1/1) | 0.54% | 18628.9 | 18728.9 |

## Best TPOT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-12-8 @ ar=96 (openai_gsm8k, median, n=1/1) | 0.71% | 99.4057 | 98.7043 |
| laser-comm-only-12-9 @ ar=96 (openai_gsm8k, median, n=1/1) | 0.69% | 99.4057 | 98.723 |
| laser-comm-only-12-9 @ ar=80 (openai_gsm8k, median, n=1/1) | 0.68% | 97.1229 | 96.4593 |
| laser-comm-only-12-9 @ ar=128 (openai_gsm8k, median, n=1/1) | 0.63% | 101.471 | 100.833 |
| laser-comm-only-12-9 @ ar=64 (openai_gsm8k, median, n=1/1) | 0.56% | 92.6151 | 92.0999 |

## Best E2E Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-12-9 @ ar=96 (openai_gsm8k, median, n=1/1) | 1.50% | 38648.9 | 38070.9 |
| laser-comm-only-12-9 @ ar=80 (openai_gsm8k, median, n=1/1) | 1.33% | 31354.2 | 30937.6 |
| laser-comm-only-12-7 @ ar=80 (openai_gsm8k, median, n=1/1) | 1.09% | 31354.2 | 31011.1 |
| laser-comm-only-12-8 @ ar=96 (openai_gsm8k, median, n=1/1) | 1.06% | 38648.9 | 38240.6 |
| laser-comm-only-12-8 @ ar=80 (openai_gsm8k, median, n=1/1) | 0.83% | 31354.2 | 31094.8 |

## Best TTFT Reduction

| Setting | Delta | Baseline | LASER |
| --- | ---: | ---: | ---: |
| laser-comm-only-12-9 @ ar=80 (openai_gsm8k, median, n=1/1) | 3.76% | 6587.87 | 6340.49 |
| laser-comm-only-12-7 @ ar=80 (openai_gsm8k, median, n=1/1) | 3.20% | 6587.87 | 6377.27 |
| laser-comm-only-12-9 @ ar=96 (openai_gsm8k, median, n=1/1) | 3.04% | 13300.5 | 12896.5 |
| laser-comm-only-12-8 @ ar=80 (openai_gsm8k, median, n=1/1) | 2.36% | 6587.87 | 6432.62 |
| laser-comm-only-12-8 @ ar=96 (openai_gsm8k, median, n=1/1) | 1.73% | 13300.5 | 13071 |

## Remote Fraction

Remote CSV: `/n/home09/hyizhan/vllm-moe-routing/experiments/new-results/laser-load-comm-29087396/gsm8k/comm-only/summaries/deepseek_dpep4-deepep-ll_comm-only_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5001 | 0.00% |
| arc_challenge | laser-comm-only-12-7 | 0.4861 | 2.81% |
| arc_challenge | laser-comm-only-12-8 | 0.4759 | 4.84% |
| arc_challenge | laser-comm-only-12-9 | 0.4692 | 6.19% |
| arc_easy | topk | 0.4998 | 0.00% |
| arc_easy | laser-comm-only-12-7 | 0.4861 | 2.74% |
| arc_easy | laser-comm-only-12-8 | 0.4766 | 4.63% |
| arc_easy | laser-comm-only-12-9 | 0.4703 | 5.89% |
| gsm8k | topk | 0.4997 | 0.00% |
| gsm8k | laser-comm-only-12-7 | 0.4851 | 2.92% |
| gsm8k | laser-comm-only-12-8 | 0.4736 | 5.24% |
| gsm8k | laser-comm-only-12-9 | 0.4664 | 6.66% |
| humaneval | topk | 0.4998 | 0.00% |
| humaneval | laser-comm-only-12-7 | 0.4781 | 4.35% |
| humaneval | laser-comm-only-12-8 | 0.4602 | 7.93% |
| humaneval | laser-comm-only-12-9 | 0.4433 | 11.30% |
| mmlu | topk | 0.5009 | 0.00% |
| mmlu | laser-comm-only-12-7 | 0.4870 | 2.78% |
| mmlu | laser-comm-only-12-8 | 0.4772 | 4.74% |
| mmlu | laser-comm-only-12-9 | 0.4696 | 6.24% |
