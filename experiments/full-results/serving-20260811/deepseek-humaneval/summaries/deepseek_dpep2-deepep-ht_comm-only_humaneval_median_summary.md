# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/deepseek-humaneval/summaries/deepseek_dpep2-deepep-ht_comm-only_humaneval_median_serving_wins.csv`

## laser-comm-only-32-22 (m=22), openai_openai_humaneval

Gain vs the vanilla baseline; positive is better in every column (median, n=3/3 baseline/LASER).

| arrival rate | out tput | total tput | TPOT | E2E | TTFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | +2.48% | +2.48% | +14.67% | +14.70% | +8.13% |
| 4 | +2.22% | +2.22% | +13.46% | +13.45% | +12.68% |
| 8 | +2.50% | +2.50% | +15.94% | +15.88% | +14.89% |
| 12 | +3.18% | +3.18% | +18.76% | +18.84% | +18.57% |
| 16 | +5.72% | +5.71% | +21.22% | +21.37% | +20.15% |
| 20 | +7.64% | +7.63% | +20.57% | +20.38% | +13.13% |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/deepseek-humaneval/summaries/deepseek_dpep2-deepep-ht_comm-only_humaneval_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5001 | 0.00% |
| arc_easy | topk | 0.4998 | 0.00% |
| gsm8k | topk | 0.4997 | 0.00% |
| humaneval | topk | 0.5002 | 0.00% |
| mmlu | topk | 0.5009 | 0.00% |
