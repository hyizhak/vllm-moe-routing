# LASER Win Summary

Serving CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/deepseek-gsm8k/summaries/deepseek_dpep2-deepep-ht_comm-only_gsm8k_median_serving_wins.csv`

## laser-comm-only-32-22 (m=22), openai_gsm8k

Gain vs the vanilla baseline; positive is better in every column (median, n=3/3 baseline/LASER).

| arrival rate | out tput | total tput | TPOT | E2E | TTFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | +2.69% | +2.69% | +15.03% | +15.01% | +12.43% |
| 4 | +2.84% | +2.84% | +13.55% | +13.52% | +7.00% |
| 8 | +2.32% | +2.32% | +12.30% | +12.30% | +12.36% |
| 12 | +2.55% | +2.55% | +13.67% | +13.63% | +11.93% |
| 16 | +3.84% | +3.83% | +21.21% | +21.15% | +17.06% |
| 20 | +7.64% | +7.64% | +26.24% | +26.41% | +23.69% |

## Remote Fraction

Remote CSV: `/home/hyizhan/vllm-moe-routing/experiments/full-results/serving-20260811/deepseek-gsm8k/summaries/deepseek_dpep2-deepep-ht_comm-only_gsm8k_median_remote_fraction.csv`

| Dataset | Variant | Remote Fraction | Reduction vs Top-k |
| --- | --- | ---: | ---: |
| arc_challenge | topk | 0.5001 | 0.00% |
| arc_easy | topk | 0.4998 | 0.00% |
| gsm8k | topk | 0.4997 | 0.00% |
| humaneval | topk | 0.5002 | 0.00% |
| mmlu | topk | 0.5009 | 0.00% |
