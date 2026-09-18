# Captured but never analysed: deepseek-humaneval, bs512, all m

Six cells (comm-only and post-balance-only at m10/16/22) captured on
2026-09-15 under the campaign's original wider scope, before it was narrowed
to gsm8k + largest m only. They hold complete Nsight traces but no analysis
outputs, so their traces were NOT deleted with the rest.

To turn them into results (~1.5 h with 6-way parallelism, CPU only, no GPU):

    cd ~/vllm-moe-routing/experiments
    # point the root here, then run the analysis-only pass
    python run_profiling.py --root ~/DATA/profiling-ll-unanalysed-traces \
      --only deepseek --datasets humaneval --batches 512 \
      --variants post-balance-only comm-only \
      --dp-size 4 --data-parallel-size-local 4 --analysis-workers 6 \
      --all2all-backend deepep_low_latency --post-balance-capacity-factor 1.1

Every analysed cell's results live in
`~/vllm-moe-routing/experiments/full-results/profiling-ll` instead; only
these traces stayed on /DATA, because home has a ~50 GB quota and these are
6.9 GB.

Otherwise delete this directory.
