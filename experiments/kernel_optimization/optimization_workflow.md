# Kernel Optimization Workflow

Active workflow files:

1. Rules: `experiments/kernel_optimization/notes/optimization_rules.md`
2. Perf log: `experiments/kernel_optimization/notes/perf_log.md`
3. Perf plots: `experiments/kernel_optimization/notes/plots/`
4. Experiment runner: `experiments/kernel_optimization/run.py`
5. Primary kernel target: `csrc/moe/laser_routing_kernels.cu`

Initialization order:

1. Read `experiments/kernel_optimization/notes/optimization_rules.md`.
2. Read `experiments/kernel_optimization/notes/perf_log.md`.
3. Continue the next optimization round from the most recent logged result.
