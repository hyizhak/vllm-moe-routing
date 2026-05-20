# Kernel Optimization Rules

## Workspace Paths
- Active rules file: `experiments/kernel_optimization/notes/optimization_rules.md`
- Performance log: `experiments/kernel_optimization/notes/perf_log.md`
- Performance plots: `experiments/kernel_optimization/notes/plots/`
- Experiment runner: `experiments/kernel_optimization/run.py`
- Primary LASER kernel target: `csrc/moe/laser_routing_kernels.cu`

## Optimization Guidelines
1. **Make only one change at a time** - Do not modify multiple aspects simultaneously. This ensures that the cause of performance changes can be clearly identified.
2. **Record every modification** - Document both the changes made and the resulting performance impact in `experiments/kernel_optimization/notes/perf_log.md`.
3. **Plot performance trends** - Use charts to track how kernel performance evolves across optimization iterations and store them under `experiments/kernel_optimization/notes/plots/`.
4. **Restrict changes to files under `csrc/`** - Do not modify files such as `experiments/kernel_optimization/run.py` unless there is a confirmed bug in the evaluation code itself.
5. **Limit each optimization round to within 10 minutes.**
6. **Print performance results after each optimization round.**
7. **Correctness is mandatory** - After every change, run correctness tests first. Only proceed to performance testing if correctness is verified.
8. **Commit effective optimizations** - Each successful optimization round must be saved and committed.
9. **Search for new optimization strategies when necessary** - If no meaningful progress is achieved after three consecutive rounds, perform online research to identify new approaches. Especially pay attention to the hardware-specific information.

---

## At Each Initialization
1. Read this file (`experiments/kernel_optimization/notes/optimization_rules.md`).
2. Read the performance log (`experiments/kernel_optimization/notes/perf_log.md`).
3. Continue the next optimization round based on prior records.
