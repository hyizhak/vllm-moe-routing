# Kernel Optimization Initialization

## Environment (read first)

- **Run everything inside the CUDA 12.9 container**, via the wrapper:
  `/scratch/akira/vllm-cu129.sh <command>`. It mounts the repo + `/scratch`, runs as
  your uid, and activates the venv. Example:
  `/scratch/akira/vllm-cu129.sh python experiments/kernel_optimization/run.py --check-only --backends jit`
- **The host cannot build the kernel.** `run.py --backends jit` JIT-compiles
  `csrc/moe/laser_routing_kernels.cu` via `torch.utils.cpp_extension.load`, which needs
  nvcc + a host compiler. On this host (Ubuntu 26.04 / glibc 2.43 / gcc 15 / CUDA 13.3)
  that fails inside torch's headers (`need 'typename' … List_inl.h`), for any torch
  version. The container (CUDA 12.9 + gcc 13.3, torch 2.9+cu128) compiles it cleanly and
  matches the H200 baselines' "PyTorch CUDA runtime 12.8". Full writeup: `error.md`.
- Inside the container, `./.venv` → `/scratch/akira/venv-cu129`, so every
  `./.venv/bin/python …` command in `notes/perf_log.md` works verbatim.
- Do **NOT** run `uv pip install -e .` on the host to "set up" the environment — it fails
  the same way and wastes the session. Any full rebuild of the installed
  `vllm/_moe_C.abi3.so` (for `--backends installed`) is also done in the container.
- The container needs the `docker` group (configured for akira; active on a fresh login).

## Steps

1. Read `experiments/kernel_optimization/notes/optimization_rules.md`.
2. Read `experiments/kernel_optimization/notes/perf_log.md`.
3. Continue the next optimization round from the most recent logged result.
