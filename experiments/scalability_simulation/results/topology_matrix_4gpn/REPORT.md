# LASER pb-only and comm-only across 4-GPU-per-node topologies

Assignments come from the production CUDA routing op (`torch.ops._moe_C.laser_routing`) driven offline; the EP-rank count enters the op as data, so these are the decisions the deployed router makes at each size. See `results/kernel_validation/REPORT.md` for the kernel-versus-replay accuracy check.

`I` is EP-rank load imbalance (max rank load / mean). `MV` is the max violation `(max - mean) / mean`. `Remote` is the fraction of (token, expert) assignments landing off the token's own rank; `Inter-node` is the fraction crossing a node boundary. `Mass` is selected router probability mass relative to native top-k.

## deepseek — prefill

| M | Topology | Ranks | Arm | I | MV | Remote | Inter-node | Rank fan-out | Node fan-out | Mass |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 22 | 4gpu-1node | 4 | topk | 1.158 | 0.158 | 0.751 | 0.000 | 3.34 | 1.00 | 100.00% |
| 22 | 4gpu-1node | 4 | pb-only | 1.094 | 0.094 | 0.751 | 0.000 | 3.34 | 1.00 | 99.65% |
| 22 | 4gpu-1node | 4 | comm-flat | 1.163 | 0.163 | 0.649 | 0.000 | 2.95 | 1.00 | 95.48% |
| 22 | 4gpu-2node | 8 | topk | 1.279 | 0.279 | 0.876 | 0.498 | 4.53 | 1.98 | 100.00% |
| 22 | 4gpu-2node | 8 | pb-only | 1.119 | 0.119 | 0.875 | 0.499 | 4.53 | 1.97 | 99.02% |
| 22 | 4gpu-2node | 8 | comm-flat | 1.291 | 0.291 | 0.822 | 0.468 | 4.08 | 1.92 | 96.64% |
| 22 | 4gpu-2node | 8 | comm-hier | 1.268 | 0.268 | 0.822 | 0.380 | 4.12 | 1.78 | 94.63% |
| 22 | 4gpu-4node | 16 | topk | 1.509 | 0.509 | 0.938 | 0.750 | 5.32 | 3.34 | 100.00% |
| 22 | 4gpu-4node | 16 | pb-only | 1.240 | 0.240 | 0.937 | 0.750 | 5.32 | 3.34 | 97.92% |
| 22 | 4gpu-4node | 16 | comm-flat | 1.529 | 0.529 | 0.911 | 0.729 | 4.97 | 3.22 | 97.88% |
| 22 | 4gpu-4node | 16 | comm-hier | 1.497 | 0.497 | 0.911 | 0.647 | 5.02 | 3.07 | 95.97% |
| 22 | 4gpu-8node | 32 | topk | 1.887 | 0.887 | 0.969 | 0.875 | 5.76 | 4.53 | 100.00% |
| 22 | 4gpu-8node | 32 | pb-only | 1.580 | 0.580 | 0.968 | 0.874 | 5.77 | 4.54 | 96.88% |
| 22 | 4gpu-8node | 32 | comm-flat | 1.917 | 0.917 | 0.955 | 0.862 | 5.59 | 4.43 | 98.88% |
| 22 | 4gpu-8node | 32 | comm-hier | 1.894 | 0.894 | 0.955 | 0.820 | 5.61 | 4.35 | 97.99% |

## deepseek — decode

| M | Topology | Ranks | Arm | I | MV | Remote | Inter-node | Rank fan-out | Node fan-out | Mass |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 22 | 4gpu-1node | 4 | topk | 1.334 | 0.334 | 0.748 | 0.000 | 3.37 | 1.00 | 100.00% |
| 22 | 4gpu-1node | 4 | pb-only | 1.247 | 0.247 | 0.748 | 0.000 | 3.38 | 1.00 | 99.25% |
| 22 | 4gpu-1node | 4 | comm-flat | 1.361 | 0.361 | 0.652 | 0.000 | 3.01 | 1.00 | 95.89% |
| 22 | 4gpu-2node | 8 | topk | 1.706 | 0.706 | 0.875 | 0.501 | 4.57 | 1.98 | 100.00% |
| 22 | 4gpu-2node | 8 | pb-only | 1.529 | 0.529 | 0.875 | 0.501 | 4.59 | 1.98 | 98.54% |
| 22 | 4gpu-2node | 8 | comm-flat | 1.718 | 0.718 | 0.825 | 0.475 | 4.15 | 1.93 | 96.91% |
| 22 | 4gpu-2node | 8 | comm-hier | 1.696 | 0.696 | 0.825 | 0.391 | 4.19 | 1.80 | 95.01% |
| 22 | 4gpu-4node | 16 | topk | 2.273 | 1.273 | 0.937 | 0.749 | 5.35 | 3.37 | 100.00% |
| 22 | 4gpu-4node | 16 | pb-only | 2.049 | 1.049 | 0.938 | 0.750 | 5.40 | 3.38 | 97.98% |
| 22 | 4gpu-4node | 16 | comm-flat | 2.318 | 1.318 | 0.912 | 0.729 | 5.02 | 3.26 | 98.02% |
| 22 | 4gpu-4node | 16 | comm-hier | 2.256 | 1.256 | 0.912 | 0.655 | 5.07 | 3.12 | 96.21% |
| 22 | 4gpu-8node | 32 | topk | 3.365 | 2.365 | 0.968 | 0.874 | 5.79 | 4.57 | 100.00% |
| 22 | 4gpu-8node | 32 | pb-only | 3.082 | 2.082 | 0.968 | 0.874 | 5.82 | 4.58 | 98.04% |
| 22 | 4gpu-8node | 32 | comm-flat | 3.426 | 2.426 | 0.955 | 0.862 | 5.62 | 4.46 | 98.92% |
| 22 | 4gpu-8node | 32 | comm-hier | 3.405 | 2.405 | 0.955 | 0.823 | 5.64 | 4.38 | 98.05% |

## Gains versus top-k

`Excess I removed` is the share of `I_topk - 1` that pb-only eliminates. `Remote cut` and `Inter-node cut` are relative reductions against the top-k baseline for the same launch set.

| Model | M | Topology | Phase | pb-only excess I removed | comm-flat remote cut | comm-hier remote cut | comm-flat inter-node cut | comm-hier inter-node cut |
|---|---:|---|---|---:|---:|---:|---:|---:|
| deepseek | 22 | 4gpu-1node | prefill | 40.6% | 13.6% | — | — | — |
| deepseek | 22 | 4gpu-1node | decode | 25.9% | 12.8% | — | — | — |
| deepseek | 22 | 4gpu-2node | prefill | 57.5% | 6.2% | 6.2% | 6.1% | 23.8% |
| deepseek | 22 | 4gpu-2node | decode | 25.1% | 5.7% | 5.7% | 5.2% | 21.8% |
| deepseek | 22 | 4gpu-4node | prefill | 52.8% | 2.9% | 2.9% | 2.8% | 13.6% |
| deepseek | 22 | 4gpu-4node | decode | 17.5% | 2.7% | 2.7% | 2.6% | 12.6% |
| deepseek | 22 | 4gpu-8node | prefill | 34.5% | 1.4% | 1.4% | 1.4% | 6.2% |
| deepseek | 22 | 4gpu-8node | decode | 12.0% | 1.4% | 1.4% | 1.4% | 5.8% |

## Scope

- Routing decisions only. Nothing here measures all-to-all latency; the gain a topology actually realises depends on its interconnect.
- Experts have one linear owner, so ranks beyond the expert count would be empty. DeepSeek (64 experts) and Qwen3-30B-A3B (128) both still fill 32 ranks.
- Token owner ranks are assigned round robin; a real scheduler's token-to-rank mapping is not modelled.
- Router logits come from vanilla inference, so LASER's changed expert outputs are not fed back into later layers.
