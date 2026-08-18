# Expert parallel kernels

Large-scale cluster-level expert parallel, as described in the [DeepSeek-V3 Technical Report](http://arxiv.org/abs/2412.19437), is an efficient way to deploy sparse MoE models with many experts. However, such deployment requires many components beyond a normal Python package, including system package support and system driver support. It is impossible to bundle all these components into a Python package.

Here we break down the requirements in 2 steps:

1. Build and install the Python libraries (both [pplx-kernels](https://github.com/ppl-ai/pplx-kernels) and [DeepEP](https://github.com/deepseek-ai/DeepEP)), including necessary dependencies like NVSHMEM. This step does not require any privileged access. Any user can do this.
2. Configure NVIDIA driver to enable IBGDA. This step requires root access, and must be done on the host machine.

2 is necessary for multi-node deployment.

All scripts accept a positional argument as workspace path for staging the build, defaulting to `$(pwd)/ep_kernels_workspace`.

## Usage

`install_python_libraries.sh` installs into the active virtualenv, so activate
one first — uv's `--system` target on Debian/Ubuntu is a PEP-668 externally
managed interpreter that refuses installs.

```bash
source /path/to/.venv/bin/activate

# for hopper
TORCH_CUDA_ARCH_LIST="9.0" bash install_python_libraries.sh
# for datacenter blackwell
TORCH_CUDA_ARCH_LIST="10.0" bash install_python_libraries.sh
# for workstation/client blackwell
TORCH_CUDA_ARCH_LIST="12.0" bash install_python_libraries.sh
```

### Toolchain requirements

**CUDA 13 is required on glibc >= 2.41.** glibc 2.41 added the C23 `cospi`,
`sinpi` and `rsqrt` declarations to `<math.h>` carrying `__THROW`, and no CUDA
12.x release (checked through 12.9 Update 1 / 12.9.86) gives the same names a
matching exception specifier in `crt/math_functions.h`. Under CUDA 12 every
translation unit that includes `<cmath>` therefore fails with

```
bits/mathcalls.h: error: exception specification is incompatible with
  that of previous function "cospi"
```

NVIDIA fixed this only in CUDA 13, behind `__NV_GLIBC_PROVIDES_IEC_60559_FUNCS`.
The script picks a CUDA 13 toolkit automatically, preferring
`/usr/local/cuda-13.2`, and **overrides an inherited `CUDA_HOME` that points at
CUDA 12** rather than failing with the error above. Set `EP_CUDA_HOME` to force
a specific toolkit.

Because DeepEP is a torch extension, torch must be a CUDA 13 build too —
`torch.utils.cpp_extension` hard-errors on a CUDA major mismatch. The script
installs `torch==2.9.0+cu130` (plus matching torchvision/torchaudio) when the
installed torch is still CUDA 12. Note that vLLM's own `.so`s keep working
across a cu128 → cu130 switch: torch 2.9.0's libtorch ABI is identical between
the two, so no vLLM rebuild is needed.

NVSHMEM comes from the `nvidia-nvshmem-cu13` wheel rather than a redist tarball
— the tarball this script used to fetch is only published as a `cuda12`
archive, and DeepEP resolves NVSHMEM from the Python environment when
`NVSHMEM_DIR` is unset.

NVSHMEM's `nvshmem_common_ibgda.h` includes `<infiniband/mlx5dv.h>`, which ships
in `libibverbs-dev`. If that header is missing and you have no root access, the
script stages the `.deb` into `WORKSPACE/ibverbs` with `apt-get download` +
`dpkg -x` and puts it on `CPATH`/`LIBRARY_PATH`.

### Single-node runtime note

On a host with IB HCAs but without the IBGDA driver setting from
`configure_system_drivers.sh`, NVSHMEM fails to bring up the IBGDA transport and
the process dies during buffer creation. For single-node runs, force NVLink-only
transport:

```bash
export NVSHMEM_REMOTE_TRANSPORT=none
```

Additional step for multi-node deployment:

```bash
sudo bash configure_system_drivers.sh
sudo reboot # Reboot is required to load the new driver
```

## DeepEP high-throughput compatibility

DeepEP high-throughput normal kernels are most reliable on Hopper/datacenter
Blackwell NVLink systems. Upstream SM90-style high-throughput dispatch uses
768 threads and an 8 KiB TMA tile per warp, which requests 196608 bytes of
dynamic shared memory per block. RTX/workstation Blackwell devices can expose a
lower opt-in shared-memory limit.

For Blackwell builds (`TORCH_CUDA_ARCH_LIST="10.0"` or `"12.0"`), the local
DeepEP build keeps the original HT dispatch thread layout but uses a 4 KiB
per-warp dispatch TMA tile by default. Dispatch streams large hidden rows
through that tile in multiple chunks, which lowers the dynamic shared-memory
requirement to 98304 bytes without limiting hidden size to the tile size. The
defaults can be overridden with `DEEPEP_HT_DISPATCH_NUM_THREADS`,
`DEEPEP_HT_DISPATCH_NUM_THREADS_2`, `DEEPEP_HT_DISPATCH_NUM_THREADS_4`,
`DEEPEP_HT_DISPATCH_NUM_THREADS_8`, or
`DEEPEP_HT_DISPATCH_TMA_BYTES_PER_WARP` during the DeepEP build.

vLLM queries the installed DeepEP package at runtime and rejects
`--all2all-backend=deepep_high_throughput` early if the installed dispatch
kernel still requests more dynamic shared memory than the selected GPU allows,
instead of failing later inside DeepEP with
`cudaFuncSetAttribute(... MaxDynamicSharedMemorySize ...) == cudaSuccess`.
DeepEP's `DISABLE_SM90_FEATURES=1` build is intranode-only in upstream DeepEP
and disables internode and low-latency features, so do not use it for a shared
install that also needs `deepep_low_latency`.
