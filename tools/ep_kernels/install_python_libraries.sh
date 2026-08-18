#!/usr/bin/env bash
set -ex

# usage: ./install_python_libraries.sh [workspace_dir] [mode]
#   mode: "install" (default) → install directly into current Python env
#         "wheel"              → build wheels into WORKSPACE/dist

WORKSPACE=${1:-$(pwd)/ep_kernels_workspace}
MODE=${2:-install}
mkdir -p "$WORKSPACE"

WHEEL_DIR="$WORKSPACE/dist"
mkdir -p "$WHEEL_DIR"

# NVSHMEM now comes from the `nvidia-nvshmem-cu13` wheel rather than a redist
# tarball: the 3.3.9 tarball this script used to fetch is only published as a
# `cuda12` archive, and DeepEP resolves NVSHMEM out of the Python environment
# (`find_pkgs.find_nvshmem_root`) when NVSHMEM_DIR is unset.
NVSHMEM_VER=3.3.24
# DeepEP >= EPv2 (post b306af0) needs the NCCL >= 2.28 device API; NCCL minor
# releases are ABI-compatible with torch's pinned 2.27, so overriding the pin
# is safe (torch just warns).
NCCL_VER=2.30.7
# Keep in step with requirements/cuda.txt so the vLLM tree and DeepEP agree.
TORCH_VER=2.9.0

# CUDA 13 is required, not just preferred. glibc 2.41 added the C23 `cospi`,
# `sinpi` and `rsqrt` declarations to <math.h> carrying `__THROW`, while every
# CUDA 12.x release (checked through 12.9 Update 1 / 12.9.86) declares the same
# names in crt/math_functions.h with no exception specifier. Any translation
# unit that pulls in <cmath> then dies with
#   bits/mathcalls.h: error: exception specification is incompatible with
#   that of previous function "cospi"
# NVIDIA fixed this only in CUDA 13, which guards the declarations behind
# __NV_GLIBC_PROVIDES_IEC_60559_FUNCS / __GLIBC_PREREQ(2,41).
#
# An inherited CUDA_HOME that points at CUDA 12 is deliberately overridden
# rather than honoured: it cannot build this at all, so preferring it would only
# reproduce the failure. Set EP_CUDA_HOME to force a specific toolkit.
cuda_major_of() {
    "$1/bin/nvcc" --version 2>/dev/null | grep -oE 'release [0-9]+' | cut -d' ' -f2
}

cuda_candidates=()
[ -n "$EP_CUDA_HOME" ] && cuda_candidates+=("$EP_CUDA_HOME")
[ -n "$CUDA_HOME" ] && cuda_candidates+=("$CUDA_HOME")
cuda_candidates+=(/usr/local/cuda-13.2 /usr/local/cuda)
for d in /usr/local/cuda-13.*; do
    [ -d "$d" ] && cuda_candidates+=("$d")
done

cuda_13_home=""
for d in "${cuda_candidates[@]}"; do
    [ -x "$d/bin/nvcc" ] || continue
    major=$(cuda_major_of "$d")
    if [ -n "$major" ] && [ "$major" -ge 13 ]; then
        cuda_13_home="$d"
        break
    fi
done

if [ -z "$cuda_13_home" ]; then
    glibc_ver=$(getconf GNU_LIBC_VERSION | cut -d' ' -f2)
    echo "No CUDA >= 13 toolkit found (tried: ${cuda_candidates[*]})." >&2
    echo "glibc $glibc_ver requires CUDA 13 here: glibc >= 2.41 declares the C23" >&2
    echo "cospi/sinpi/rsqrt with __THROW, and no CUDA 12.x release matches that" >&2
    echo "exception specifier, so every <cmath> translation unit fails to compile." >&2
    echo "Install CUDA 13 or point EP_CUDA_HOME at one." >&2
    exit 1
fi

if [ "$cuda_13_home" != "$CUDA_HOME" ]; then
    echo "Using CUDA 13 toolkit $cuda_13_home (CUDA_HOME was '${CUDA_HOME:-unset}')"
fi
CUDA_HOME="$cuda_13_home"
export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"

# Resolve the interpreter explicitly. Plain `python` does not exist on a bare
# Debian/Ubuntu host (only `python3`), and uv's `--system` target there is a
# PEP-668 externally managed interpreter that refuses installs outright, so
# require an activated virtualenv rather than failing deep inside the build.
if [ -z "$VIRTUAL_ENV" ]; then
    echo "No virtualenv active. Activate the project venv first, e.g.:" >&2
    echo "  source /path/to/.venv/bin/activate" >&2
    echo "(uv's --system target is PEP-668 externally managed on Debian/Ubuntu.)" >&2
    exit 1
fi
PY="$VIRTUAL_ENV/bin/python"

pushd "$WORKSPACE"

uv pip install cmake ninja

# Only touch torch when it is missing or still a CUDA 12 build — reinstalling a
# working torch would invalidate every extension already compiled against it.
torch_cuda=$("$PY" -c 'import torch; print(torch.version.cuda or "")' 2>/dev/null || true)
case "$torch_cuda" in
    13.*)
        echo "torch already built against CUDA ${torch_cuda}, leaving it alone"
        ;;
    *)
        echo "Installing torch ${TORCH_VER}+cu130 (found CUDA '${torch_cuda:-none}')"
        # nvidia-nvshmem-cu12 and -cu13 unpack into the same nvidia/nvshmem
        # directory, so drop the cu12 wheel before pulling the cu13 one in.
        uv pip uninstall nvidia-nvshmem-cu12 || true
        uv pip install \
            "torch==${TORCH_VER}+cu130" \
            "torchvision==0.24.0+cu130" \
            "torchaudio==${TORCH_VER}+cu130" \
            --index-url https://download.pytorch.org/whl/cu130
        ;;
esac

uv pip install "nvidia-nvshmem-cu13==${NVSHMEM_VER}" "nvidia-nccl-cu13==${NCCL_VER}"

# DeepEP's setup.py links -l:libnccl.so.2 without a matching -L, so expose the
# nccl wheel's lib dir to the linker explicitly.
NCCL_LIB_DIR=$("$PY" -c "import importlib.util; print(importlib.util.find_spec('nvidia.nccl').submodule_search_locations[0] + '/lib')")
export LIBRARY_PATH="$NCCL_LIB_DIR${LIBRARY_PATH:+:$LIBRARY_PATH}"

# NVSHMEM's device_host_transport/nvshmem_common_ibgda.h includes
# <infiniband/mlx5dv.h>, which ships in libibverbs-dev. Installing that package
# needs root, so when the header is absent stage the .deb into the workspace
# instead — `apt-get download` and `dpkg -x` both work unprivileged. The dev
# package carries only unversioned .so symlinks (the SONAMEs live in
# libibverbs1), so repoint them at the system libraries to keep them resolvable.
if [ ! -f /usr/include/infiniband/mlx5dv.h ]; then
    IBV_PREFIX="$WORKSPACE/ibverbs"
    if [ ! -f "$IBV_PREFIX/include/infiniband/mlx5dv.h" ]; then
        echo "libibverbs-dev headers missing; staging them into $IBV_PREFIX"
        rm -rf "$IBV_PREFIX" "$WORKSPACE/.ibverbs-deb"
        mkdir -p "$IBV_PREFIX" "$WORKSPACE/.ibverbs-deb"
        pushd "$WORKSPACE/.ibverbs-deb"
        apt-get download libibverbs-dev
        dpkg -x ./libibverbs-dev_*.deb ./root
        popd
        cp -a "$WORKSPACE/.ibverbs-deb/root/usr/include" "$IBV_PREFIX/"
        cp -a "$WORKSPACE/.ibverbs-deb/root/usr/lib/x86_64-linux-gnu" "$IBV_PREFIX/lib"
        rm -rf "$WORKSPACE/.ibverbs-deb"
        pushd "$IBV_PREFIX/lib"
        for so in *.so; do
            tgt=$(readlink "$so" || true)
            if [ -n "$tgt" ] && [ ! -e "$tgt" ] && [ -e "/usr/lib/x86_64-linux-gnu/$tgt" ]; then
                ln -sfn "/usr/lib/x86_64-linux-gnu/$tgt" "$so"
            fi
        done
        popd
    fi
    export CPATH="$IBV_PREFIX/include${CPATH:+:$CPATH}"
    export LIBRARY_PATH="$IBV_PREFIX/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi

is_git_dirty() {
    local dir=$1
    pushd "$dir" > /dev/null
    if [ -d ".git" ] && [ -n "$(git status --porcelain 2>/dev/null)" ]; then
        popd > /dev/null
        return 0
    else
        popd > /dev/null
        return 1
    fi
}

clone_repo() {
    local repo_url=$1
    local dir_name=$2
    local key_file=$3
    local commit_hash=$4
    if [ -d "$dir_name" ]; then
        if is_git_dirty "$dir_name"; then
            echo "$dir_name directory is dirty, skipping clone"
        elif [ ! -d "$dir_name/.git" ] || [ ! -f "$dir_name/$key_file" ]; then
            echo "$dir_name directory exists but clone appears incomplete, cleaning up and re-cloning"
            rm -rf "$dir_name"
            git clone "$repo_url"
            if [ -n "$commit_hash" ]; then
                cd "$dir_name"
                git checkout "$commit_hash"
                cd ..
            fi
        else
            echo "$dir_name directory exists and appears complete"
        fi
    else
        git clone "$repo_url"
        if [ -n "$commit_hash" ]; then
            cd "$dir_name"
            git checkout "$commit_hash"
            cd ..
        fi
    fi
}

deepep_cccl_patch() {
    # DeepEP hardcodes /usr/local/cuda/include/cccl, which can be a different
    # CUDA 13 toolkit than CUDA_HOME and would then shadow the matching cccl
    # headers. Idempotent.
    if grep -q "'/usr/local/cuda/include/cccl'" "setup.py"; then
        sed -i "s|'/usr/local/cuda/include/cccl'|f'{os.getenv(\"CUDA_HOME\", \"/usr/local/cuda\")}/include/cccl'|" "setup.py"
    fi
}

deepep_rocky8_patch() {
    # Rocky 8 glibc predates SYS_pidfd_open/SYS_pidfd_getfd (Linux 5.3/5.6);
    # the syscall numbers are ABI-stable on x86_64. Idempotent.
    local hpp=csrc/kernels/backend/symmetric.hpp
    if [ -f "$hpp" ] && grep -q "SYS_pidfd_open" "$hpp" \
        && ! grep -q "#define SYS_pidfd_open" "$hpp"; then
        sed -i '/#include "..\/..\/utils\/lazy_driver.hpp"/a\
\
#ifndef SYS_pidfd_open\
#define SYS_pidfd_open 434\
#endif\
#ifndef SYS_pidfd_getfd\
#define SYS_pidfd_getfd 438\
#endif' "$hpp"
    fi
}

do_build() {
    local repo=$1
    local name=$2
    local key=$3
    local commit=$4
    local extra_env=$5

    pushd "$WORKSPACE"
    clone_repo "$repo" "$name" "$key" "$commit"
    cd "$name"

    if [ "$name" == "DeepEP" ]; then
        deepep_cccl_patch
        deepep_rocky8_patch
    fi

    if [ "$MODE" = "install" ]; then
        echo "Installing $name into environment"
        eval "$extra_env" uv pip install --no-build-isolation -vvv .
    else
        echo "Building $name wheel into $WHEEL_DIR"
        eval "$extra_env" uv build --wheel --no-build-isolation -vvv --out-dir "$WHEEL_DIR" .
    fi
    popd
}

# build DeepEP
# 099d5f2 = main as of 2026-07-06 ("Merge some updates (#674)"): includes the
# EPv2 kernels and the LOW_LATENCY_COMBINE_RECV TMA fence fix (d4f41e4).
# Note: the DP+EP deepep_low_latency capture-time IMA once blamed on the
# previous pin (73b6ea4) was version-independent and ultimately traced to a
# vLLM bug (batched CUTLASS per-tensor scale pointers, fixed in
# fused_moe/cutlass_moe.py); the newer pin is kept for the EPv2 kernels and
# fence fix, not as an IMA remedy.
#
# NVSHMEM_DIR is deliberately left unset so DeepEP discovers the
# nvidia-nvshmem-cu13 wheel from the active environment.
do_build \
    "https://github.com/deepseek-ai/DeepEP" \
    "DeepEP" \
    "setup.py" \
    "099d5f2" \
    ""

if [ "$MODE" = "wheel" ]; then
    echo "All wheels written to $WHEEL_DIR"
    ls -l "$WHEEL_DIR"
fi
