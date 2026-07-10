#!/usr/bin/env bash
set -ex

# usage: ./build.sh [workspace_dir] [mode]
#   mode: "install" (default) → install directly into current Python env
#         "wheel"              → build wheels into WORKSPACE/dist

WORKSPACE=${1:-$(pwd)/ep_kernels_workspace}
MODE=${2:-install}
mkdir -p "$WORKSPACE"

WHEEL_DIR="$WORKSPACE/dist"
mkdir -p "$WHEEL_DIR"
NVSHMEM_VER=3.3.9

pushd "$WORKSPACE"

CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}

# install dependencies if not installed
# DeepEP >= EPv2 (post b306af0) needs the NCCL >= 2.28 device API; NCCL minor
# releases are ABI-compatible with torch's pinned 2.27, so overriding the pin
# is safe (torch just warns).
if [ -z "$VIRTUAL_ENV" ]; then
  uv pip install --system cmake torch ninja
  uv pip install --system nvidia-nccl-cu12==2.30.7
else
  uv pip install cmake torch ninja
  uv pip install nvidia-nccl-cu12==2.30.7
fi

# DeepEP's setup.py links -l:libnccl.so.2 without a matching -L, so expose the
# nccl wheel's lib dir to the linker explicitly.
NCCL_LIB_DIR=$(python -c "import importlib.util; print(importlib.util.find_spec('nvidia.nccl').submodule_search_locations[0] + '/lib')")
export LIBRARY_PATH="$NCCL_LIB_DIR${LIBRARY_PATH:+:$LIBRARY_PATH}"

# fetch nvshmem
ARCH=$(uname -m)
case "${ARCH,,}" in
  x86_64|amd64)
    NVSHMEM_SUBDIR="linux-x86_64"
    NVSHMEM_FILE="libnvshmem-linux-x86_64-${NVSHMEM_VER}_cuda12-archive.tar.xz"
    ;;
  aarch64|arm64)
    NVSHMEM_SUBDIR="linux-sbsa"
    NVSHMEM_FILE="libnvshmem-linux-sbsa-${NVSHMEM_VER}_cuda12-archive.tar.xz"
    ;;
  *)
    echo "Unsupported architecture: ${ARCH}" >&2
    exit 1
    ;;
esac

NVSHMEM_URL="https://developer.download.nvidia.com/compute/nvshmem/redist/libnvshmem/${NVSHMEM_SUBDIR}/${NVSHMEM_FILE}"

pushd "$WORKSPACE"
echo "Downloading NVSHMEM ${NVSHMEM_VER} for ${NVSHMEM_SUBDIR} ..."
curl -fSL "${NVSHMEM_URL}" -o "${NVSHMEM_FILE}"
tar -xf "${NVSHMEM_FILE}"
rm -rf nvshmem
mv "${NVSHMEM_FILE%.tar.xz}" nvshmem
rm -f "${NVSHMEM_FILE}"
rm -rf nvshmem/lib/bin nvshmem/lib/share
popd

export CMAKE_PREFIX_PATH=$WORKSPACE/nvshmem/lib/cmake:$CMAKE_PREFIX_PATH

is_git_dirty() {
    local dir=$1
    pushd "$dir" > /dev/null
    if [ -d ".git" ] && [ -n "$(git status --porcelain 3>/dev/null)" ]; then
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

deepep_cuda13_patch() {
    cuda_version_major=$(${CUDA_HOME}/bin/nvcc --version | egrep -o "release [0-9]+" | cut -d ' ' -f 2)
    if [ ${cuda_version_major} -ge 13 ]; then
        sed -i "s|f'{nvshmem_dir}/include']|f'{nvshmem_dir}/include', '${CUDA_HOME}/include/cccl']|" "setup.py"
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
        deepep_cuda13_patch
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
do_build \
    "https://github.com/deepseek-ai/DeepEP" \
    "DeepEP" \
    "setup.py" \
    "099d5f2" \
    "export NVSHMEM_DIR=$WORKSPACE/nvshmem; "

if [ "$MODE" = "wheel" ]; then
    echo "All wheels written to $WHEEL_DIR"
    ls -l "$WHEEL_DIR"
fi
