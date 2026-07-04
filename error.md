# Build report: `uv pip install -e .` on vllm-moe-routing

**Status: RESOLVED.** vLLM builds and imports cleanly, with CUDA available on the
H200s, by building inside a CUDA 12.9 container that matches the repo author's
toolchain. See [Working solution](#working-solution).

## TL;DR

`uv pip install -e .` failed on the host with thousands of lines of C++ template
errors inside PyTorch's headers. The real problem was **not** in this repo: the host
machine is **Ubuntu 26.04 (glibc 2.43, gcc 15) with only CUDA 13.3 installed**, which
is *newer* than the toolchain this vLLM checkout targets (**CUDA 12.9 + gcc-13 +
glibc 2.39**, per the author). Every failure was a variant of "host component too new."
Forcing an older host gcc did not help (the trigger is the CUDA/nvcc version, not gcc
alone), and installing CUDA 12.9 locally cascaded into further glibc/OS conflicts. The
clean fix is to build **inside a container** whose OS matches the target toolchain.

---

## Environment

| Component | Host (broken) | Container (working) |
|---|---|---|
| OS | Ubuntu 26.04 | Ubuntu 24.04 |
| glibc | 2.43 | 2.39 |
| gcc (default) | 15.2.0 | 13.3.0 |
| CUDA toolkit | 13.3 only | 12.9.1 |
| torch (build/runtime) | 2.9.0 | 2.9.0+cu128 |
| GPUs / driver | 4× H200 / 610.43.02 | (same, passed through) |

- venv (host, original): `/scratch/akira/.venv` — unusable for this build (see Error 1).
- venv (working): `/scratch/akira/venv-cu129`, created and populated inside the container.

---

## Working solution

Everything runs through Docker as the host user (no `sudo`, no host toolchain changes).
`akira` was added to the `docker` group: `sudo usermod -aG docker akira` (takes effect
on next login; this session used `sg docker -c '…'`).

Artifacts (all under `/scratch/akira`, which is unquota'd — see Error 6):

- `docker/Dockerfile` — `FROM nvidia/cuda:12.9.1-devel-ubuntu24.04` + `curl`, `git`, `uv`.
- `build-in-container.sh` — creates the venv and runs `uv pip install -e .`.
- `vllm-cu129.sh` — wrapper to run any command in the container (build or run vLLM).

Build (one-time image build, then the editable install):

```bash
docker build -t vllm-cu129 /scratch/akira/docker
docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -e HOME=/scratch/akira/ctr-home \
  -v /home/akira/vllm-moe-routing:/workspace/vllm \
  -v /scratch/akira:/scratch/akira \
  -w /workspace/vllm \
  vllm-cu129 bash /scratch/akira/build-in-container.sh
```

Result:

```
Built vllm @ file:///workspace/vllm
vllm 0.1.dev11678+g95fb51afa
torch 2.9.0+cu128  cuda 12.8
cuda available: True
```

Develop / run afterward (repo is mounted, so host edits are live inside):

```bash
/scratch/akira/vllm-cu129.sh                 # interactive shell, venv activated
/scratch/akira/vllm-cu129.sh python -c 'import vllm; print(vllm.__version__)'
```

### Notes / non-obvious details

- The build compiles kernels with the container's **CUDA 12.9** toolkit while the
  installed torch wheel is **cu128**. This mismatch is expected and matches upstream
  vLLM's own build; torch ships its own 12.8 runtime libs and driver 610 is
  forward-compatible.
- Build targets `TORCH_CUDA_ARCH_LIST=9.0` (H200 = Hopper) to keep compile time down.
  Widen this if you ever need other GPU archs.
- Each editable build recompiles from scratch (~15–20 min) because uv builds in an
  isolated tree with no ccache. To speed up iteration, add a ccache dir on `/scratch`
  and export `CMAKE_C{,XX}_COMPILER_LAUNCHER=ccache` in the build script.

---

## Errors encountered, in order (each with root cause + fix)

### Error 1 — `need 'typename' before 'decltype(...)::difference_type'` in torch headers
Every `.cu` file failed identically inside `ATen/core/List_inl.h:201` (instantiated from
`function_schema.h:608`). The `uv` output only showed a Python traceback tail; the real
errors were ~27k lines up (capture with `uv pip install -e . > build.log 2>&1`).

- **Investigation:** The same construct compiles fine with standalone `g++-13`/`g++-15`;
  it only fails when compiled **through nvcc**. Pinning nvcc's host compiler to gcc
  **12.5, 13.4, and 15.2** all failed *identically* → the trigger is **nvcc/CUDA 13.3**,
  not the host gcc version. (gcc-15 also tags it `-Wtemplate-body`; 12/13 hit it at
  instantiation.) The author builds on **CUDA 12.9**, which is the real differentiator.
- **Root cause:** CUDA 13.3's nvcc is incompatible with torch 2.9.0's headers here.
- **Fix:** Build with CUDA 12.9 (via the container). Torch header errors disappear
  entirely.

### Error 2 — CUDA 12.9 runfile installer: `libxml2.so.2: cannot open shared object file`
Attempting a local (non-container) CUDA 12.9 install: the runfile's `cuda-installer`
binary needs `libxml2.so.2`, but Ubuntu 26.04 ships only `libxml2.so.16`, and apt has no
`libxml2` (old soname) package.
- **Workaround (to inspect payload):** `sh cuda_12.9.1_linux.run --noexec --keep --target DIR`
  extracts the toolkit without running the installer. (Ultimately abandoned — see Error 3.)

### Error 3 — CUDA 12.9 headers vs glibc 2.43: `exception specification is incompatible`
A trivial `.cu` failed on `cospi`/`sinpi`/`rsqrt` — glibc **2.43** declares these C23 math
functions (`noexcept(true)`), conflicting with CUDA 12.9's device-builtin declarations.
Guarded by `__GLIBC_USE (IEC_60559_FUNCS_EXT_C23)`, which is on whenever `_GNU_SOURCE`
is set (i.e. the whole build). Fixable only by patching toolkit headers.
- **Decision:** Patching NVIDIA's shipped headers is fragile/sketchy and signalled that
  forcing CUDA 12.9 onto a too-new OS was the wrong approach. **Abandoned the local
  install; pivoted to a container** whose glibc (2.39) matches CUDA 12.9. This also made
  Errors 2 & 3 moot.

### Error 4 — `fatal: detected dubious ownership in repository at '/workspace/vllm'`
The mounted repo is owned by `akira` but the first container ran as root; `setuptools_scm`'s
git version lookup aborted.
- **Fix:** Run the container as the host user (`--user 1082:1001`), which also makes all
  build outputs `akira`-owned. (`git config --global --add safe.directory '*'` is kept in
  the script as a harmless belt-and-suspenders.)

### Error 5 — `CMake Error: … .deps/cutlass-subbuild/CMakeCache.txt directory is different`
The repo's `.deps/` (FetchContent sources for cutlass, flash-attn, etc.) had been
populated by the **host** build; its `*-subbuild/CMakeCache.txt` bake in absolute host
build paths, which break in the container.
- **Fix:** `rm -rf .deps` so the container re-fetches with correct paths. (Once rebuilt
  in-container, `.deps` is stable and reused.)

### Error 6 — `error: … Disk quota exceeded` around compile file ~300/397
Compilation reached 303/397 (proving Error 1 was fixed) then failed writing temp files.
`akira` has a per-user quota on `/` (`/dev/nvme0n1p2`): **64 GB soft / 80 GB hard**, and
was at ~56 GB. As `--user 1082`, the container's `/tmp` (on the overlay, backed by host
`/`) counts against that quota. `/scratch` (`/dev/md0`, 27 TB) has no quota.
- **Fix:** `export TMPDIR=/scratch/akira/tmp` in the build. (Also freed ~40 GB by deleting
  redundant host caches `~/.cache/{uv,pip,ccache}` and the abandoned local-CUDA dirs.)

### Error 7 — `KeyError: getpwuid(): uid not found: 1082`
The compile fully succeeded (0 errors), then a `getpass.getuser()` call failed: uid 1082
has no `/etc/passwd` entry in the container.
- **Fix:** `export USER=akira LOGNAME=akira` — `getpass.getuser()` checks these env vars
  before falling back to `pwd.getpwuid()`.

---

## Host changes made during this investigation

- **Kept:** `akira` added to the `docker` group.
- **Reverted:** temporary `apt` installs of gcc-12/gcc-13 (removed; default gcc is still
  15.2.0). No CUDA toolkit or header on the host was modified.
- **Deleted (cleanup):** `~/.cache/{uv,pip,ccache}` (~40 GB, host-build leftovers) and
  `/scratch/akira/{cuda-dl,cuda-extract,cuda-12.9}` (~25 GB, abandoned local-install).
- Docker images pulled: `nvidia/cuda:12.9.1-{base,devel}-ubuntu24.04`, `vllm-cu129`
  (under `/var/lib/docker`, owned by root).
