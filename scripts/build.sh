#!/usr/bin/env bash
# Build the humble-b70 stack from pinned fork commits.
# Produces: venv with vLLM (patched) and the kernels wheel (patched).
#
# Sources come from forks that carry the patches as commits, instead of
# applying patches/ onto upstream. The old apply step ran as
# `git apply ... 2>/dev/null || true`, so a patch that failed to apply was
# silently skipped and only surfaced later as a confusing build error.
# patches/ is kept as the record of the original upstream deltas.
#
#   vllm             upstream main 3c38d2b8a6 (2026-12-03, torch 2.15)
#                    + production deltas: host-staged collectives, INT8
#                      lm_head, GDN fallback for a partial final MTP group
#                    + host-staged all-reduce through /dev/shm, not gloo
#                      (VLLM_XPU_HOST_STAGED_SHM=1; TP=2 prefill 419 -> 1479 tok/s)
#                    + all-reduce by writing into the peer GPU's memory
#                      (VLLM_XPU_PEER_ALLREDUCE=1, needs ext/xpu_peer;
#                      TP=2 prefill 1451 -> 2137 tok/s at 8K)
#                    (branch humble-b70-main-20261203)
#   vllm-xpu-kernels upstream main 671f120 (2026-11-27, torch 2.15,
#                    oneDNN v3.14.2)
#                    + patches/vllm-xpu-kernels/0001
#                    + the two source files 0001 references but never ships
#                    + primitive-cache fix for bf16/fp16 INT8 weight scales
#                    (branch humble-b70-main-20261201)
#   ext/xpu_peer     all-reduce through peer GPU memory (Level Zero IPC),
#                    built from this repo
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"

VLLM_URL=https://github.com/stolk/vllm.git
VLLM_SHA=ccdc961697685c5fb701067a8a350a9e8d3bf289
KERNELS_URL=https://github.com/stolk/vllm-xpu-kernels.git
KERNELS_SHA=8c60e5ba9ef2df09781ee4f024f3f71ae6767500

echo "== humble-b70 build =="
echo "vLLM:    $VLLM_SHA"
echo "kernels: $KERNELS_SHA"

# `pip install --user uv` fails on PEP 668 distros (Debian/Ubuntu system
# Python is "externally managed"), so bootstrap uv into a private venv.
if ! command -v uv >/dev/null; then
  [[ -x .uvenv/bin/uv ]] || { python3 -m venv .uvenv && .uvenv/bin/pip install -q uv; }
  export PATH="$HERE/.uvenv/bin:$PATH"
fi

# Check out a pinned commit, cloning or fetching from the fork only if needed.
# Refuses to touch a tree with uncommitted changes to tracked files, rather
# than silently discarding local work.
checkout_pinned() {
  local dir=$1 url=$2 sha=$3
  [[ -d $dir/.git ]] || git clone "$url" "$dir"
  # Fetch every fork branch, so a pin may live on any of them.
  if ! git -C "$dir" cat-file -e "$sha^{commit}" 2>/dev/null; then
    git -C "$dir" fetch "$url" '+refs/heads/*:refs/remotes/fork/*'
  fi
  git -C "$dir" cat-file -e "$sha^{commit}" 2>/dev/null ||
    { echo "ERROR: $sha not found on any branch of $url" >&2; exit 1; }
  if [[ -n $(git -C "$dir" status --porcelain --untracked-files=no) ]]; then
    echo "ERROR: $dir has uncommitted changes; commit or stash them first" >&2
    exit 1
  fi
  # A build dir from another commit is stale: CMake keeps dependency pins such
  # as CUTLASS_REVISION in CMakeCache.txt, so a new checkout would compile
  # against the old sycl-tla headers (seen as "undeclared identifier
  # 'ReduceMode'" after moving the kernels to v0.1.15).
  if [[ $(git -C "$dir" rev-parse HEAD 2>/dev/null) != "$sha" ]]; then
    rm -rf "$dir/build" "$dir/.deps"
  fi
  git -C "$dir" checkout -q --detach "$sha"
}

# 1-2. vLLM and kernels sources at the pinned fork commits
checkout_pinned src/vllm "$VLLM_URL" "$VLLM_SHA"
checkout_pinned src/vllm-xpu-kernels "$KERNELS_URL" "$KERNELS_SHA"

# 3. venv + torch (Intel XPU wheels; an extra index is required)
uv venv --seed --clear --python 3.12 .venv  # --seed: newer uv omits pip; --clear: idempotent on rerun
# The Intel index in the original script no longer serves torch at all, and a
# bare "torch==2.13.0" resolves from PyPI as the CUDA build (+cu130, xpu
# unavailable). The XPU wheels now live on PyTorch's own channel.
"$HERE/.venv/bin/pip" install --extra-index-url \
  https://download.pytorch.org/whl/xpu \
  "torch==2.15.0+xpu"

# 4. kernels wheel (source build; see docs/drivers.md for toolchain)
#    - oneAPI compiler on PATH, the release torch's runtime pins (2026.1 for
#      torch 2.15): source /opt/intel/oneapi/compiler/2026.1/env/vars.sh
#    - the reduced attention presets avoid compiling unused template variants
#      (and their 7-12 GB compiler peaks)
#    - MAX_JOBS defaults to 12, sized for 128 GB RAM: each chunk_prefill
#      attention unit peaks near 7 GB in the device compiler, and
#      grouped_gemm_xe2.cpp alone reaches 33 GB. 10 jobs peaked at 93 GB.
#      Use about 5 on a 64 GB host.
export MAX_JOBS="${MAX_JOBS:-12}"
#    - GPU targets: only the B70 (Battlemage G31, PCI 0xe223). Upstream also
#      builds for Ponte Vecchio, the B580 (bmg-g21) and Crescent Island
#      (Xe3P: ~150 extra attention units under csrc/xpu/attn/xe_3). None of
#      the humble-b70 changes are architecture-specific. Override these to
#      build for other cards.
export VLLM_XPU_ENABLE_XE3P="${VLLM_XPU_ENABLE_XE3P:-OFF}"
export VLLM_XPU_AOT_DEVICES="${VLLM_XPU_AOT_DEVICES-bmg-g31}"
export VLLM_XPU_XE2_AOT_DEVICES="${VLLM_XPU_XE2_AOT_DEVICES-bmg-g31}"
export VLLM_CHUNK_PREFILL_CONFIG=chunk_prefill_default.conf
export VLLM_PAGED_DECODE_CONFIG=paged_decode_default.conf
# cmake 3.31.8 (original pin) is not on PyPI: the series goes 3.31.6 -> 3.31.10.
# setuptools_rust: needed by a vLLM build dependency now, absent from the
# original list (ModuleNotFoundError during `pip install -e src/vllm`).
"$HERE/.venv/bin/pip" install numpy "cmake==3.31.10" ninja setuptools_rust \
  "setuptools>=77,<80" setuptools-scm wheel build
# setup.py resolves `cmake` from PATH: without the venv first it picks the
# system CMake (4.x here), which fails in FindPython/Support.cmake. Use the
# pinned 3.31.x that was just installed into the venv.
# The wheel is built into an empty directory and then moved to dist/, so
# KERNELS_WHEEL names exactly this build even when dist/ keeps older wheels
# (e.g. one kept for rollback).
WHEEL_TMP=$(mktemp -d)
(cd src/vllm-xpu-kernels && PATH="$HERE/.venv/bin:$PATH" \
  "$HERE/.venv/bin/python" setup.py bdist_wheel \
    --dist-dir "$WHEEL_TMP" --py-limited-api=cp38)
wheels=("$WHEEL_TMP"/vllm_xpu_kernels-*.whl)
[[ ${#wheels[@]} -eq 1 && -f ${wheels[0]} ]] ||
  { echo "ERROR: expected one kernels wheel in $WHEEL_TMP" >&2; exit 1; }
mkdir -p dist
mv -f "${wheels[0]}" dist/
rmdir "$WHEEL_TMP"
KERNELS_WHEEL="dist/$(basename "${wheels[0]}")"

# 5. install vLLM (editable) + kernels wheel
# The real Triton for XPU is triton-xpu, on the PyTorch XPU channel; it must
# match the torch release (3.9.0 for torch 2.15).
"$HERE/.venv/bin/pip" install --extra-index-url \
  https://download.pytorch.org/whl/xpu "triton-xpu==3.9.0"
# vLLM's own compile units are light; VLLM_MAX_JOBS lets them use more cores
# than the memory-hungry kernels build above.
# requirements/xpu.txt names package sources: wheels.vllm.ai (for the
# triton==3.9.0+xpu shim, which just requires triton-xpu) and the
# vllm-xpu-kernels release page (the only source of its pinned
# vllm_xpu_kernels==0.1.17, replaced by $KERNELS_WHEEL below). pip ignores
# index and find-links lines when it reads requirements through setup.py.
# Pass them here.
MAX_JOBS="${VLLM_MAX_JOBS:-$MAX_JOBS}" \
  "$HERE/.venv/bin/pip" install --no-build-isolation \
    --extra-index-url https://wheels.vllm.ai/xpu/ \
    --extra-index-url https://download.pytorch.org/whl/xpu \
    --find-links https://vllm-project.github.io/vllm-xpu-kernels/whl/vllm-xpu-kernels/ \
    -e src/vllm
"$HERE/.venv/bin/pip" install --force-reinstall --no-deps "$KERNELS_WHEEL"
# 6. oneCCL must not be 2022.1.0/2022.1.1: there an all-reduce captured in an
#    XPU graph is a no-op on replay, so TP=2 with graphs (the default) decodes
#    garbage. torch 2.15 pins the fixed 2022.1.2. Repro:
#    /usr/src/intel/repro/xccl_graph_replay.py.
oneccl=$("$HERE/.venv/bin/pip" show oneccl | sed -n 's/^Version: //p')
[[ $oneccl != 2022.1.[01] ]] ||
  { echo "ERROR: oneCCL $oneccl replays graph all-reduces as no-ops" >&2; exit 1; }
# 7. xpu_peer: TP=2 all-reduce by writing into the peer GPU's memory
#    (VLLM_XPU_PEER_ALLREDUCE=1). Built against the torch just installed,
#    with the oneAPI compiler on PATH; tests in ext/xpu_peer/tests.
PATH="$HERE/.venv/bin:$PATH" "$HERE/.venv/bin/pip" install \
  --no-build-isolation --no-deps --no-index ./ext/xpu_peer

echo "== done. venv at .venv =="
echo "Next: bash scripts/model.sh fetch ; bash scripts/serve.sh"
