#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
#
# Build script for the Miles H100 rl_engine._C extension (Task 3, RFC #642).
# Extracted from the inline command that previously lived in
# configs/hardware/qwen3_6_miles_h100.json so it can be linted (bash -n and
# ShellCheck), unit-tested and reused by docker/Dockerfile.qwen3_6_miles_h100.
#
# Usage (from a writable RL-Kernel repository root, bash, Miles venv provisioned):
#
#     source tools/build_h100_ext.sh    # exports persist for the smoke check
#     # or
#     bash tools/build_h100_ext.sh     # standalone; exports do not persist
#
# The script requires the CUDA 13.0 build-toolchain wheels pinned in
# configs/hardware/qwen3_6_miles_h100.json (nvidia-cuda-nvcc==13.0.88,
# nvidia-cuda-nvrtc==13.0.88, nvidia-cuda-crt==13.0.88, nvidia-nvvm==13.0.88,
# nvidia-cuda-cccl==13.0.85) and fails fast otherwise. nvcc 13.0.88 compiling
# <cuda/barrier> with -std=c++20 for sm_90a was verified locally (compile only);
# the full sm_90a link plus ci_smoke.py --miles --expect-sm 90 rerun still waits
# on live H100 pod execution.
_rlk_build_h100_ext() {
    local -I _rlk_venv_dir="${MILES_VENV:-${VIRTUAL_ENV:-$PWD/venv/miles}}" || return 1
    local -I _rlk_build_env="$PWD/build/h100-env" || return 1
    local -I _rlk_driver_dir=/usr/lib/x86_64-linux-gnu || return 1
    local -I _rlk_host_driver= || return 1
    local -I _rlk_deb_name=cuda-compat-13-0_580.95.05-0ubuntu1_amd64.deb || return 1
    local -I _rlk_deb= || return 1
    local -I _rlk_site_pkgs= || return 1
    local -I _rlk_sha=6783ba6a2f2301498f8c69219930bfb6d0d3199c8ad7b4c04283eb17064a8d2f || return 1

    # shellcheck disable=SC1091  # venv activate path is provided by the environment
    source "$_rlk_venv_dir/bin/activate" || {
        printf 'ERROR: could not activate Miles environment: %s\n' "$_rlk_venv_dir" >&2
        return 1
    }
    if ! _rlk_site_pkgs="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" || [[ -z "$_rlk_site_pkgs" ]]; then
        printf 'ERROR: could not locate the Miles site-packages directory.\n' >&2
        return 1
    fi
    export CUDA_HOME="$_rlk_site_pkgs/nvidia/cu13" || return 1
    export PATH="$CUDA_HOME/bin:$PATH" PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" || return 1

    # nvcc 13.0 toolchain preflight. The previously validated pod environment had
    # nvcc 13.5.37 because humming-kernels[cu13]==0.1.12 pulls nvidia-cuda-nvcc
    # without an upper pin; build against the CUDA 13.0 line torch 2.14.1+cu130
    # ships instead (nvidia-cuda-runtime==13.0.96, nvidia-cuda-nvrtc==13.0.88).
    if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
        printf 'ERROR: nvcc not found at %s/bin/nvcc.\n' "$CUDA_HOME" >&2
        return 1
    fi
    if ! _rlk_nvcc_version="$("$CUDA_HOME/bin/nvcc" --version | sed -n 's/^Cuda compilation tools, release [^,]*, V\(.*\)$/\1/p')" || [[ -z "$_rlk_nvcc_version" ]]; then
        printf 'ERROR: could not read the nvcc version from %s/bin/nvcc --version.\n' "$CUDA_HOME" >&2
        return 1
    fi
    if [[ "$_rlk_nvcc_version" != "13.0.88" ]]; then
        printf 'ERROR: nvcc %s found, but the pinned H100 toolchain is 13.0.88.\n' "$_rlk_nvcc_version" >&2
        printf '       13.5.37 came from humming-kernels[cu13]==0.1.12 unpinned nvidia-cuda-nvcc dependency.\n' >&2
        printf '       Pin the CUDA 13.0 build wheels first, e.g.:\n' >&2
        printf '         pip install --force-reinstall nvidia-cuda-nvcc==13.0.88 nvidia-cuda-nvrtc==13.0.88 \\\n' >&2
        printf '             nvidia-cuda-crt==13.0.88 nvidia-nvvm==13.0.88 nvidia-cuda-cccl==13.0.85\n' >&2
        return 1
    fi
    if [[ ! -r "$CUDA_HOME/include/cuda/barrier" ]]; then
        printf 'ERROR: %s/include/cuda/barrier is not readable; nvidia-cuda-cccl==13.0.85 is missing.\n' "$CUDA_HOME" >&2
        return 1
    fi

    mkdir -p "$_rlk_build_env/linker" || return 1
    if ! _rlk_host_driver="$(set -o pipefail; nvidia-smi --query-gpu=driver_version --format=csv,noheader | awk 'NF && !seen[$0]++')"; then
        printf 'ERROR: nvidia-smi driver version query failed.\n' >&2
        return 1
    fi
    if [[ -z "$_rlk_host_driver" || "$_rlk_host_driver" == *$'\n'* || ! "$_rlk_host_driver" =~ ^[0-9]+(\.[0-9]+)*$ ]]; then
        printf 'ERROR: expected exactly one dotted numeric NVIDIA driver version, got %q.\n' "$_rlk_host_driver" >&2
        return 1
    fi
    if dpkg --compare-versions "$_rlk_host_driver" lt 580; then
        _rlk_deb="${CUDA_COMPAT_DEB:-$_rlk_build_env/$_rlk_deb_name}" || return 1
        if [[ ! -e "$_rlk_deb" && ! -L "$_rlk_deb" ]]; then
            curl -fLsS --remove-on-error "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/$_rlk_deb_name" -o "$_rlk_deb" || return 1
        fi
        if ! (
            set -o pipefail
            printf '%s  %s\n' "$_rlk_sha" "$_rlk_deb" | sha256sum -c -
        ); then
            printf 'ERROR: CUDA compatibility package failed SHA-256 verification: %s\n' "$_rlk_deb" >&2
            return 1
        fi
        dpkg-deb -x "$_rlk_deb" "$_rlk_build_env/driver-overlay" || return 1
        _rlk_driver_dir="$_rlk_build_env/driver-overlay/usr/local/cuda-13.0/compat" || return 1
    elif [[ $? -ne 1 ]]; then
        printf 'ERROR: could not compare NVIDIA driver version: %s\n' "$_rlk_host_driver" >&2
        return 1
    fi
    if [[ ! -r "$_rlk_driver_dir/libcuda.so.1" ]]; then
        printf 'ERROR: CUDA driver library is not readable: %s\n' "$_rlk_driver_dir/libcuda.so.1" >&2
        return 1
    fi
    if [[ ! -r "$CUDA_HOME/lib/libcudart.so.13" ]]; then
        printf 'ERROR: CUDA runtime library is not readable: %s\n' "$CUDA_HOME/lib/libcudart.so.13" >&2
        return 1
    fi
    ln -sfn "$CUDA_HOME/lib/libcudart.so.13" "$_rlk_build_env/linker/libcudart.so" || return 1
    ln -sfn "$_rlk_driver_dir/libcuda.so.1" "$_rlk_build_env/linker/libcuda.so" || return 1
    export LIBRARY_PATH="$_rlk_build_env/linker${LIBRARY_PATH:+:$LIBRARY_PATH}" \
        LD_LIBRARY_PATH="$_rlk_driver_dir:$CUDA_HOME/lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" || return 1

    cat > "$_rlk_build_env/cxx20" <<'CXX_WRAPPER' || return 1
#!/bin/sh
exec /usr/bin/c++ "$@" -std=c++20
CXX_WRAPPER
    chmod +x "$_rlk_build_env/cxx20" || return 1
    # build_tools/extensions.py passes the explicit -gencode=arch=compute_90a,code=sm_90a
    # flag for KERNEL_ALIGN_FORCE_SM90=1, so TORCH_CUDA_ARCH_LIST would be inert; and with
    # nvcc 13.0.88 matching nvidia-cuda-cccl==13.0.85, CCCL's toolkit compatibility check
    # passes without -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK=1.
    export CXX="$_rlk_build_env/cxx20" KERNEL_ALIGN_FORCE_SM90=1 || return 1
    python setup.py build_ext --inplace || return 1
}

_rlk_build_h100_ext && status=0 || status=$?
unset -f _rlk_build_h100_ext
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
    # Sourced: the helper is gone, the exports stay, and failures surface to the caller.
    if [[ $status -ne 0 ]]; then
        # Propagate the failure without killing an interactive caller's shell.
        # shellcheck disable=SC2317  # exit is reached under `bash tools/build_h100_ext.sh`
        return "$status" 2>/dev/null || exit "$status"
    fi
else
    exit "$status"
fi
