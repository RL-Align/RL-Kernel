# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import importlib.util
import os
import subprocess
import sysconfig
import time
import warnings
from distutils.errors import CompileError
from distutils.spawn import find_executable
from pathlib import Path

from setuptools import Extension
from setuptools.command.build_py import build_py as _BuildPy

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _resolve_package_data_source(
    filename: str | os.PathLike[str],
    *,
    project_root: Path | None = None,
) -> Path:
    """Dereference JSON package data, including symlink-disabled checkouts."""

    source = Path(filename)
    if source.suffix != ".json":
        return source

    root = (project_root or _PROJECT_ROOT).resolve()
    if source.is_symlink():
        target = source.resolve(strict=True)
    else:
        if not source.is_file() or source.stat().st_size > 4096:
            return source
        text = source.read_text(encoding="utf-8").strip()
        if not text or text.startswith(("{", "[")) or "\n" in text:
            return source
        if not text.endswith(".json"):
            return source
        target = (source.parent / text).resolve()
        if not target.is_file():
            raise FileNotFoundError(f"package-data JSON link target does not exist: {target}")

    if not target.is_relative_to(root):
        raise ValueError(f"package-data JSON link escapes the project root: {source} -> {target}")
    if target.suffix != ".json":
        raise ValueError(f"package-data JSON link does not target JSON: {source} -> {target}")
    return target


class _DereferencePackageDataBuildPy(_BuildPy):
    """Copy target bytes instead of symlink metadata into wheels."""

    def copy_file(self, infile, outfile, *args, **kwargs):
        source = _resolve_package_data_source(infile)
        return super().copy_file(str(source), outfile, *args, **kwargs)


def _load_envs_module():
    envs_path = Path(__file__).with_name("envs.py")
    spec = importlib.util.spec_from_file_location("_rl_kernel_envs", envs_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load environment helpers from {envs_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


envs = _load_envs_module()


def _musa_build_available(torch) -> bool:
    try:
        import torch_musa  # noqa: F401
    except ImportError:
        return False
    return bool(
        hasattr(torch, "musa")
        and (
            torch.musa.is_available()
            or bool(os.environ.get("TORCH_MUSA_ARCH_LIST", "").strip())
            or envs.env_flag("FORCE_MUSA")
        )
    )


def _load_torch_extension_tools():
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        return None, None, None

    if _musa_build_available(torch):
        from torch_musa.utils.musa_extension import BuildExtension, MUSAExtension

        return torch, BuildExtension, MUSAExtension

    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    # CUDAExtension is also the supported extension entry point for ROCm
    # PyTorch builds. BuildExtension dispatches .cu/.hip sources to hipcc when
    # torch.version.hip is set.
    return torch, BuildExtension, CUDAExtension


def _native_extension_required() -> bool:
    """Whether the caller explicitly requested a native extension build."""
    return (
        envs.env_flag(envs.RL_KERNEL_REQUIRE_EXT)
        or bool(os.environ.get("PYTORCH_ROCM_ARCH", "").strip())
        or bool(os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip())
        or envs.env_flag("FORCE_CUDA")
        or bool(os.environ.get("TORCH_MUSA_ARCH_LIST", "").strip())
        or envs.env_flag("FORCE_MUSA")
    )


def _cuda_define_from_env(name: str, macro: str) -> list[str]:
    value = os.environ.get(name)
    if value is None:
        return []
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return [f"-D{macro}={parsed}"]


_ROCM_UNSUPPORTED_NVCC_FLAG_PREFIXES = (
    "-Xfatbin",
    "-compress-all",
    "-gencode",
    "--generate-code",
    "--expt-",
    "-lineinfo",
    "-allow-unsupported-compiler",
    "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH",
)
_ROCM_NVCC_FLAGS_WITH_SEPARATE_VALUE = {
    "-Xfatbin",
    "-gencode",
    "--generate-code",
}


# PyTorch accepts numeric ("12.0", "9.0a", "8.6", "12.0+PTX") and named aliases
# in TORCH_CUDA_ARCH_LIST. This table maps each named alias to the concrete
# (major, minor) targets torch expands it to (mirrors torch's named_arches).
_NAMED_CUDA_ARCH_TARGETS: dict[str, tuple[tuple[int, int], ...]] = {
    "maxwell": ((5, 0), (5, 2)),
    "pascal": ((6, 0), (6, 1)),
    "volta": ((7, 0),),
    "turing": ((7, 5),),
    "ampere": ((8, 0), (8, 6)),
    "ada": ((8, 9),),
    "hopper": ((9, 0),),
    "blackwell": ((10, 0), (12, 0)),
}


def _parse_cuda_arch_token(raw: str) -> tuple[int, int, bool, bool] | None:
    """Parse a token -> (major, minor, want_ptx, want_native).

    e.g. "12.0", "9.0a" (want_native), "86", "12.0+PTX" (want_ptx).
    """
    parts = raw.split("+")
    raw_base = parts[0].strip()
    want_native = raw_base.endswith(("a", "A"))
    want_ptx = any(p.strip().upper() == "PTX" for p in parts[1:])
    base = raw_base.rstrip("aA")
    if "." in base:
        try:
            major, minor = base.split(".", 1)
            return (int(major), int(minor), want_ptx, want_native)
        except ValueError:
            return None
    if base.isdigit():
        value = int(base)
        pair = (value // 10, value % 10) if value >= 10 else (value, 0)
        return (pair[0], pair[1], want_ptx, want_native)
    return None


def _cuda_arch_entries(cc_major: int, cc_minor: int) -> list[tuple[int, int, bool, bool]]:
    """(major, minor, want_ptx, want_native) targets from TORCH_CUDA_ARCH_LIST, else the host."""
    arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip()
    if not arch_list:
        return [(cc_major, cc_minor, False, False)]
    merged: dict[tuple[int, int], list[bool]] = {}
    seen_special = False
    for token in arch_list.replace(";", " ").replace(",", " ").split():
        raw = token.strip()
        low = raw.split("+")[0].strip().lower()
        if low in ("native", "all", "all-major"):
            # PyTorch special tokens: "native" means the build-host GPU;
            # "all"/"all-major" enumerate every arch (not expanded here). Handle
            # "native" as the host target and never hard-fail on these.
            seen_special = True
            if low == "native":
                cur = merged.setdefault((cc_major, cc_minor), [False, False])
                if any(p.strip().upper() == "PTX" for p in raw.split("+")[1:]):
                    cur[0] = True
            continue
        named = _NAMED_CUDA_ARCH_TARGETS.get(low)
        if named is not None:
            # Named aliases are words ("Ada", "Volta", "Hopper", ...); some of
            # them end in the letter "a" but never carry the arch-native 'a'
            # suffix (e.g. there is no sm_89a / sm_70a). Only numeric tokens
            # like "9.0a" request the native variant, so aliases stay plain.
            native = False
            ptx = any(p.strip().upper() == "PTX" for p in raw.split("+")[1:])
            for target in named:
                cur = merged.setdefault(target, [False, False])
                cur[0] = cur[0] or ptx
                cur[1] = cur[1] or native
            continue
        entry = _parse_cuda_arch_token(raw)
        if entry is None:
            continue
        major, minor, ptx, native = entry
        cur = merged.setdefault((major, minor), [False, False])
        cur[0] = cur[0] or ptx
        cur[1] = cur[1] or native
    if not merged:
        if seen_special:
            # Unsupported-but-valid torch token(s) (e.g. "all"/"all-major"):
            # fall back to the build host rather than aborting at configure time.
            return [(cc_major, cc_minor, False, False)]
        raise RuntimeError(f"TORCH_CUDA_ARCH_LIST={arch_list!r} contains no valid CUDA arch target")
    return [(major, minor, flags[0], flags[1]) for (major, minor), flags in merged.items()]


def _cuda_arch_targets(cc_major: int, cc_minor: int) -> list[tuple[int, int]]:
    """Concrete (major, minor) targets selected by TORCH_CUDA_ARCH_LIST."""
    return [(major, minor) for major, minor, _, _ in _cuda_arch_entries(cc_major, cc_minor)]


def _target_cuda_arch_majors(cc_major: int) -> set[int]:
    """Architecture majors selected by TORCH_CUDA_ARCH_LIST, else the build host."""
    return {major for major, _ in _cuda_arch_targets(cc_major, 0)}


def _add_gencode(flags: list[str], arch: str, want_ptx: bool) -> None:
    for code in ("sm", "compute") if want_ptx else ("sm",):
        flag = f"-gencode=arch=compute_{arch},code={code}_{arch}"
        if flag not in flags:
            flags.append(flag)


def _cuda_gencode_flags(
    cc_major: int,
    cc_minor: int,
    *,
    native_majors: set[int] | None = None,
    also_plain: bool = False,
    suppress_pre_hopper_ptx: bool = False,
) -> list[str]:
    """-gencode flags for TORCH_CUDA_ARCH_LIST (incl. +PTX), else ``[]``.

    * ``native_majors is None`` — plain build; a per-token ``a`` suffix is honored.
    * ``native_majors`` set — emit the arch-native ``a`` image for those majors.
      With ``also_plain`` also emit a plain image for the *other* requested majors
      (so a cross/multi-arch build keeps e.g. ``sm_86`` for the plain sources);
      without it the other targets are dropped (arch-native-only build).

    ``+PTX`` adds a ``code=compute_XX`` image. Returns ``[]`` when the env var is
    unset so the caller keeps the build-host default.
    """
    if not os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip():
        return []
    flags: list[str] = []
    for major, minor, want_ptx, want_native in _cuda_arch_entries(cc_major, cc_minor):
        if native_majors is None:
            _add_gencode(flags, f"{major}{minor}" + ("a" if want_native else ""), want_ptx)
        elif major in native_majors:
            _add_gencode(flags, f"{major}{minor}a", want_ptx)
        elif also_plain:
            # Pre-Hopper plain targets keep their SASS image so the other sources
            # still run there, but suppress their +PTX: an arch-guarded kernel
            # (e.g. det_gemm TC, body only for __CUDA_ARCH__ >= 900) has an empty
            # body in a compute_<90 PTX image, and JIT-ing that PTX on an SM90+
            # device would launch an empty kernel. suppress_pre_hopper_ptx avoids
            # that route.
            _add_gencode(
                flags,
                f"{major}{minor}",
                want_ptx and (major >= 9 or not suppress_pre_hopper_ptx),
            )
    return flags


def _native_gencode_flags(
    cc_major: int,
    cc_minor: int,
    native_majors: set[int],
    label: str,
    *,
    also_plain: bool = False,
    suppress_pre_hopper_ptx: bool = False,
) -> list[str]:
    """Arch-native gencode, honoring TORCH_CUDA_ARCH_LIST or the validated host.

    Raises (instead of silently building for an unsupported host) when the host
    or the arch list selects no target in ``native_majors``.
    """
    if not os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip():
        if cc_major not in native_majors:
            raise RuntimeError(
                f"{label} requires a build target in {sorted(native_majors)} but the host "
                f"compute capability is {cc_major}.{cc_minor}"
            )
        return [f"-gencode=arch=compute_{cc_major}{cc_minor}a,code=sm_{cc_major}{cc_minor}a"]
    if not any(
        major in native_majors for major, _m, _p, _n in _cuda_arch_entries(cc_major, cc_minor)
    ):
        raise RuntimeError(
            f"{label} requires a build target in {sorted(native_majors)} but "
            f"TORCH_CUDA_ARCH_LIST={os.environ.get('TORCH_CUDA_ARCH_LIST')!r} selects none"
        )
    return _cuda_gencode_flags(
        cc_major,
        cc_minor,
        native_majors=native_majors,
        also_plain=also_plain,
        suppress_pre_hopper_ptx=suppress_pre_hopper_ptx,
    )


def _filter_rocm_incompatible_nvcc_flags(flags: list[str]) -> list[str]:
    """Remove CUDA-only device compiler flags before BuildExtension calls hipcc."""
    filtered_flags = []
    skip_next = False
    for flag in flags:
        if skip_next:
            skip_next = False
            continue
        if flag in _ROCM_NVCC_FLAGS_WITH_SEPARATE_VALUE:
            skip_next = True
            continue
        if flag.startswith(_ROCM_UNSUPPORTED_NVCC_FLAG_PREFIXES):
            continue
        filtered_flags.append(flag)
    return filtered_flags


def _cxx_std(torch) -> str:
    """Host C++ standard: torch >= 2.14's headers need C++20 (``#error`` otherwise)."""
    major, minor = (int(v) for v in torch.__version__.split("+")[0].split(".")[:2])
    return "-std=c++20" if (major, minor) >= (2, 14) else "-std=c++17"


def get_extensions():
    torch, _, GpuExtension = _load_torch_extension_tools()
    if torch is None:
        message = (
            "PyTorch is unavailable, so rl_engine._C cannot be built. Install a matching "
            "CUDA/ROCm PyTorch build first, then run "
            "`RL_KERNEL_REQUIRE_EXT=1 python -m pip install --no-build-isolation -e .`."
        )
        if _native_extension_required():
            raise RuntimeError(message)
        warnings.warn(
            f"{message} Continuing with the pure-Python fallback because no native extension "
            "was explicitly requested.",
            RuntimeWarning,
            stacklevel=2,
        )
        return []

    extensions = []
    torch_lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
    torch_rpath = ["-Wl,-rpath,$ORIGIN/../torch/lib"]
    if os.environ.get("KERNEL_ALIGN_DEV_RPATH") == "1":
        torch_rpath.append(f"-Wl,-rpath,{torch_lib_dir}")
    is_rocm = getattr(torch.version, "hip", None) is not None

    if _musa_build_available(torch):
        extensions.append(
            GpuExtension(
                name="rl_engine._C",
                sources=[
                    "csrc/musa/ops.cpp",
                    "csrc/musa/fused_logp_kernel.mu",
                    "csrc/musa/det_gemm.mu",
                ],
                include_dirs=[],
                extra_compile_args={
                    "cxx": ["-O3", "-std=c++17", "-DKERNEL_ALIGN_WITH_MUSA"],
                    "mcc": ["-O3", "-std=c++17", "-DKERNEL_ALIGN_WITH_MUSA"],
                },
                extra_link_args=list(torch_rpath),
            )
        )
        return extensions

    # CUDAExtension is intentionally used for both CUDA and ROCm. On ROCm,
    # PyTorch's BuildExtension hipifies CUDA sources and invokes hipcc; it also
    # consumes PYTORCH_ROCM_ARCH (one or more ';'-separated gfx targets) to add
    # --offload-arch. Do not require a visible GPU when a ROCm target was
    # explicitly selected.
    no_rocm_arch = not os.environ.get("PYTORCH_ROCM_ARCH", "").strip()
    if is_rocm and no_rocm_arch and torch.cuda.device_count() == 0:
        raise RuntimeError(
            "ROCm builds without a visible GPU require PYTORCH_ROCM_ARCH. "
            "Set one or more ';'-separated targets, for example "
            "PYTORCH_ROCM_ARCH='gfx942;gfx950'."
        )

    if is_rocm or torch.cuda.is_available():
        cuda_sources = [
            "csrc/bindings/ops.cpp",
            "csrc/cuda/logprob/fused_logp_kernel.cu",
            "csrc/cuda/logprob/deterministic_logp_kernel.cu",
            "csrc/cuda/gemm/det_gemm_kernel.cu",
            "csrc/cuda/norm/rmsnorm.cu",
            "csrc/cuda/activation/activation.cu",
            "csrc/cuda/moe/fused_shared_expert_mlp.cu",
            "csrc/cuda/attention/deterministic_attention.cu",
        ]
        if is_rocm:
            # ROCm-tuned WS2 vocab-parallel logprob kernels; the shared
            # deterministic_logp_kernel.cu keeps the SM90-tuned CUDA path.
            cuda_sources.extend(
                [
                    "csrc/rocm/logprob/hip_deterministic_logp_kernel.hip",
                    "csrc/rocm/collectives/deterministic_collective.hip",
                ]
            )
        else:
            # CUDA IPC and the fixed-tree collective implementation are not
            # part of the ROCm extension.
            cuda_sources.append("csrc/cuda/collectives/deterministic_collective.cu")
            # This source contains NVIDIA PTX (cp.async, ldmatrix, and mma.sync).
            # The ROCm dispatcher falls back to PyTorch SDPA for this operator.
            cuda_sources.append("csrc/cuda/attention/prefix_shared_attention.cu")
            # DSv4 FP8 activation quantization for DeepGEMM (uses cuda_fp8.h).
            cuda_sources.append("csrc/cuda/quant/fp8_group_quant.cu")
            # DSv4 shared-expert clamped SwiGLU (fused with the FP8 quant above).
            cuda_sources.append("csrc/cuda/activation/silu_and_mul_clamp.cu")
            # DSv4 indexer stable top-k (uses CUB block radix sort).
            cuda_sources.append("csrc/cuda/topk/stable_topk.cu")
            # DSv4 indexer query RoPE + FP8 quant (uses cuda_fp8.h).
            cuda_sources.append("csrc/cuda/indexer/indexer_q_rope_fp8.cu")
            # DSv4 KV compressor (indexer entries).
            cuda_sources.append("csrc/cuda/compressor/compress_fp8.cu")
            # DSv4 attention query / output side.
            cuda_sources.append("csrc/cuda/attention/dsv4_qo.cu")
            cuda_sources.append("csrc/cuda/attention/dsv4_cache.cu")
            cuda_sources.append("csrc/cuda/attention/dsv4_attn_bwd.cu")
            # DSv4 manifold hyper-connections (dsv4-mhc-v1).
            cuda_sources.append("csrc/cuda/mhc/dsv4_mhc.cu")
            # DSv4.1 Engram gate (dsv41-engram-v1).
            cuda_sources.append("csrc/cuda/engram/dsv41_engram.cu")
            # DSv4 selected-token log-probability (dsv4-logprob-v1).
            cuda_sources.append("csrc/cuda/logprob/dsv4_logprob.cu")
            # DSv4 MoE router (top-6 / hash routing and its dX backward).
            cuda_sources.append("csrc/cuda/router/dsv4_router.cu")
            # DSv4 MoE combine / backward fan-in (fixed slot order).
            cuda_sources.append("csrc/cuda/moe/moe_slot_sum.cu")
            # DSv4 MoE route plan (counting sort by expert).
            cuda_sources.append("csrc/cuda/moe/moe_route_plan.cu")
            # P5 routed experts: standalone clamp-SwiGLU * p_s -> MXFP8 (LoRA path).
            cuda_sources.append("csrc/cuda/moe/moe_swiglu_quant.cu")
            # P5-1 MXFP8 activation quantization (was JIT-only).
            cuda_sources.append("csrc/cuda/moe/mxfp8_act_quant.cu")

        nvcc_flags = ["-O3", "-Xfatbin", "-compress-all"]
        # Rejected on ROCm too: hipcc defines __FAST_MATH__, not nvcc's
        # __USE_FAST_MATH__, so the per-source #error guards would not fire.
        if envs.env_flag(envs.KERNEL_ALIGN_USE_FAST_MATH):
            raise RuntimeError(
                "KERNEL_ALIGN_USE_FAST_MATH is incompatible with the deterministic "
                "kernels in rl_engine._C (MHC H Aggregate, P5 shared expert and "
                "clamp-SwiGLU require precise FP32 math)"
            )
        if not is_rocm:
            cc_major, cc_minor = torch.cuda.get_device_capability()
            enable_sm90 = os.environ.get("KERNEL_ALIGN_FORCE_SM90") == "1"
            enable_moe_sm90 = os.environ.get("KERNEL_ALIGN_MOE_SM90") == "1"
            enable_det_gemm_tc = (
                os.environ.get("KERNEL_ALIGN_DET_GEMM_TC") == "1"
                or os.environ.get("KERNEL_ALIGN_DET_GEMM_SM90") == "1"
            )
            if enable_moe_sm90 and 9 not in {
                major for major, _ in _cuda_arch_targets(cc_major, cc_minor)
            }:
                raise RuntimeError(
                    "KERNEL_ALIGN_MOE_SM90=1 requires an SM90 (Hopper) build target "
                    f"(TORCH_CUDA_ARCH_LIST={os.environ.get('TORCH_CUDA_ARCH_LIST')!r} / "
                    f"host {cc_major}.{cc_minor} selects none)"
                )
            if not enable_sm90 and not enable_moe_sm90 and not enable_det_gemm_tc:
                # SM90 build emits 90a below; mixing plain compute_90 breaks TMA ptxas.
                # Prefer TORCH_CUDA_ARCH_LIST (cross-compile targets 12.0 on an SM80
                # host); fall back to the build host only when it is unset.
                arch_gencodes = _cuda_gencode_flags(cc_major, cc_minor)
                if arch_gencodes:
                    nvcc_flags.extend(arch_gencodes)
                else:
                    nvcc_flags.append(
                        f"-gencode=arch=compute_{cc_major}{cc_minor},code=sm_{cc_major}{cc_minor}"
                    )
            nvcc_flags.append("--expt-relaxed-constexpr")
            nvcc_flags.append("--expt-extended-lambda")
        nvcc_flags.extend(
            _cuda_define_from_env(
                "FUSED_LOGP_TWOPASS_BLOCK_SIZE",
                "FUSED_LOGP_TWOPASS_BLOCK_SIZE",
            )
        )
        nvcc_flags.extend(
            _cuda_define_from_env(
                "FUSED_LOGP_ONLINE_BLOCK_SIZE",
                "FUSED_LOGP_ONLINE_BLOCK_SIZE",
            )
        )
        nvcc_flags.extend(
            _cuda_define_from_env(
                "FUSED_LOGP_ONLINE_SPARSE_LARGE_VOCAB_BLOCK_SIZE",
                "FUSED_LOGP_ONLINE_SPARSE_LARGE_VOCAB_BLOCK_SIZE",
            )
        )
        nvcc_flags.extend(
            _cuda_define_from_env(
                "FUSED_LOGP_ONLINE_LARGE_ROW_BYTES_THRESHOLD",
                "FUSED_LOGP_ONLINE_LARGE_ROW_BYTES_THRESHOLD",
            )
        )
        nvcc_flags.extend(
            _cuda_define_from_env(
                "FUSED_LOGP_ONLINE_SPARSE_DENSITY_NUMERATOR",
                "FUSED_LOGP_ONLINE_SPARSE_DENSITY_NUMERATOR",
            )
        )
        nvcc_flags.extend(
            _cuda_define_from_env(
                "FUSED_LOGP_ONLINE_SPARSE_DENSITY_DENOMINATOR",
                "FUSED_LOGP_ONLINE_SPARSE_DENSITY_DENOMINATOR",
            )
        )
        nvcc_flags.extend(
            _cuda_define_from_env(
                "FUSED_LOGP_ONLINE_MIN_BLOCKS_PER_SM",
                "FUSED_LOGP_ONLINE_MIN_BLOCKS_PER_SM",
            )
        )
        if is_rocm:
            for tile_knob in (
                "DETERMINISTIC_LOGP_TILE_BLOCK_SIZE",
                "DETERMINISTIC_LOGP_TILE_VECTOR_ELEMENTS",
                "DETERMINISTIC_LOGP_BACKWARD_BLOCK_SIZE",
            ):
                nvcc_flags.extend(_cuda_define_from_env(tile_knob, tile_knob))
        else:
            # Same idea for the CUDA tile-stats kernel: the defaults are tuned for
            # sm_90, and a different architecture or vocabulary split may prefer
            # another block size or vector width.
            for tile_knob in (
                "DETERMINISTIC_LOGP_TILE_BLOCK_SIZE_NARROW",
                "DETERMINISTIC_LOGP_TILE_BLOCK_SIZE_WIDE",
                "DETERMINISTIC_LOGP_TILE_VECTOR_BYTES",
            ):
                nvcc_flags.extend(_cuda_define_from_env(tile_knob, tile_knob))
        if not is_rocm and envs.env_flag(envs.KERNEL_ALIGN_NCU_LINEINFO):
            nvcc_flags.append("-lineinfo")
        if (
            not is_rocm
            and os.name == "nt"
            and envs.env_flag(envs.KERNEL_ALIGN_ALLOW_UNSUPPORTED_MSVC)
        ):
            nvcc_flags.append("-allow-unsupported-compiler")
            nvcc_flags.append("-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH")

        platform_define = "-DKERNEL_ALIGN_WITH_ROCM" if is_rocm else "-DKERNEL_ALIGN_WITH_CUDA"
        cxx_flags = ["-O3", _cxx_std(torch), platform_define]
        extra_link_args = list(torch_rpath)
        if os.name != "nt" and not is_rocm:
            # CUDA IPC metadata queries use the driver API (cuPointerGetAttribute).
            extra_link_args.append("-lcuda")

        if not is_rocm:
            sm90_srcs = [
                "csrc/cuda/logprob/fused_logp_sm90.cu",
                "csrc/cuda/logprob/fused_linear_logp_sm90.cu",  # TMA + WGMMA fused linear log-prob
                "csrc/cuda/logprob/batch_invariant_logp_kernel_sm90.cu",  # TMA batch-invariant logp
                "csrc/cuda/rope/rope_sm90.cu",  # RoPE rotate-half apply, gated to SM90 build
                # Single-card batch-invariant embedding/lm-head.
                "csrc/cuda/embedding/embedding_lm_head_sm90.cu",
            ]
            enable_sm90 = envs.env_flag(envs.KERNEL_ALIGN_FORCE_SM90)
            present_sm90 = [s for s in sm90_srcs if os.path.exists(s)]
            if enable_sm90 and present_sm90:
                # WGMMA/TMA require the arch-native 'a' variant; honor
                # TORCH_CUDA_ARCH_LIST when cross-building.
                cuda_sources.extend(present_sm90)
                for flag in _native_gencode_flags(
                    cc_major, cc_minor, {9}, "KERNEL_ALIGN_FORCE_SM90"
                ):
                    if flag not in nvcc_flags:
                        nvcc_flags.append(flag)
                cxx_flags.append("-DKERNEL_ALIGN_WITH_SM90")
                if "-lcuda" not in extra_link_args:
                    extra_link_args.append("-lcuda")

            # det_gemm tensor-core (TMA + warp-level mma.sync) path. Builds for
            # SM90, SM100 and SM120 (TMA + mma.sync are available on all three).
            # Opt-in via KERNEL_ALIGN_DET_GEMM_TC (KERNEL_ALIGN_DET_GEMM_SM90 is
            # kept as a backward-compatible alias). It uses a det_gemm-specific
            # macro so enabling it does not also compile the SM90 code paths in
            # the MoE sources. Independent of the fused_logp SM90 bundle (which
            # currently fails ptxas on CUDA 12.4 due to shared::cta in
            # tma_utils.cuh); det_gemm has its own gemm/det_gemm_tma.cuh.
            if enable_det_gemm_tc:
                # The TC kernel's device body is guarded with
                # __CUDA_ARCH__ >= 900, so a pre-Hopper pass compiles an empty
                # body. Keep a plain SASS fallback image for the *other* requested
                # majors (also_plain) so their sources still run there, but
                # suppress their +PTX (an empty-body compute_<90 PTX JIT-ed on an
                # SM90+ device would launch an empty kernel). When the wgmma SM90
                # bundle (force_sm90/moe) is enabled, restrict to Hopper.
                wgmma_hopper_only = enable_sm90 or enable_moe_sm90
                tc_native = {9} if wgmma_hopper_only else {9, 10, 12}
                for flag in _native_gencode_flags(
                    cc_major,
                    cc_minor,
                    tc_native,
                    "KERNEL_ALIGN_DET_GEMM_TC",
                    also_plain=not wgmma_hopper_only,
                    suppress_pre_hopper_ptx=True,
                ):
                    if flag not in nvcc_flags:
                        nvcc_flags.append(flag)
                if "-lcuda" not in extra_link_args:
                    extra_link_args.append("-lcuda")
                nvcc_flags.append("-DRL_KERNEL_ENABLE_DET_GEMM_TC")
                cxx_flags.append("-DRL_KERNEL_ENABLE_DET_GEMM_TC")
            # SM90 fused MoE MLP (MXFP8 x MXFP4 grouped GEMM, FP8 WGMMA + TMA):
            # csrc/cuda/moe/sm90_fused_moe_mlp.cu is compiled, and its sm90_moe_*
            # bindings registered, only under RL_KERNEL_ENABLE_MOE_SM90. That macro
            # is separate from RL_KERNEL_ENABLE_SM90, which det_gemm also sets.
            if enable_moe_sm90:
                cuda_sources.append("csrc/cuda/moe/sm90_fused_moe_mlp.cu")
                cuda_sources.append("csrc/cuda/moe/sm90_moe_mlp_backward.cu")
                nvcc_flags.append("-DRL_KERNEL_ENABLE_MOE_SM90")
                cxx_flags.append("-DRL_KERNEL_ENABLE_MOE_SM90")
                for flag in _native_gencode_flags(cc_major, cc_minor, {9}, "KERNEL_ALIGN_MOE_SM90"):
                    if flag not in nvcc_flags:
                        nvcc_flags.append(flag)
                if "-lcuda" not in extra_link_args:
                    extra_link_args.append("-lcuda")
                if "-DRL_KERNEL_ENABLE_SM90" not in nvcc_flags:
                    nvcc_flags.append("-DRL_KERNEL_ENABLE_SM90")
                if "-DRL_KERNEL_ENABLE_SM90" not in cxx_flags:
                    cxx_flags.append("-DRL_KERNEL_ENABLE_SM90")
                # A MoE build still compiles the det_gemm kernel; define its TC
                # macro too so det_gemm_sm90_compiled() stays true and the strict
                # det_gemm SM90 backend keeps working on MoE builds.
                if "-DRL_KERNEL_ENABLE_DET_GEMM_TC" not in nvcc_flags:
                    nvcc_flags.append("-DRL_KERNEL_ENABLE_DET_GEMM_TC")
                if "-DRL_KERNEL_ENABLE_DET_GEMM_TC" not in cxx_flags:
                    cxx_flags.append("-DRL_KERNEL_ENABLE_DET_GEMM_TC")

            # RoPE rotate-half is a plain elementwise kernel (no WGMMA/TMA). The
            # SM90 build above already adds it via sm90_srcs. On Blackwell (SM120)
            # builds compile it too so the CUDA RoPE backend is selectable instead
            # of silently falling back to Triton/PyTorch.
            # Gate on the same capability set the wrapper supports (SM90/SM120):
            # Ampere/Ada (major 8) must NOT register the wrapper, otherwise
            # RoPESM90Op() would succeed and then reject the device at forward
            # time, breaking the previous Triton fallback.
            rope_src = "csrc/cuda/rope/rope_sm90.cu"
            target_majors = _target_cuda_arch_majors(cc_major)
            if (
                os.path.exists(rope_src)
                and target_majors & {9, 12}
                and rope_src not in cuda_sources
            ):
                cuda_sources.append(rope_src)
            # Register the rope pybind only when the source is actually compiled.
            # csrc/bindings/ops.cpp guards it with KERNEL_ALIGN_WITH_ROPE; a
            # CUDA-wide guard would take the address of rope_apply_sm90 on builds
            # where the source is omitted (Ampere/Ada), leaving an unresolved
            # symbol that makes the whole rl_engine._C import fail.
            if rope_src in cuda_sources and "-DKERNEL_ALIGN_WITH_ROPE" not in cxx_flags:
                cxx_flags.append("-DKERNEL_ALIGN_WITH_ROPE")

        if is_rocm:
            nvcc_flags = _filter_rocm_incompatible_nvcc_flags(nvcc_flags)

        extensions.append(
            GpuExtension(
                name="rl_engine._C",
                sources=cuda_sources,
                include_dirs=[],
                extra_compile_args={
                    "cxx": cxx_flags,
                    "nvcc": nvcc_flags,
                },
                extra_link_args=extra_link_args,
            )
        )

    extensions.extend(_ascend_extensions())

    if _native_extension_required() and not extensions:
        raise RuntimeError(
            "rl_engine._C was requested but no CUDA/ROCm build environment is available. "
            "Use a matching GPU-enabled PyTorch build; for a GPU-less ROCm build, set "
            "PYTORCH_ROCM_ARCH to the target architecture."
        )

    return extensions


def _ascend_extensions():
    """Ascend C (CANN) kernels, built with bisheng. Gated on KERNEL_ALIGN_FORCE_ASCEND=1.

    Follows the official torch_npu cpp_extension_asc pattern: .asc sources
    (kernel + host + pybind) are compiled by the CANN bisheng compiler into a
    single rl_engine._C_npu extension module. Requires CANN toolkit (bisheng on
    PATH or ASCEND_HOME_PATH set) and torch_npu.
    """
    if not envs.env_flag(envs.KERNEL_ALIGN_FORCE_ASCEND):
        return []
    try:
        import torch  # noqa: F401
        import torch_npu  # noqa: F401
    except ImportError as e:
        raise RuntimeError(
            "KERNEL_ALIGN_FORCE_ASCEND=1 requires torch and torch_npu to be installed"
        ) from e

    asc_srcs = sorted(str(p) for p in Path("csrc/ascend").glob("**/*.asc"))
    if not asc_srcs:
        raise RuntimeError("KERNEL_ALIGN_FORCE_ASCEND=1 but no .asc sources under csrc/ascend/")
    sources: list[str] = asc_srcs
    # Some kernels ship a C++ pybind host alongside the .asc sources; include
    # it when present (compiled per-source by _bisheng_compile_cmd).
    host_cpp = Path("csrc/ascend/npu_module.cpp")
    if host_cpp.is_file():
        sources = [str(host_cpp), *asc_srcs]
    return [Extension(name="rl_engine._C_npu", sources=sources, language="asc")]


def _compile_ascend_objects(commands: list[tuple[str, list[str]]]) -> None:
    """Compile independent objects, leaving the link order to the caller."""
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

    raw = os.environ.get("MAX_JOBS", "1").strip()
    if not raw.isdecimal() or int(raw) < 1:
        raise ValueError(f"MAX_JOBS must be a positive integer, got {raw!r}")
    total = len(commands)
    jobs = min(int(raw), total)
    print(f"[Ascend] Compiling {total} sources (jobs={jobs})", flush=True)

    def compile_one(src, cmd):
        start = time.monotonic()
        try:
            subprocess.check_call(cmd)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise CompileError(f"bisheng failed for {src}: {exc}") from exc
        return time.monotonic() - start

    # Submit at most one wave ahead so a failure leaves no long queue to drain.
    pending = {}
    submitted = completed = 0
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        while completed < total:
            while submitted < total and len(pending) < jobs:
                src, cmd = commands[submitted]
                submitted += 1
                print(f"[Ascend] Compiling {src}", flush=True)
                pending[pool.submit(compile_one, src, cmd)] = src
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                src = pending.pop(future)
                elapsed = future.result()
                completed += 1
                print(f"[Ascend] [{completed}/{total}] {src} ({elapsed:.1f}s)", flush=True)


def _bisheng_compile_cmd(ext, ext_fullpath):
    """Compile mixed sources if needed and return the final bisheng command."""
    import torch
    import torch.utils.cpp_extension as cpp_extension
    import torch_npu

    if find_executable("bisheng") is None:
        raise RuntimeError(
            "bisheng compiler not found on PATH; source the CANN toolkit environment first"
        )

    soc = os.environ.get(envs.KERNEL_ALIGN_ASCEND_ARCH, "dav-2201")  # A2/A3; A5: dav-3510
    abi_value = "1" if torch._C._GLIBCXX_USE_CXX11_ABI else "0"
    module_name = ext.name.rsplit(".", 1)[-1]

    torch_npu_dir = os.path.dirname(os.path.realpath(torch_npu.__file__))
    ascend_home = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")

    include_dirs = [
        *cpp_extension.include_paths(),
        sysconfig.get_config_var("INCLUDEPY"),
        os.path.join(torch_npu_dir, "include"),
        os.path.join(torch_npu_dir, "include", "third_party", "acl", "inc"),
        os.path.join(ascend_home, "include"),
    ]
    lib_dirs = [
        sysconfig.get_config_var("LIBDIR"),
        os.path.join(os.path.dirname(torch.__file__), "lib"),
        os.path.join(torch_npu_dir, "lib"),
        os.path.join(ascend_home, "lib64"),
    ]

    if any(not str(src).endswith(".asc") for src in ext.sources):
        # Mixed extension (C++ pybind host + .asc kernels): the -x asc driver
        # cannot compile C++, so compile each source to an object and link them
        # in a second step.
        import tempfile

        build_temp = tempfile.mkdtemp(prefix="rl_kernel_ascend_")
        objects = []
        commands = []
        for index, src in enumerate(ext.sources):
            src = str(src)
            obj = os.path.join(build_temp, f"{index}_{Path(src).name}.o")
            src_cmd = [
                "bisheng",
                "-std=c++17",
                "-O2",
                "-fPIC",
                "-c",
                f"-D_GLIBCXX_USE_CXX11_ABI={abi_value}",
                f"-DTORCH_EXTENSION_NAME={module_name}",
            ]
            if src.endswith(".asc"):
                src_cmd += ["-x", "asc", f"--npu-arch={soc}"]
            src_cmd += [f"-I{d}" for d in include_dirs if d]
            src_cmd += [src, "-o", obj]
            commands.append((src, src_cmd))
            objects.append(obj)
        _compile_ascend_objects(commands)
        print(f"[Ascend] Linking {ext.name}", flush=True)
        cmd = [
            "bisheng",
            "-shared",
            *objects,
            "-lascendcl",
            "-ltorch_npu",
            "-ltorch",
            "-ltorch_cpu",
            "-ltorch_python",
            "-lc10",
            "-o",
            ext_fullpath,
        ]
        cmd += [f"-L{d}" for d in lib_dirs if d]
        return cmd

    cmd = [
        "bisheng",
        "-x",
        "asc",
        f"--npu-arch={soc}",
        "-shared",
        "-fPIC",
        "-std=c++17",
        "-O2",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi_value}",
        f"-DTORCH_EXTENSION_NAME={module_name}",
        "-lascendcl",
        "-ltorch_npu",
        "-ltorch",
        "-ltorch_cpu",
        "-ltorch_python",
        "-lc10",
        *ext.sources,
        "-o",
        ext_fullpath,
    ]
    cmd += [f"-I{d}" for d in include_dirs if d]
    cmd += [f"-L{d}" for d in lib_dirs if d]
    return cmd


def get_cmdclass():
    _, BuildExtension, _ = _load_torch_extension_tools()
    commands = {"build_py": _DereferencePackageDataBuildPy}
    if BuildExtension is None:
        return commands

    class AscendBuildExtension(BuildExtension):
        """torch BuildExtension + bisheng path for language="asc" extensions."""

        def build_extension(self, ext):
            if getattr(ext, "language", None) != "asc":
                super().build_extension(ext)
                return
            ext_fullpath = self.get_ext_fullpath(ext.name)
            os.makedirs(os.path.dirname(ext_fullpath), exist_ok=True)
            try:
                start = time.monotonic()
                self.spawn(_bisheng_compile_cmd(ext, ext_fullpath))
                elapsed = time.monotonic() - start
                print(f"[Ascend] Built {ext.name} in {elapsed:.1f}s", flush=True)
            except Exception as e:
                raise CompileError(str(e)) from e

    commands["build_ext"] = AscendBuildExtension
    return commands
