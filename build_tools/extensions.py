# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import importlib.util
import os
import shlex
import sysconfig
import warnings
from distutils.errors import CompileError
from distutils.spawn import find_executable
from pathlib import Path

from setuptools import Extension
from setuptools.command.build_py import build_py as _BuildPy

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

_NVCC_ENV_FLAG_VARS = ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")
_EXTERNAL_NVCC_FLAG_VARS = (*_NVCC_ENV_FLAG_VARS, "TORCH_NVCC_FLAGS", "PYTORCH_NVCC")
_RELAXED_MATH_VALUE_FLAGS = {
    "ftz": {"true", "1"},
    "prec-div": {"false", "0"},
    "prec-sqrt": {"false", "0"},
}
_EXACT_MATH_VALUES = {
    "ftz": "false",
    "prec-div": "true",
    "prec-sqrt": "true",
}
_NVCC_OPTIONS_FILE_FLAGS = {"optf", "options-file"}


def _nvcc_flag_tokens(text: str) -> list[str]:
    """Split external flags using whitespace and TORCH_NVCC_FLAGS separators."""

    lexer = shlex.shlex(text, posix=True)
    lexer.whitespace_split = True
    lexer.whitespace += ";"
    lexer.commenters = ""
    words = list(lexer)
    tokens: list[str] = []
    for word in words:
        tokens.append(word)
        pieces = word.replace(";", " ").split()
        if len(pieces) > 1:
            tokens.extend(pieces)
    return tokens


def _tokens_relax_math(tokens: list[str], *, require_fmad_false: bool = False) -> str | None:
    """Return the first token that relaxes FP32 math or cannot be verified."""

    for index, flag in enumerate(tokens):
        if flag.startswith("@"):
            return f"{flag} (options file cannot be checked)"
        if not flag.startswith("-"):
            continue
        name, has_value, value = flag.lstrip("-").partition("=")
        if name in _NVCC_OPTIONS_FILE_FLAGS:
            return f"{flag} (options file cannot be checked)"
        if name == "use_fast_math":
            return flag
        relaxed_values = _RELAXED_MATH_VALUE_FLAGS.get(name)
        exact_value = _EXACT_MATH_VALUES.get(name)
        if require_fmad_false and name == "fmad":
            relaxed_values, exact_value = {"true", "1"}, "false"
        if relaxed_values is None:
            continue
        spelled = flag
        if not has_value:
            value = tokens[index + 1] if index + 1 < len(tokens) else ""
            if not value or value.startswith("-"):
                return f"{flag} without a value"
            spelled = f"{flag} {value}"
        normalized = value.lower()
        if normalized in relaxed_values:
            return spelled
        if normalized != exact_value:
            return f"{spelled} with an unsupported value"
    return None


def _nvcc_command_relaxation(command: str, *, require_fmad_false: bool) -> str | None:
    """Check direct compiler arguments and flags set in the compiler's environment."""

    tokens = shlex.split(command)
    for token in tokens:
        name, sep, value = token.partition("=")
        if not sep or name not in _NVCC_ENV_FLAG_VARS:
            continue
        if "$" in value or "`" in value:
            return f"{name} with an expansion that cannot be checked"
        relaxed = _tokens_relax_math(
            _nvcc_flag_tokens(value), require_fmad_false=require_fmad_false
        )
        if relaxed is not None:
            return f"{name} containing {relaxed}"
    return _tokens_relax_math(tokens, require_fmad_false=require_fmad_false)


def _relaxed_math_reason(*, require_fmad_false: bool = False) -> str | None:
    """Describe external NVCC math flags; fail closed when they cannot be checked."""
    for name in _EXTERNAL_NVCC_FLAG_VARS:
        try:
            value = os.environ.get(name, "")
            if name == "PYTORCH_NVCC":
                relaxed = _nvcc_command_relaxation(value, require_fmad_false=require_fmad_false)
            else:
                relaxed = _tokens_relax_math(
                    _nvcc_flag_tokens(value), require_fmad_false=require_fmad_false
                )
        except ValueError as exc:
            return f"{name} cannot be parsed ({exc})"
        if relaxed is not None:
            return f"{name} contains {relaxed}"
    return None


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
        and (torch.musa.is_available() or bool(os.environ.get("TORCH_MUSA_ARCH_LIST", "").strip()))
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
        use_fast_math = envs.env_flag(envs.KERNEL_ALIGN_USE_FAST_MATH)
        relaxed_reason = None if is_rocm else _relaxed_math_reason()
        relaxed_math_env = relaxed_reason is not None
        if relaxed_math_env:
            warnings.warn(
                f"External NVCC flags relax FP32 math or cannot be checked ({relaxed_reason}). "
                "Disabling the joint-attention softmax CUDA bit reference, attn-out bias GEMM, "
                "txt-in RMSNorm linear, latent normalization, and MLP up GEMM+GELU native "
                "bindings.",
                RuntimeWarning,
                stacklevel=2,
            )
        cuda_sources = [
            "csrc/bindings/ops.cpp",
            "csrc/cuda/logprob/fused_logp_kernel.cu",
            "csrc/cuda/logprob/deterministic_logp_kernel.cu",
            "csrc/cuda/gemm/det_gemm_kernel.cu",
            "csrc/cuda/norm/rmsnorm.cu",
            "csrc/cuda/activation/activation.cu",
            "csrc/cuda/attention/deterministic_attention.cu",
        ]
        adaln_cuda_enabled = not is_rocm and not envs.env_flag(envs.KERNEL_ALIGN_USE_FAST_MATH)
        strict_cuda_math = not is_rocm and not use_fast_math and not relaxed_math_env
        mlp_up_gemm_gelu_enabled = False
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
            cuda_sources.append("csrc/cuda/rope/multi_axis_rope.cu")
            # CUDA IPC and the fixed-tree collective implementation are not
            # part of the ROCm extension.
            if adaln_cuda_enabled:
                cuda_sources.append("csrc/cuda/norm/adaln_modulation.cu")
            cuda_sources.append("csrc/cuda/collectives/deterministic_collective.cu")
            cuda_sources.extend(
                [
                    "csrc/cuda/model_specific/qwenimage/det_linear.cu",
                    "csrc/cuda/model_specific/qwenimage/token_sum.cu",
                    "csrc/cuda/model_specific/qwenimage/latent_pack_unpack.cu",
                    "csrc/cuda/model_specific/qwenimage/attn_out.cu",
                ]
            )
            # The issue #386 CUDA bit reference must never inherit fast-math.
            # When fast-math is requested for other kernels, leave these
            # symbols out so registry fallback remains explicit and truthful.
            if strict_cuda_math:
                cuda_sources.append("csrc/cuda/norm/latent_normalize.cu")
                cuda_sources.append("csrc/cuda/gemm/attn_out_bias_gemm.cu")
                cuda_sources.append("csrc/cuda/norm/txt_in_rmsnorm_linear.cu")
                cuda_sources.append("csrc/cuda/attention/joint_attn_softmax.cu")
            # This source contains NVIDIA PTX (cp.async, ldmatrix, and mma.sync).
            # The ROCm dispatcher falls back to PyTorch SDPA for this operator.
            cuda_sources.append("csrc/cuda/attention/prefix_shared_attention.cu")
            # Same reason: NVIDIA PTX (cp.async, ldmatrix, mma.sync, and the Hopper
            # TMA + wgmma block). The ROCm dispatcher uses the Triton backend for
            # this operator; mlp_down_gemm.cu is deliberately absent from the ROCm
            # source list, and csrc/bindings/ops.cpp guards its bindings to match.
            cuda_sources.append("csrc/cuda/gemm/mlp_down_gemm.cu")
            # Same reason: NVIDIA PTX (cp.async, ldmatrix, mma.sync, and the MLP
            # up + GELU epilogue's fp32 tree and gate). The ROCm dispatcher uses
            # the Triton backend for this operator; mlp_up_gemm_gelu.cu is
            # deliberately absent from the ROCm source list, and
            # csrc/bindings/ops.cpp guards its bindings to match.
            # Its contract pins tanhf (the operator's single transcendental, held
            # to ~2 ulp) and a non-flushing fp32 tree, so fast-math's __tanhf and
            # -ftz=true break byte equality. Leave the symbols out under relaxed
            # math; the Triton backend serves the mma contract and the fp32
            # reference the tree, and the same define hides the bindings.
            mlp_up_gemm_gelu_enabled = strict_cuda_math
            if mlp_up_gemm_gelu_enabled:
                cuda_sources.append("csrc/cuda/gemm/mlp_up_gemm_gelu.cu")

        nvcc_flags = ["-O3", "-Xfatbin", "-compress-all"]
        if use_fast_math:
            nvcc_flags.append("--use_fast_math")
        if not is_rocm:
            cc_major, cc_minor = torch.cuda.get_device_capability()
            enable_sm90 = os.environ.get("KERNEL_ALIGN_FORCE_SM90") == "1"
            if not enable_sm90:
                # SM90 build emits 90a below; mixing plain compute_90 breaks TMA ptxas.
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
        cxx_flags = ["-O3", "-std=c++17", platform_define]
        if adaln_cuda_enabled:
            cxx_flags.append("-DRLK_ADALN_CUDA_ENABLED")
        if strict_cuda_math:
            cxx_flags.append("-DKERNEL_ALIGN_WITH_LATENT_NORMALIZE")
            cxx_flags.append("-DKERNEL_ALIGN_WITH_ATTN_OUT_BIAS_GEMM")
            cxx_flags.append("-DKERNEL_ALIGN_WITH_JOINT_ATTN_SOFTMAX")
        if mlp_up_gemm_gelu_enabled:
            cxx_flags.append("-DKERNEL_ALIGN_WITH_MLP_UP_GEMM_GELU")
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
                # MLP up projection + tanh GELU TMA + wgmma path
                # (contract mlp-up-gemm-gelu-mma).
                "csrc/cuda/gemm/mlp_up_gemm_gelu_sm90.cu",
                # MLP down projection TMA + wgmma path (contract mlp-down-gemm-mma).
                "csrc/cuda/gemm/mlp_down_gemm_sm90.cu",
            ]
            # Fast-math's ftz forms change the pinned wgmma epilogue too; skip
            # the source when the strict-math tree source above is excluded.
            if not mlp_up_gemm_gelu_enabled:
                sm90_srcs = [s for s in sm90_srcs if s != "csrc/cuda/gemm/mlp_up_gemm_gelu_sm90.cu"]
            enable_sm90 = envs.env_flag(envs.KERNEL_ALIGN_FORCE_SM90)
            present_sm90 = [s for s in sm90_srcs if os.path.exists(s)]
            if enable_sm90 and present_sm90:
                tma_arch = f"{cc_major}{cc_minor}a"  # WGMMA/TMA require the arch-native 'a' variant
                cuda_sources.extend(present_sm90)
                nvcc_flags.append(f"-gencode=arch=compute_{tma_arch},code=sm_{tma_arch}")
                cxx_flags.append("-DKERNEL_ALIGN_WITH_SM90")
                if "-lcuda" not in extra_link_args:
                    extra_link_args.append("-lcuda")

            # det_gemm SM90 (mma.sync + TMA) path: independent of the fused_logp
            # SM90 sources, which currently fail ptxas on CUDA 12.4 (shared::cta in
            # the shared tma_utils.cuh). det_gemm uses its own gemm/det_gemm_tma.cuh.
            enable_det_gemm_sm90 = os.environ.get("KERNEL_ALIGN_DET_GEMM_SM90") == "1"
            if enable_det_gemm_sm90:
                tma_arch = f"{cc_major}{cc_minor}a"
                arch_flag = f"-gencode=arch=compute_{tma_arch},code=sm_{tma_arch}"
                if arch_flag not in nvcc_flags:
                    nvcc_flags.append(arch_flag)
                if "-lcuda" not in extra_link_args:
                    extra_link_args.append("-lcuda")
                nvcc_flags.append("-DRL_KERNEL_ENABLE_SM90")
                cxx_flags.append("-DRL_KERNEL_ENABLE_SM90")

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

    # Independent binding keeps timestep's strict FP32 flags separate from
    # optional fast-math settings used by other operators.
    if not is_rocm and torch.cuda.is_available():
        timestep_math_reason = _relaxed_math_reason(require_fmad_false=True)
        if timestep_math_reason is not None:
            warnings.warn(
                f"External NVCC flags relax timestep FP32 math or cannot be checked "
                f"({timestep_math_reason}); the timestep CUDA extension is left out "
                "of this build.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            extensions.append(
                GpuExtension(
                    name="rl_engine._timestep_cuda",
                    sources=["csrc/cuda/embedding/timestep_embed_mlp.cu"],
                    extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "--fmad=false"]},
                    extra_link_args=torch_rpath,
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


def _bisheng_compile_cmd(ext, ext_fullpath):
    """Single-command bisheng build for an Ascend C extension (see op-plugin example)."""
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
        import subprocess
        import tempfile

        build_temp = tempfile.mkdtemp(prefix="rl_kernel_ascend_")
        objects = []
        for src in ext.sources:
            src = str(src)
            obj = os.path.join(build_temp, Path(src).name + ".o")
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
            subprocess.check_call(src_cmd)
            objects.append(obj)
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
                self.spawn(_bisheng_compile_cmd(ext, ext_fullpath))
            except Exception as e:
                raise CompileError(str(e)) from e

    commands["build_ext"] = AscendBuildExtension
    return commands
