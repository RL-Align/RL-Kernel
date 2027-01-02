# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import runpy
import sys
from types import SimpleNamespace
from typing import Any

import pytest
import setuptools
import torch
from torch.utils import cpp_extension

from build_tools import extensions
from build_tools.extensions import _resolve_package_data_source, get_cmdclass


def _load_extension_config(
    monkeypatch,
    *,
    hip: str | None,
    env: dict[str, str] | None = None,
    capability: tuple[int, int] = (8, 0),
) -> list[dict[str, Any]]:
    captured: dict[str, Any] = {}

    def fake_setup(**kwargs: Any) -> None:
        captured.update(kwargs)

    def fake_extension(**kwargs: Any) -> dict[str, Any]:
        return kwargs

    monkeypatch.setattr(setuptools, "setup", fake_setup)
    monkeypatch.setattr(cpp_extension, "CUDAExtension", fake_extension)
    monkeypatch.setattr(torch.version, "hip", hip, raising=False)
    monkeypatch.delenv("TORCH_MUSA_ARCH_LIST", raising=False)
    monkeypatch.delenv("FORCE_MUSA", raising=False)
    if hasattr(torch, "musa"):
        monkeypatch.setattr(torch.musa, "is_available", lambda: False)
    monkeypatch.delenv("KERNEL_ALIGN_FORCE_SM90", raising=False)
    monkeypatch.delenv("KERNEL_ALIGN_DET_GEMM_SM90", raising=False)
    monkeypatch.delenv("KERNEL_ALIGN_DET_GEMM_TC", raising=False)
    monkeypatch.delenv("KERNEL_ALIGN_MOE_SM90", raising=False)
    monkeypatch.delenv("KERNEL_ALIGN_USE_FAST_MATH", raising=False)
    # Keep the default host-based gencode deterministic; tests opt into an arch
    # list explicitly via ``env``.
    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    for name, value in (env or {}).items():
        monkeypatch.setenv(name, value)
    if hip is None:
        monkeypatch.delenv("PYTORCH_ROCM_ARCH", raising=False)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    else:
        monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx942")

    runpy.run_path("setup.py", run_name=f"rl_kernel_setup_probe_{hip or 'cuda'}")
    return captured["ext_modules"]


def test_rocm_build_excludes_cuda_ipc_collective_and_driver(monkeypatch) -> None:
    (extension,) = _load_extension_config(monkeypatch, hip="test")

    assert "csrc/cuda/collectives/deterministic_collective.cu" not in extension["sources"]
    assert "csrc/rocm/collectives/deterministic_collective.hip" in extension["sources"]
    assert "-DKERNEL_ALIGN_WITH_ROCM" in extension["extra_compile_args"]["cxx"]
    assert "-DKERNEL_ALIGN_WITH_CUDA" not in extension["extra_compile_args"]["cxx"]
    assert "-lcuda" not in extension["extra_link_args"]


def test_cuda_build_keeps_existing_ipc_collective(monkeypatch) -> None:
    (extension,) = _load_extension_config(monkeypatch, hip=None)

    assert "csrc/cuda/collectives/deterministic_collective.cu" in extension["sources"]
    assert "-DKERNEL_ALIGN_WITH_CUDA" in extension["extra_compile_args"]["cxx"]
    assert "-DKERNEL_ALIGN_WITH_ROCM" not in extension["extra_compile_args"]["cxx"]
    assert "-lcuda" in extension["extra_link_args"]


ROPE_SM90_SOURCE = "csrc/cuda/rope/rope_sm90.cu"


def test_cuda_build_honors_torch_cuda_arch_list_over_host(monkeypatch) -> None:
    # A pre-existing -gencode suppresses BuildExtension's own TORCH_CUDA_ARCH_LIST
    # handling, so an SM80 builder targeting 12.0 must still emit sm_120 (not the
    # host's sm_80) and compile the SM90/SM120 RoPE source.
    (extension,) = _load_extension_config(
        monkeypatch, hip=None, env={"TORCH_CUDA_ARCH_LIST": "12.0"}, capability=(8, 0)
    )
    nvcc = extension["extra_compile_args"]["nvcc"]

    assert "-gencode=arch=compute_120,code=sm_120" in nvcc
    assert not any("sm_80" in flag for flag in nvcc)
    assert ROPE_SM90_SOURCE in extension["sources"]
    assert "-DKERNEL_ALIGN_WITH_ROPE" in extension["extra_compile_args"]["cxx"]


def test_cuda_build_named_arch_alias_drives_gencode_and_inclusion(monkeypatch) -> None:
    # A named alias mixed with a numeric target must expand for both -gencode and
    # the RoPE source-inclusion gate, overriding the SM86 build host.
    (extension,) = _load_extension_config(
        monkeypatch, hip=None, env={"TORCH_CUDA_ARCH_LIST": "8.6;Hopper"}, capability=(8, 6)
    )
    nvcc = extension["extra_compile_args"]["nvcc"]

    assert "-gencode=arch=compute_86,code=sm_86" in nvcc
    assert "-gencode=arch=compute_90,code=sm_90" in nvcc
    assert ROPE_SM90_SOURCE in extension["sources"]


def test_cuda_build_named_alias_ending_in_a_is_not_native(monkeypatch) -> None:
    # Aliases are words: "Ada" and "Volta" end in the letter 'a' but must NOT be
    # treated as the arch-native 'a' suffix (no sm_89a / sm_70a exist). Only a
    # numeric token like "9.0a" may request the native image.
    for alias, (maj, minr) in (("Ada", (8, 9)), ("Volta", (7, 0))):
        (extension,) = _load_extension_config(
            monkeypatch, hip=None, env={"TORCH_CUDA_ARCH_LIST": alias}, capability=(8, 6)
        )
        joined = " ".join(extension["extra_compile_args"]["nvcc"])
        arch = f"{maj}{minr}"
        assert f"-gencode=arch=compute_{arch},code=sm_{arch}" in joined
        # No arch-native image for a plain alias.
        assert f"sm_{arch}a" not in joined
        assert f"compute_{arch}a" not in joined


def test_cuda_build_preserves_plus_ptx(monkeypatch) -> None:
    # ``12.0+PTX`` must emit both the SASS image and a PTX (compute_120) image so
    # forward compatibility is not lost when we emit explicit -gencode flags.
    (extension,) = _load_extension_config(
        monkeypatch, hip=None, env={"TORCH_CUDA_ARCH_LIST": "12.0+PTX"}, capability=(8, 0)
    )
    nvcc = extension["extra_compile_args"]["nvcc"]
    assert "-gencode=arch=compute_120,code=sm_120" in nvcc
    assert "-gencode=arch=compute_120,code=compute_120" in nvcc


def test_force_sm90_native_restricted_to_hopper(monkeypatch) -> None:
    # WGMMA sources are Hopper-only: a multi-arch list must not emit sm_120a for
    # them, only the sm_90a native image.
    (extension,) = _load_extension_config(
        monkeypatch,
        hip=None,
        env={"KERNEL_ALIGN_FORCE_SM90": "1", "TORCH_CUDA_ARCH_LIST": "9.0;12.0"},
        capability=(9, 0),
    )
    nvcc = extension["extra_compile_args"]["nvcc"]
    assert "-gencode=arch=compute_90a,code=sm_90a" in nvcc
    assert not any("sm_120a" in flag for flag in nvcc)


def test_force_sm90_without_hopper_target_raises(monkeypatch) -> None:
    with pytest.raises(RuntimeError, match="KERNEL_ALIGN_FORCE_SM90 requires a build target"):
        _load_extension_config(
            monkeypatch,
            hip=None,
            env={"KERNEL_ALIGN_FORCE_SM90": "1", "TORCH_CUDA_ARCH_LIST": "12.0"},
            capability=(9, 0),
        )


def test_det_gemm_sm90_does_not_emit_plain_sm90(monkeypatch) -> None:
    # With KERNEL_ALIGN_DET_GEMM_SM90 the default plain-gencode branch must be
    # skipped (otherwise a plain sm_90 image collides with sm_90a in TMA ptxas).
    (extension,) = _load_extension_config(
        monkeypatch,
        hip=None,
        env={"KERNEL_ALIGN_DET_GEMM_SM90": "1", "TORCH_CUDA_ARCH_LIST": "9.0"},
        capability=(9, 0),
    )
    nvcc = extension["extra_compile_args"]["nvcc"]
    assert "-gencode=arch=compute_90a,code=sm_90a" in nvcc
    assert "-gencode=arch=compute_90,code=sm_90" not in nvcc


def test_cuda_build_preserves_arch_native_suffix(monkeypatch) -> None:
    # A plain build must keep the per-token arch-native ``a`` suffix: "9.0a" must
    # emit sm_90a, not be silently downgraded to plain sm_90.
    (extension,) = _load_extension_config(
        monkeypatch, hip=None, env={"TORCH_CUDA_ARCH_LIST": "9.0a"}, capability=(8, 0)
    )
    nvcc = extension["extra_compile_args"]["nvcc"]
    assert "-gencode=arch=compute_90a,code=sm_90a" in nvcc
    assert "-gencode=arch=compute_90,code=sm_90" not in nvcc


def test_det_gemm_tc_keeps_plain_images_for_other_arches(monkeypatch) -> None:
    # The TC kernel body is arch-guarded (`__CUDA_ARCH__ >= 900`), so pre-Hopper
    # targets keep a plain SASS fallback image for the other sources, while the
    # TC kernel itself is emitted as arch-native sm_90a.
    (extension,) = _load_extension_config(
        monkeypatch,
        hip=None,
        env={"KERNEL_ALIGN_DET_GEMM_SM90": "1", "TORCH_CUDA_ARCH_LIST": "8.6;9.0"},
        capability=(9, 0),
    )
    nvcc = extension["extra_compile_args"]["nvcc"]
    assert "-gencode=arch=compute_90a,code=sm_90a" in nvcc
    assert "-gencode=arch=compute_86,code=sm_86" in nvcc
    assert "-gencode=arch=compute_90,code=sm_90" not in nvcc


def test_det_gemm_tc_suppresses_pre_sm90_ptx(monkeypatch) -> None:
    # A +PTX pre-Hopper target keeps its plain sm_86 SASS but must NOT emit
    # compute_86 PTX: that PTX carries the empty arch-guarded TC body and JIT-ing
    # it on an SM90+ device would launch an empty kernel on aligned inputs.
    (extension,) = _load_extension_config(
        monkeypatch,
        hip=None,
        env={"KERNEL_ALIGN_DET_GEMM_SM90": "1", "TORCH_CUDA_ARCH_LIST": "8.6+PTX;9.0"},
        capability=(9, 0),
    )
    nvcc = extension["extra_compile_args"]["nvcc"]
    assert "-gencode=arch=compute_86,code=sm_86" in nvcc
    assert "-gencode=arch=compute_86,code=compute_86" not in nvcc
    assert "-gencode=arch=compute_90a,code=sm_90a" in nvcc


SM90_MOE_SOURCE = "csrc/cuda/moe/sm90_fused_moe_mlp.cu"


def test_default_cuda_build_excludes_sm90_moe(monkeypatch) -> None:
    (extension,) = _load_extension_config(monkeypatch, hip=None, capability=(9, 0))

    assert SM90_MOE_SOURCE not in extension["sources"]
    assert "-DRL_KERNEL_ENABLE_MOE_SM90" not in extension["extra_compile_args"]["cxx"]


def test_det_gemm_tc_does_not_bind_sm90_moe(monkeypatch) -> None:
    # det_gemm uses its own RL_KERNEL_ENABLE_DET_GEMM_TC macro (both the env and
    # the legacy alias); the sm90_moe_* bindings must not follow it, or ops.cpp
    # would reference symbols that are not compiled.
    (extension,) = _load_extension_config(
        monkeypatch, hip=None, env={"KERNEL_ALIGN_DET_GEMM_SM90": "1"}, capability=(9, 0)
    )

    nvcc = extension["extra_compile_args"]["nvcc"]
    cxx = extension["extra_compile_args"]["cxx"]
    assert "-DRL_KERNEL_ENABLE_DET_GEMM_TC" in nvcc
    assert "-DRL_KERNEL_ENABLE_DET_GEMM_TC" in cxx
    assert "-gencode=arch=compute_90,code=sm_90" not in nvcc
    # The SM90-wide macro must stay off, or the SM90 MoE code paths would compile.
    assert "-DRL_KERNEL_ENABLE_SM90" not in nvcc
    assert "-DRL_KERNEL_ENABLE_SM90" not in cxx
    assert SM90_MOE_SOURCE not in extension["sources"]
    assert "-DRL_KERNEL_ENABLE_MOE_SM90" not in cxx


def test_det_gemm_tc_requires_sm90_plus(monkeypatch) -> None:
    # The option name no longer implies SM90, so guard pre-SM90 targets instead
    # of letting nvcc fail on an invalid compute_80a/compute_89a gencode.
    with pytest.raises(RuntimeError, match="KERNEL_ALIGN_DET_GEMM_TC requires a build target"):
        _load_extension_config(
            monkeypatch, hip=None, env={"KERNEL_ALIGN_DET_GEMM_TC": "1"}, capability=(8, 9)
        )


def test_det_gemm_tc_uses_arch_list_for_cross_build(monkeypatch) -> None:
    # Cross-building 12.0 on an SM90 host must emit sm_120a, not sm_90a.
    (extension,) = _load_extension_config(
        monkeypatch,
        hip=None,
        env={"KERNEL_ALIGN_DET_GEMM_TC": "1", "TORCH_CUDA_ARCH_LIST": "12.0"},
        capability=(9, 0),
    )
    nvcc = extension["extra_compile_args"]["nvcc"]
    assert "-gencode=arch=compute_120a,code=sm_120a" in nvcc
    assert "-gencode=arch=compute_90a,code=sm_90a" not in nvcc
    assert "-DRL_KERNEL_ENABLE_DET_GEMM_TC" in nvcc


def test_det_gemm_tc_arch_list_requires_sm90_plus(monkeypatch) -> None:
    # The arch list drives the target check, so an SM90 host cross-building 8.0
    # must still be rejected instead of emitting an invalid compute_80a gencode.
    with pytest.raises(RuntimeError, match="KERNEL_ALIGN_DET_GEMM_TC requires a build target"):
        _load_extension_config(
            monkeypatch,
            hip=None,
            env={"KERNEL_ALIGN_DET_GEMM_TC": "1", "TORCH_CUDA_ARCH_LIST": "8.0"},
            capability=(9, 0),
        )


def test_moe_sm90_build_defines_det_gemm_tc(monkeypatch) -> None:
    # A MoE build still compiles the det_gemm kernel, so it must define the
    # det_gemm TC macro or det_gemm_sm90_compiled() returns False and breaks the
    # strict det_gemm SM90 backend.
    (extension,) = _load_extension_config(
        monkeypatch, hip=None, env={"KERNEL_ALIGN_MOE_SM90": "1"}, capability=(9, 0)
    )
    nvcc = extension["extra_compile_args"]["nvcc"]
    cxx = extension["extra_compile_args"]["cxx"]
    assert "-DRL_KERNEL_ENABLE_DET_GEMM_TC" in nvcc
    assert "-DRL_KERNEL_ENABLE_DET_GEMM_TC" in cxx
    assert "-DRL_KERNEL_ENABLE_MOE_SM90" in cxx
    assert SM90_MOE_SOURCE in extension["sources"]


def test_cuda_build_named_alias_ending_in_a_is_not_native(monkeypatch) -> None:
    # Aliases are words: "Ada" and "Volta" end in the letter 'a' but must NOT be
    # treated as the arch-native 'a' suffix (no sm_89a / sm_70a exist). Only a
    # numeric token like "9.0a" may request the native image.
    for alias, (maj, minr) in (("Ada", (8, 9)), ("Volta", (7, 0))):
        (extension,) = _load_extension_config(
            monkeypatch, hip=None, env={"TORCH_CUDA_ARCH_LIST": alias}, capability=(8, 6)
        )
        joined = " ".join(extension["extra_compile_args"]["nvcc"])
        arch = f"{maj}{minr}"
        assert f"-gencode=arch=compute_{arch},code=sm_{arch}" in joined
        # No arch-native image for a plain alias.
        assert f"sm_{arch}a" not in joined
        assert f"compute_{arch}a" not in joined


def test_cuda_build_preserves_plus_ptx(monkeypatch) -> None:
    (extension,) = _load_extension_config(
        monkeypatch, hip=None, env={"TORCH_CUDA_ARCH_LIST": "12.0+PTX"}, capability=(8, 0)
    )
    nvcc = extension["extra_compile_args"]["nvcc"]
    assert "-gencode=arch=compute_120,code=sm_120" in nvcc
    assert "-gencode=arch=compute_120,code=compute_120" in nvcc


def test_det_gemm_tc_keeps_pre_sm90_fallback_arch(monkeypatch) -> None:
    # The TC kernel body is arch-guarded (`__CUDA_ARCH__ >= 900`), so pre-Hopper
    # targets keep a plain SASS fallback image for the other sources alongside
    # the arch-native sm_120a; plain sm_120 is still not emitted (major 12 is a
    # native target).
    (extension,) = _load_extension_config(
        monkeypatch,
        hip=None,
        env={"KERNEL_ALIGN_DET_GEMM_TC": "1", "TORCH_CUDA_ARCH_LIST": "8.6;12.0"},
        capability=(9, 0),
    )
    nvcc = extension["extra_compile_args"]["nvcc"]
    assert "-gencode=arch=compute_120a,code=sm_120a" in nvcc
    assert "-gencode=arch=compute_86,code=sm_86" in nvcc
    assert "-gencode=arch=compute_120,code=sm_120" not in nvcc


def test_det_gemm_tc_with_force_sm90_restricts_to_hopper(monkeypatch) -> None:
    # FORCE_SM90 (wgmma sources) + DET_GEMM_TC on a 9.0;12.0 list must not add
    # sm_120a (which would force the Hopper-only wgmma sources onto sm_120a).
    (extension,) = _load_extension_config(
        monkeypatch,
        hip=None,
        env={
            "KERNEL_ALIGN_FORCE_SM90": "1",
            "KERNEL_ALIGN_DET_GEMM_TC": "1",
            "TORCH_CUDA_ARCH_LIST": "9.0;12.0",
        },
        capability=(9, 0),
    )
    nvcc = extension["extra_compile_args"]["nvcc"]
    assert "-gencode=arch=compute_90a,code=sm_90a" in nvcc
    assert "-gencode=arch=compute_120a,code=sm_120a" not in nvcc


def test_cuda_build_preserves_arch_native_suffix(monkeypatch) -> None:
    (extension,) = _load_extension_config(
        monkeypatch, hip=None, env={"TORCH_CUDA_ARCH_LIST": "9.0a"}, capability=(8, 0)
    )
    nvcc = extension["extra_compile_args"]["nvcc"]
    assert "-gencode=arch=compute_90a,code=sm_90a" in nvcc
    assert "-gencode=arch=compute_90,code=sm_90" not in nvcc


def test_force_sm90_native_restricted_to_hopper(monkeypatch) -> None:
    (extension,) = _load_extension_config(
        monkeypatch,
        hip=None,
        env={"KERNEL_ALIGN_FORCE_SM90": "1", "TORCH_CUDA_ARCH_LIST": "9.0;12.0"},
        capability=(9, 0),
    )
    nvcc = extension["extra_compile_args"]["nvcc"]
    assert "-gencode=arch=compute_90a,code=sm_90a" in nvcc
    assert not any("sm_120a" in flag for flag in nvcc)


def test_force_sm90_without_hopper_target_raises(monkeypatch) -> None:
    with pytest.raises(RuntimeError, match="KERNEL_ALIGN_FORCE_SM90 requires a build target"):
        _load_extension_config(
            monkeypatch,
            hip=None,
            env={"KERNEL_ALIGN_FORCE_SM90": "1", "TORCH_CUDA_ARCH_LIST": "12.0"},
            capability=(9, 0),
        )


def test_moe_sm90_build_compiles_only_sm90a(monkeypatch) -> None:
    (extension,) = _load_extension_config(
        monkeypatch, hip=None, env={"KERNEL_ALIGN_MOE_SM90": "1"}, capability=(9, 0)
    )
    nvcc = extension["extra_compile_args"]["nvcc"]

    assert SM90_MOE_SOURCE in extension["sources"]
    assert "-DRL_KERNEL_ENABLE_MOE_SM90" in nvcc
    assert "-DRL_KERNEL_ENABLE_MOE_SM90" in extension["extra_compile_args"]["cxx"]
    assert "-gencode=arch=compute_90a,code=sm_90a" in nvcc
    # A plain compute_90 pass would also compile the WGMMA/TMA PTX and fail ptxas.
    assert "-gencode=arch=compute_90,code=sm_90" not in nvcc


def test_moe_sm90_build_rejects_non_hopper(monkeypatch) -> None:
    with pytest.raises(RuntimeError, match="KERNEL_ALIGN_MOE_SM90=1 requires an SM90"):
        _load_extension_config(
            monkeypatch, hip=None, env={"KERNEL_ALIGN_MOE_SM90": "1"}, capability=(8, 0)
        )


def test_rocm_build_excludes_sm90_moe(monkeypatch) -> None:
    (extension,) = _load_extension_config(
        monkeypatch, hip="test", env={"KERNEL_ALIGN_MOE_SM90": "1"}
    )

    assert SM90_MOE_SOURCE not in extension["sources"]
    assert "-DRL_KERNEL_ENABLE_MOE_SM90" not in extension["extra_compile_args"]["cxx"]


@pytest.mark.parametrize("hip", [None, "test"])
def test_fast_math_is_rejected_on_cuda_and_rocm(monkeypatch, hip) -> None:
    with pytest.raises(RuntimeError, match="KERNEL_ALIGN_USE_FAST_MATH"):
        _load_extension_config(monkeypatch, hip=hip, env={"KERNEL_ALIGN_USE_FAST_MATH": "1"})


def test_force_musa_enables_cross_compile_without_visible_device(monkeypatch) -> None:
    fake_torch = SimpleNamespace(musa=SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch_musa", SimpleNamespace())
    monkeypatch.setenv("FORCE_MUSA", "1")
    monkeypatch.delenv("TORCH_MUSA_ARCH_LIST", raising=False)

    assert extensions._musa_build_available(fake_torch)


def test_package_data_json_links_resolve_to_real_content(tmp_path) -> None:
    target = tmp_path / "configs" / "profile.json"
    target.parent.mkdir()
    target.write_text('{"name": "profile"}\n', encoding="utf-8")
    source = tmp_path / "rl_engine" / "profile.json"
    source.parent.mkdir()
    source.symlink_to("../configs/profile.json")

    assert _resolve_package_data_source(source, project_root=tmp_path) == target

    source.unlink()
    source.write_text("../configs/profile.json", encoding="utf-8")
    assert _resolve_package_data_source(source, project_root=tmp_path) == target


def test_package_data_real_json_is_not_reinterpreted(tmp_path) -> None:
    source = tmp_path / "rl_engine" / "profile.json"
    source.parent.mkdir()
    source.write_text('{"name": "profile"}\n', encoding="utf-8")

    assert _resolve_package_data_source(source, project_root=tmp_path) == source
    assert "build_py" in get_cmdclass()


def test_cuda_build_accepts_native_token(monkeypatch) -> None:
    # TORCH_CUDA_ARCH_LIST=native is a valid PyTorch token; it must resolve to
    # the build host instead of raising at configure time.
    (extension,) = _load_extension_config(
        monkeypatch, hip=None, env={"TORCH_CUDA_ARCH_LIST": "native"}, capability=(9, 0)
    )
    joined = " ".join(extension["extra_compile_args"]["nvcc"])
    assert "-gencode=arch=compute_90,code=sm_90" in joined


def test_det_gemm_tc_with_moe_sm90_restricts_to_hopper(monkeypatch) -> None:
    # KERNEL_ALIGN_DET_GEMM_TC + KERNEL_ALIGN_MOE_SM90 on a multi-arch list must
    # restrict the tensor-core gencode to Hopper: the MoE wgmma PTX is
    # unconditional and fails ptxas for sm_100a/sm_120a.
    (extension,) = _load_extension_config(
        monkeypatch,
        hip=None,
        env={
            "KERNEL_ALIGN_DET_GEMM_TC": "1",
            "KERNEL_ALIGN_MOE_SM90": "1",
            "TORCH_CUDA_ARCH_LIST": "9.0;12.0",
        },
        capability=(9, 0),
    )
    nvcc = extension["extra_compile_args"]["nvcc"]
    joined = " ".join(nvcc)
    assert "-gencode=arch=compute_90a,code=sm_90a" in joined
    assert "sm_120a" not in joined and "sm_100a" not in joined
    assert "-gencode=arch=compute_120,code=sm_120" not in nvcc
