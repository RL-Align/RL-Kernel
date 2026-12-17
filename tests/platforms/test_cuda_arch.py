# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CPU tests for rl_engine.platforms.cuda_arch (no GPU needed)."""

from __future__ import annotations

import struct

import pytest
import torch

from rl_engine.platforms import cuda_arch
from rl_engine.platforms.cuda_arch import (
    BinaryArchs,
    CudaArch,
    current_arch,
    estimate_matmul_smem_bytes,
    fit_triton_config,
    make_arch,
    max_num_stages,
    parse_cc,
    parse_fatbin_archs,
    requires_arch,
    requires_hopper,
)

pytestmark = pytest.mark.unit

SM90 = make_arch(9, 0)
SM100 = make_arch(10, 0)
SM103 = make_arch(10, 3)
SM120 = make_arch(12, 0)
SM121 = make_arch(12, 1)
SM80 = make_arch(8, 0)


@pytest.fixture(autouse=True)
def _no_force_cc(monkeypatch):
    monkeypatch.delenv(cuda_arch.FORCE_CC_ENV, raising=False)


def test_families_and_smem_table():
    assert (SM90.family, SM90.max_smem_optin_bytes) == ("hopper", 232448)
    assert (SM100.family, SM100.max_smem_optin_bytes) == ("blackwell_dc", 232448)
    assert (SM103.family, SM103.max_smem_optin_bytes) == ("blackwell_dc", 232448)
    assert (SM120.family, SM120.max_smem_optin_bytes) == ("blackwell_consumer", 101376)
    assert (SM121.family, SM121.max_smem_optin_bytes) == ("blackwell_consumer", 101376)
    # Not in the table and no device: the no-opt-in default.
    assert (SM80.family, SM80.max_smem_optin_bytes) == ("other", 49152)
    assert make_arch(8, 6, queried_smem_optin=101376).max_smem_optin_bytes == 101376
    assert SM103.cc == 103 and SM103.sm == "sm_103" and SM120.capability == (12, 0)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("12.0", (12, 0)),
        ("12,1", (12, 1)),
        ("120", (12, 0)),
        ("sm_120", (12, 0)),
        ("sm_90a", (9, 0)),
        ("103", (10, 3)),
        ("sm_100f", (10, 0)),
        ("9", (9, 0)),
        ("90", (9, 0)),
        ("86", (8, 6)),
    ],
)
def test_parse_cc(text, expected):
    assert parse_cc(text) == expected


@pytest.mark.parametrize("text", ["blackwell", "10", "12", "sm_12", ""])
def test_parse_cc_rejects_garbage_and_ambiguous_two_digits(text):
    with pytest.raises(ValueError, match="cannot parse CUDA compute capability"):
        parse_cc(text)


def test_current_arch_env_override_without_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert current_arch() is None
    monkeypatch.setenv(cuda_arch.FORCE_CC_ENV, "12.0")
    arch = current_arch()
    assert arch is not None and arch.is_simulated
    assert (arch.cc, arch.family, arch.max_smem_optin_bytes) == (120, "blackwell_consumer", 101376)
    monkeypatch.setenv(cuda_arch.FORCE_CC_ENV, "not-a-cc")
    with pytest.raises(ValueError):
        current_arch()


def test_current_arch_from_mocked_device(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (10, 3))
    arch = current_arch()
    assert arch is not None and not arch.is_simulated
    assert (arch.cc, arch.family, arch.max_smem_optin_bytes) == (103, "blackwell_dc", 232448)


def test_current_arch_is_none_on_rocm(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", "6.4")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert current_arch() is None


def test_requirements():
    hopper = requires_hopper(reason="sm_90a")
    assert hopper.allows(SM90)
    assert not hopper.allows(SM103) and not hopper.allows(SM120)
    assert "sm_90a" in hopper.check(SM120, binary_probe=lambda m, a: None)

    sm90_plus = requires_arch(min_cc=90)
    assert [sm90_plus.allows(a) for a in (SM80, SM90, SM103, SM120)] == [False, True, True, True]
    only_103 = requires_arch(ccs=(103,))
    assert only_103.allows(SM103) and not only_103.allows(SM100)
    dc = requires_arch(families=("blackwell_dc",), max_cc=100)
    assert dc.allows(SM100) and not dc.allows(SM103)
    with pytest.raises(ValueError):
        requires_arch(families=("ampere",))


def test_requirement_binary_probe():
    rule = requires_arch(binary_modules=("rl_engine._C",))
    assert rule.check(SM120, binary_probe=lambda m, a: None) is None  # unknown -> keep
    assert rule.check(SM120, binary_probe=lambda m, a: True) is None
    reason = rule.check(SM120, binary_probe=lambda m, a: False)
    assert reason is not None and "rl_engine._C" in reason and "sm_120" in reason


def test_binary_archs_forward_compatibility():
    sass90 = BinaryArchs(sass=frozenset({90}))
    assert sass90.runs_on(SM90)
    assert not sass90.runs_on(SM103) and not sass90.runs_on(SM120)
    sass120 = BinaryArchs(sass=frozenset({120}))
    assert sass120.runs_on(SM120) and sass120.runs_on(SM121) and not sass120.runs_on(SM103)
    assert not BinaryArchs(sass=frozenset({121})).runs_on(SM120)
    ptx90 = BinaryArchs(ptx=frozenset({90}))
    assert ptx90.runs_on(SM90) and ptx90.runs_on(SM120) and not ptx90.runs_on(SM80)


def _fatbin(entries):
    """Synthetic fatbin container: [(kind, arch, payload_len[, flags])]."""

    body = b""
    for kind, arch, payload, *flags in entries:
        header = bytearray(64)
        struct.pack_into("<HHIQ", header, 0, kind, 0x101, 64, payload)
        struct.pack_into("<I", header, 28, arch)
        struct.pack_into("<Q", header, 40, flags[0] if flags else 0x11)
        body += bytes(header) + b"\0" * payload
    return struct.pack("<IHHQ", 0xBA55ED50, 1, 16, len(body)) + body


def test_parse_fatbin_archs_synthetic():
    blob = b"\0" * 8 + _fatbin([(2, 90, 24), (1, 90, 40)]) + _fatbin([(2, 120, 8)])
    archs = parse_fatbin_archs(blob)
    assert archs == BinaryArchs(sass=frozenset({90, 120}), ptx=frozenset({90}))
    assert parse_fatbin_archs(b"\0" * 64) is None


# Entry flags as written by the CUDA 13.5 fatbinary for plain / ``a`` / ``f``
# targets; 0x1000000 marks the sm_100+ cubin layout, 0x8000 zstd compression.
_ELF, _PTX = 2, 1
_REAL_ENTRIES = [
    (_ELF, 90, 8, 0x11),  # sm_90
    (_ELF, 90, 8, 0x100011),  # sm_90a
    (_ELF, 100, 8, 0x1000011),  # sm_100
    (_ELF, 100, 8, 0x1108011),  # sm_100a, compressed
    (_ELF, 100, 8, 0x1200011),  # sm_100f
    (_ELF, 120, 8, 0x1100011),  # sm_120a
    (_PTX, 90, 8, 0x100011),  # compute_90a
    (_PTX, 120, 8, 0x8011),  # compute_120, compressed
    (_PTX, 100, 8, 0x200011),  # compute_100f
]


def test_parse_fatbin_archs_splits_specific_and_family_entries():
    archs = parse_fatbin_archs(_fatbin(_REAL_ENTRIES))
    assert archs == BinaryArchs(
        sass=frozenset({90, 100}),
        ptx=frozenset({120}),
        sass_family=frozenset({100}),
        ptx_family=frozenset({100}),
        sass_specific=frozenset({90, 100, 120}),
        ptx_specific=frozenset({90}),
    )
    assert archs.describe() == {
        "sass": ["sm_90", "sm_90a", "sm_100", "sm_100a", "sm_100f", "sm_120a"],
        "ptx": ["compute_90a", "compute_100f", "compute_120"],
    }


@pytest.mark.parametrize(
    "field_name,code,runs",
    [
        # arch-specific: exactly the compute capability (the sm_100a-on-SM103 case)
        ("sass_specific", 100, [SM100]),
        ("sass_specific", 90, [SM90]),
        ("ptx_specific", 90, [SM90]),
        ("sass_specific", 120, [SM120]),
        # family-specific: same major, minor not below the target, PTX included
        ("sass_family", 100, [SM100, SM103]),
        ("sass_family", 103, [SM103]),
        ("ptx_family", 100, [SM100, SM103]),
        ("ptx_family", 120, [SM120, SM121]),
        # plain code is unchanged
        ("sass", 100, [SM100, SM103]),
        ("ptx", 100, [SM100, SM103, SM120, SM121]),
    ],
)
def test_binary_archs_specific_and_family_rules(field_name, code, runs):
    archs = BinaryArchs(**{field_name: frozenset({code})})
    assert not archs.is_empty
    every = [SM80, SM90, SM100, SM103, SM120, SM121]
    assert [a.sm for a in every if archs.runs_on(a)] == [a.sm for a in runs]


def _elf_with_section(name, payload):
    """Minimal ELF64 file holding one named section plus its string table."""

    strtab = b"\0" + name.encode() + b"\0.shstrtab\0"
    data_off = 64
    str_off = data_off + len(payload)
    sh_off = str_off + len(strtab)
    ident = bytearray(64)
    ident[:7] = b"\x7fELF\x02\x01\x01"
    struct.pack_into("<Q", ident, 0x28, sh_off)
    struct.pack_into("<HHH", ident, 0x3A, 64, 3, 2)

    def section(name_off, offset, size):
        return struct.pack("<IIQQQQIIQQ", name_off, 1, 0, 0, offset, size, 0, 0, 1, 0)

    table = section(0, 0, 0)
    table += section(1, data_off, len(payload))
    table += section(len(name) + 2, str_off, len(strtab))
    return bytes(ident) + payload + strtab + table


@pytest.mark.parametrize(
    "flags,on_100,on_103",
    [(0x1100011, True, False), (0x1000011, True, True), (0x1200011, True, True)],
    ids=["sm_100a", "sm_100", "sm_100f"],
)
def test_module_probe_end_to_end_on_sm103(tmp_path, monkeypatch, flags, on_100, on_103):
    path = tmp_path / "_C.so"
    path.write_bytes(_elf_with_section(".nv_fatbin", _fatbin([(_ELF, 100, 16, flags)])))
    monkeypatch.setattr(cuda_arch, "module_binary_path", lambda name: str(path))
    assert cuda_arch.module_binary_runs_on("rl_engine._C", SM100) is on_100
    assert cuda_arch.module_binary_runs_on("rl_engine._C", SM103) is on_103


def test_module_binary_probe_unknown_module_gives_no_verdict():
    assert cuda_arch.module_binary_runs_on("rl_engine_no_such_ext._C", SM120) is None
    # A pure-Python module has no fatbin either.
    assert cuda_arch.module_binary_runs_on("rl_engine.platforms.cuda_arch", SM120) is None


def test_estimate_matches_upper_bound_model():
    # 128x128x64 bf16: 32 KiB per stage.
    assert estimate_matmul_smem_bytes(128, 128, 64, 3, 2) == 3 * 32768
    assert estimate_matmul_smem_bytes(128, 128, 64, 0, 2) == 32768
    assert estimate_matmul_smem_bytes(64, 64, 32, 2, 4, extra_bytes=100) == 2 * 16384 + 100
    with pytest.raises(ValueError):
        estimate_matmul_smem_bytes(0, 64, 32, 2, 2)


def test_max_num_stages():
    assert max_num_stages(32768, SM120) == 3  # 101376 // 32768
    assert max_num_stages(32768, SM90) == 7
    assert max_num_stages(32768, SM120, extra_bytes=40000) == 1
    assert max_num_stages(200000, SM120) == 0
    assert max_num_stages(1024, budget_bytes=4096) == 4


def test_fit_is_noop_when_config_fits():
    for arch in (SM90, SM103, SM120):
        cfg = fit_triton_config(64, 64, 32, 3, 2, arch=arch)
        assert not cfg.changed
        assert (cfg.block_m, cfg.block_n, cfg.block_k, cfg.num_stages) == (64, 64, 32, 3)


def test_fit_clamps_stages_first_on_sm120_only():
    # 128x256x64 bf16 = 48 KiB/stage; 4 stages = 192 KiB fits SM90, not SM120.
    on_sm90 = fit_triton_config(128, 256, 64, 4, 2, arch=SM90)
    assert not on_sm90.changed and on_sm90.smem_bytes == 196608
    on_sm120 = fit_triton_config(128, 256, 64, 4, 2, arch=SM120)
    assert on_sm120.changed
    assert (on_sm120.block_m, on_sm120.block_n, on_sm120.block_k) == (128, 256, 64)
    assert on_sm120.num_stages == 2 and on_sm120.smem_bytes <= 101376
    assert on_sm120.as_kwargs()["num_stages"] == 2


def test_fit_shrinks_tiles_after_stages_and_respects_families():
    # head-dim-256-like operand tiles: 64x256 + 256x128 fp32 does not fit in one stage.
    cfg = fit_triton_config(64, 128, 256, 2, 4, arch=SM120, min_stages=1)
    assert cfg.changed and cfg.num_stages == 1 and cfg.smem_bytes <= 101376
    # BLOCK_K sets the accumulation order: the default fit halves N and M only.
    assert (cfg.block_m, cfg.block_n, cfg.block_k) == (32, 64, 256)
    opted_in = fit_triton_config(
        64, 128, 256, 2, 4, arch=SM120, min_stages=1, shrink=("k", "n", "m")
    )
    assert (opted_in.block_m, opted_in.block_n, opted_in.block_k) == (64, 128, 128)
    assert opted_in.smem_bytes <= 101376
    untouched = fit_triton_config(64, 128, 256, 2, 4, arch=SM90, families=("blackwell_consumer",))
    assert not untouched.changed
    stages_only = fit_triton_config(128, 128, 64, 4, 2, arch=SM120, shrink=())
    assert stages_only.num_stages == 3 and stages_only.block_k == 64
    with pytest.raises(ValueError):
        fit_triton_config(256, 256, 256, 1, 4, arch=SM120, shrink=())


@pytest.mark.parametrize("arch", [SM90, SM103, SM120], ids=["sm90", "sm103", "sm120"])
def test_default_fit_never_changes_block_k(arch):
    fitted = 0
    for block_m in (16, 64, 128, 256):
        for block_n in (16, 64, 128, 256):
            for block_k in (16, 64, 256, 1024):
                for num_stages in (1, 3, 6):
                    for dtype_bytes in (2, 4):
                        try:
                            cfg = fit_triton_config(
                                block_m, block_n, block_k, num_stages, dtype_bytes, arch=arch
                            )
                        except ValueError:
                            continue  # would need a smaller BLOCK_K than the default allows
                        fitted += 1
                        assert cfg.block_k == block_k
    assert fitted > 0


def test_fit_needing_a_smaller_block_k_fails_unless_k_is_opted_in():
    # 16x16 tiles cannot shrink further, so only BLOCK_K could make this fit.
    with pytest.raises(ValueError, match="cannot fit"):
        fit_triton_config(16, 16, 4096, 1, 4, arch=SM120)
    with pytest.raises(ValueError, match="cannot fit"):
        fit_triton_config(16, 16, 4096, 1, 4, arch=SM120, shrink=())
    cfg = fit_triton_config(16, 16, 4096, 1, 4, arch=SM120, shrink=("k",))
    assert (cfg.block_m, cfg.block_n, cfg.block_k) == (16, 16, 512)
    assert cfg.smem_bytes <= 101376


def test_fit_without_cuda_arch_is_identity(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cfg = fit_triton_config(128, 256, 64, 4, 2)
    assert not cfg.changed and cfg.budget_bytes is None


def test_fit_uses_forced_cc(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv(cuda_arch.FORCE_CC_ENV, "12.0")
    cfg = fit_triton_config(128, 256, 64, 4, 2)
    assert cfg.changed and cfg.budget_bytes == 101376


def test_cuda_arch_rejects_bad_family():
    with pytest.raises(ValueError):
        CudaArch(major=9, minor=0, family="ampere", max_smem_optin_bytes=1)


def test_fatbin_probe_reads_a_real_cuda_library():
    """The ELF/fatbin reader agrees with torch's own arch list on a shipped .so."""

    import os

    arch_list = [a for a in torch.cuda.get_arch_list() if a.startswith("sm_")]
    lib_dir = os.path.join(os.path.dirname(torch.__file__), "lib")
    candidates = [
        os.path.join(lib_dir, name)
        for name in ("libtorch_cuda_linalg.so", "libtorch_nvshmem.so")
        if os.path.exists(os.path.join(lib_dir, name))
    ]
    if not arch_list or not candidates:
        pytest.skip("CPU-only torch build: no CUDA library with a fatbin to inspect")
    archs = cuda_arch.cuda_binary_archs(candidates[0])
    assert archs is not None
    expected = {int(a[3:].rstrip("af")) for a in arch_list}
    found = set(archs.sass) | set(archs.ptx) | set(archs.sass_specific)
    found |= set(archs.ptx_specific) | set(archs.sass_family) | set(archs.ptx_family)
    # A shipped library need not carry every arch torch lists (the cu132 linalg
    # library has no sm_75): require the newest one and nothing outside the list.
    assert max(expected) in found
    assert found <= expected


@pytest.mark.parametrize("cc", [90, 120])
def test_estimate_upper_bounds_a_real_triton_compile(cc, monkeypatch):
    """AOT-compile the Triton det_gemm fp32 kernel (bundled ptxas, no GPU) for sm_cc."""

    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "tools" / "env" / "sm120_triton_smem_probe.py"
    spec = importlib.util.spec_from_file_location("sm120_triton_smem_probe", path)
    probe = importlib.util.module_from_spec(spec)
    # The probe does os.environ.setdefault("RL_KERNEL_LOG_STREAM", ...) on import: set it through
    # monkeypatch first so it is undone after the test instead of leaking into the session.
    monkeypatch.setenv("RL_KERNEL_LOG_STREAM", "stderr")
    try:
        spec.loader.exec_module(probe)
        case = next(c for c in probe.CASES if c["name"].startswith("det_gemm.fp32"))
        shared = probe.compile_shared_bytes(case, cc)
    except Exception as exc:  # no Triton / no bundled ptxas for this target
        pytest.skip(f"cannot AOT-compile for sm_{cc} here: {exc}")
    arch = make_arch(cc // 10, cc % 10)
    estimate = estimate_matmul_smem_bytes(64, 64, 32, case["num_stages"], 4)
    assert 0 < shared <= estimate <= arch.max_smem_optin_bytes


def test_smem_probe_reports_the_last_line_of_a_compile_error(monkeypatch, capsys):
    """A failed compile is reported as "Type: last line", not as a list repr."""

    import importlib.util
    import json
    import sys
    import types
    from pathlib import Path

    # The probe imports Triton at module level: stub it so this runs without Triton.
    stubs = {
        "triton": types.ModuleType("triton"),
        "triton.backends": types.ModuleType("triton.backends"),
        "triton.backends.compiler": types.ModuleType("triton.backends.compiler"),
        "triton.compiler": types.ModuleType("triton.compiler"),
    }
    stubs["triton"].__version__ = "stub"
    stubs["triton.backends.compiler"].GPUTarget = object
    stubs["triton.compiler"].ASTSource = object
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)

    path = Path(__file__).resolve().parents[2] / "tools" / "env" / "sm120_triton_smem_probe.py"
    spec = importlib.util.spec_from_file_location("sm120_triton_smem_probe_stubbed", path)
    probe = importlib.util.module_from_spec(spec)
    # Imported with the env var already set through monkeypatch, so it is undone after the test.
    monkeypatch.setenv("RL_KERNEL_LOG_STREAM", "stderr")
    spec.loader.exec_module(probe)

    def fail(case, cc):
        raise RuntimeError("ptxas failed\nptxas fatal   : last line" if cc == 90 else "")

    monkeypatch.setattr(probe, "compile_shared_bytes", fail)
    # A compile error must not look like a pass: exit status 2 (1 is "over budget").
    assert probe.main(["--targets", "90,120", "--filter", "det_gemm.fp32"]) == 2
    rows = json.loads(capsys.readouterr().out)["kernels"]
    assert rows
    assert rows[0]["sm_90"]["error"] == "RuntimeError: ptxas fatal   : last line"
    assert rows[0]["sm_120"]["error"] == "RuntimeError: "
