# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Registry gating on SM90 / SM103 / SM120, simulated on CPU.

The device (``torch.cuda``), the device context, the ``_C`` extension and the
fatbin probe are monkeypatched, so these tests prove what the registry
*selects*; they do not run any CUDA kernel. Backend modules are replaced by
dummies (``_load_backend``), so they do not depend on any backend being
importable in this checkout.
"""

from __future__ import annotations

import contextlib

import pytest
import torch

from rl_engine.platforms import cuda_arch
from rl_engine.platforms.cuda_arch import make_arch
from rl_engine.runtime import registry as registry_module
from rl_engine.runtime.registry import CUDA_BACKEND_ARCH_RULES, KernelRegistry, OpBackend

pytestmark = pytest.mark.unit

SM90, SM103, SM120 = (9, 0), (10, 3), (12, 0)

# Every entry point an SM90 ``KERNEL_ALIGN_FORCE_SM90=1`` + det-gemm build exports
# that the registry looks at, i.e. the worst case for an arch mismatch.
_ALL_SYMBOLS = (
    "fused_logp",
    "fused_logp_sm90",
    "fused_linear_logp_sm90",
    "batch_invariant_logp_sm90",
    "embedding_sm90_forward",
    "lm_head_sm90_forward",
    "rope_apply_sm90",
    "deterministic_logp_forward_fp32",
    "deterministic_attention_forward",
    "deterministic_attention_backward",
    "silu_forward",
    "swiglu_forward",
    "det_gemm_fwd",
)

# Op types the Qwen4-35B-A3B path dispatches through the registry.
QWEN4_PATH_OP_TYPES = (
    "embedding",
    "rms_norm",
    "rope",
    "attention",
    "attn",
    "ws2_attention",
    "det_gemm",
    "silu",
    "swiglu",
    "lm_head",
    "logp",
    "logp_deterministic",
    "logp_deterministic_indexed",
    "batch_invariant_logp",
    "linear_logp",
)


def _fake_extension(symbols):
    return type("FakeC", (), {name: staticmethod(lambda *a, **k: None) for name in symbols})()


def _make_registry(monkeypatch, cc, *, compiled=True, binary_ok=None, sm90_logp=True):
    """``binary_ok`` is the probe verdict for every module, or a dict keyed by module name."""

    from rl_engine.backends import extension as ext_module

    def probe(module, arch):
        return binary_ok[module] if isinstance(binary_ok, dict) else binary_ok

    monkeypatch.delenv(cuda_arch.FORCE_CC_ENV, raising=False)
    if sm90_logp:
        monkeypatch.setenv("RL_KERNEL_ENABLE_EXPERIMENTAL_SM90_LOGP", "1")
    else:
        monkeypatch.delenv("RL_KERNEL_ENABLE_EXPERIMENTAL_SM90_LOGP", raising=False)
    monkeypatch.setattr(registry_module.device_ctx, "device_type", "cuda")
    monkeypatch.setattr(registry_module.device_ctx, "is_rocm", False)
    monkeypatch.setattr(registry_module.torch.version, "hip", None)
    monkeypatch.setattr(registry_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(registry_module.torch.cuda, "get_device_capability", lambda *a: cc)
    monkeypatch.setattr(ext_module, "_EXT_AVAILABLE", compiled)
    monkeypatch.setattr(ext_module, "_C", _fake_extension(_ALL_SYMBOLS) if compiled else None)
    monkeypatch.setattr(cuda_arch, "module_binary_runs_on", probe)
    return KernelRegistry()


def _ungated_registry(monkeypatch):
    """A registry whose cuda lists are not gated for the host GPU, as on a CPU host."""

    with monkeypatch.context() as patch:
        patch.setattr(registry_module.torch.cuda, "is_available", lambda: False)
        return KernelRegistry()


def _allowed(backend, arch):
    rule = CUDA_BACKEND_ARCH_RULES.get(backend)
    return rule is None or rule.allows(arch)


def _install_dummy_loader(monkeypatch, registry, *, missing=()):
    def load(backend):
        if backend in missing:
            return None
        return type(f"Dummy{backend.name}", (), {"backend": backend})

    monkeypatch.setattr(registry, "_load_backend", load)


@pytest.mark.parametrize("cc", [SM90, SM103, SM120], ids=["sm90", "sm103", "sm120"])
@pytest.mark.parametrize("compiled", [True, False], ids=["with_C", "no_C"])
def test_first_choice_is_allowed_on_arch(monkeypatch, cc, compiled):
    registry = _make_registry(monkeypatch, cc, compiled=compiled)
    arch = make_arch(*cc)
    assert registry.cuda_arch is not None and registry.cuda_arch.capability == cc
    _install_dummy_loader(monkeypatch, registry)
    cuda = registry._priority_map["cuda"]
    for op_type in QWEN4_PATH_OP_TYPES:
        candidates = cuda[op_type]
        assert candidates, op_type
        assert all(_allowed(b, arch) for b in candidates), (op_type, candidates)
        # Portable tail survives: the last candidate is never an arch-gated kernel.
        assert candidates[-1] not in CUDA_BACKEND_ARCH_RULES, (op_type, candidates)
        if op_type == "ws2_attention":
            continue  # resolved by get_attention_op with contracts, not get_op
        chosen = registry.get_op(op_type).backend
        assert chosen is candidates[0]
        assert _allowed(chosen, arch), (op_type, chosen)


def test_sm90_priorities_are_unchanged(monkeypatch):
    base = _ungated_registry(monkeypatch)._priority_map["cuda"]
    registry = _make_registry(monkeypatch, SM90)
    cuda = registry._priority_map["cuda"]
    assert registry.arch_filtered_backends == []
    inserted = {
        "logp": OpBackend.CUDA_FUSED_LOGP_SM90,
        "linear_logp": OpBackend.CUDA_FUSED_LINEAR_LOGP_SM90,
        "batch_invariant_logp": OpBackend.CUDA_BATCH_INVARIANT_LOGP_SM90,
        "embedding": OpBackend.CUDA_SM90_EMBEDDING,
        "lm_head": OpBackend.CUDA_SM90_LM_HEAD,
    }
    for op_type, candidates in base.items():
        expected = ([inserted[op_type]] if op_type in inserted else []) + candidates
        if op_type == "ws2_attention":
            continue  # gets dynamic registrations after construction
        assert cuda[op_type] == expected, op_type
    assert cuda["rope"][0] is OpBackend.CUDA_ROPE_SM90
    assert cuda["det_gemm"][0] is OpBackend.CUDA_DET_GEMM
    assert cuda["attn"][0] is OpBackend.FLASH_ATTN
    assert registry._logprob_candidates["cuda"][-3] is OpBackend.CUDA_BATCH_INVARIANT_LOGP_SM90


def test_sm90_fused_logp_still_needs_the_opt_in(monkeypatch):
    registry = _make_registry(monkeypatch, SM90, sm90_logp=False)
    assert registry._priority_map["cuda"]["logp"][0] is OpBackend.CUDA_FUSED_LOGP_GENERIC


@pytest.mark.parametrize("cc", [SM103, SM120], ids=["sm103", "sm120"])
def test_hopper_only_kernels_are_dropped_on_blackwell(monkeypatch, cc):
    registry = _make_registry(monkeypatch, cc)
    cuda = registry._priority_map["cuda"]
    hopper_only = {
        OpBackend.CUDA_FUSED_LOGP_SM90,
        OpBackend.CUDA_FUSED_LINEAR_LOGP_SM90,
        OpBackend.CUDA_BATCH_INVARIANT_LOGP_SM90,
        OpBackend.CUDA_ROPE_SM90,
        OpBackend.CUDA_SM90_EMBEDDING,
        OpBackend.CUDA_SM90_LM_HEAD,
    }
    for candidates in cuda.values():
        assert not hopper_only & set(candidates)
    assert cuda["logp"][0] is OpBackend.CUDA_FUSED_LOGP_GENERIC
    assert cuda["rope"][:2] == [OpBackend.TRITON_ROPE, OpBackend.PYTORCH_NATIVE_ROPE]
    assert cuda["batch_invariant_logp"] == [
        OpBackend.TRITON_BATCH_INVARIANT_LOGP,
        OpBackend.PYTORCH_BATCH_INVARIANT_LOGP,
    ]
    assert cuda["linear_logp"][0] is OpBackend.TRITON_LINEAR_LOGP
    assert cuda["embedding"] == [OpBackend.PYTORCH_NATIVE_EMBEDDING]
    assert cuda["lm_head"] == [OpBackend.PYTORCH_NATIVE_LM_HEAD]
    # Portable CUDA kernels stay when _C carries code for the arch.
    assert cuda["det_gemm"][0] is OpBackend.CUDA_DET_GEMM
    assert cuda["silu"][0] is OpBackend.CUDA_SILU
    assert cuda["logp_deterministic"][0] is OpBackend.CUDA_DETERMINISTIC_LOGP
    filtered = {(f["op_type"], f["backend"]) for f in registry.arch_filtered_backends}
    assert ("rope", "CUDA_ROPE_SM90") in filtered


def test_extension_built_for_another_arch_drops_every_ext_backend(monkeypatch):
    registry = _make_registry(monkeypatch, SM120, binary_ok=False)
    _install_dummy_loader(monkeypatch, registry)
    cuda = registry._priority_map["cuda"]
    for candidates in cuda.values():
        assert not set(candidates) & set(CUDA_BACKEND_ARCH_RULES)
    assert registry.get_op("det_gemm").backend is OpBackend.TRITON_DET_GEMM
    assert registry.get_op("silu").backend is OpBackend.TRITON_SILU
    assert registry.get_op("attention").backend is OpBackend.PYTORCH_NATIVE_ATTENTION
    assert registry.get_op("logp_deterministic").backend is OpBackend.PYTORCH_NATIVE
    reasons = [f["reason"] for f in registry.arch_filtered_backends]
    assert any("rl_engine._C" in r and "sm_120" in r for r in reasons)


@pytest.fixture
def warnings_logged():
    import logging

    records = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    log = registry_module.logger
    handler, level = _Capture(level=logging.WARNING), log.level
    log.addHandler(handler)
    log.setLevel(logging.WARNING)
    yield records
    log.removeHandler(handler)
    log.setLevel(level)


@pytest.fixture(autouse=True)
def _no_mode_env(monkeypatch):
    monkeypatch.delenv("RL_KERNEL_MODE", raising=False)
    monkeypatch.delenv("VIME_RL_KERNEL_STRICT", raising=False)


@pytest.mark.parametrize(
    "module,op_type,dropped,selected",
    [
        ("rl_engine._C", "silu", "CUDA_SILU", "TRITON_SILU"),
        ("flash_attn_2_cuda", "attn", "FLASH_ATTN", None),
    ],
)
def test_each_rule_probes_its_own_module(monkeypatch, module, op_type, dropped, selected):
    verdicts = {"rl_engine._C": True, "flash_attn_2_cuda": True, module: False}
    registry = _make_registry(monkeypatch, SM90, binary_ok=verdicts)
    _install_dummy_loader(monkeypatch, registry)
    filtered = {item["backend"] for item in registry.arch_filtered_backends}
    assert dropped in filtered
    other = {"CUDA_SILU", "FLASH_ATTN"} - {dropped}
    assert not filtered & other
    chosen = registry.get_op(op_type).backend
    assert chosen.name != dropped and (selected is None or chosen.name == selected)


@pytest.mark.parametrize("strict_env", ["RL_KERNEL_MODE", "VIME_RL_KERNEL_STRICT"])
def test_strict_mode_raises_when_the_gate_changes_the_selection(
    monkeypatch, warnings_logged, strict_env
):
    registry = _make_registry(monkeypatch, SM120, binary_ok=False)
    _install_dummy_loader(monkeypatch, registry)
    monkeypatch.setenv(strict_env, "strict" if strict_env == "RL_KERNEL_MODE" else "1")
    for op_type, dropped in (("det_gemm", "CUDA_DET_GEMM"), ("rope", "CUDA_ROPE_SM90")):
        with pytest.raises(RuntimeError, match=f"{dropped}.*strict does not allow"):
            registry.get_op(op_type)
    # Leaving strict mode afterwards still warns.
    monkeypatch.setenv("RL_KERNEL_MODE", "audit")
    assert registry.get_op("det_gemm").backend is OpBackend.TRITON_DET_GEMM
    assert any("'det_gemm' uses TRITON_DET_GEMM" in m for m in warnings_logged)
    monkeypatch.setenv("RL_KERNEL_MODE", "strict")
    # Nothing was dropped for this op, so strict mode has nothing to refuse.
    assert registry.get_op("rms_norm").backend is OpBackend.PYTORCH_NATIVE_RMS_NORM


@pytest.mark.parametrize("mode", [None, "auto", "audit"])
def test_changed_selection_is_recorded_and_warned_once(monkeypatch, warnings_logged, mode):
    registry = _make_registry(monkeypatch, SM120, binary_ok=False)
    _install_dummy_loader(monkeypatch, registry)
    if mode is not None:
        monkeypatch.setenv("RL_KERNEL_MODE", mode)
    for _ in range(2):
        assert registry.get_op("det_gemm").backend is OpBackend.TRITON_DET_GEMM
    assert len([m for m in warnings_logged if "'det_gemm' uses TRITON_DET_GEMM" in m]) == 1
    record = registry.arch_fallbacks["det_gemm"]
    assert record["selected"] == "TRITON_DET_GEMM" and record["arch"]["sm"] == "sm_120"
    assert [item["backend"] for item in record["displaced"]] == ["CUDA_DET_GEMM"]


def test_dropping_a_backend_that_is_not_compiled_is_no_fallback(monkeypatch, warnings_logged):
    # A _C built for SM120 has no SM90 RoPE: Triton is selected with or without the gate.
    registry = _make_registry(monkeypatch, SM120)
    _install_dummy_loader(monkeypatch, registry, missing=(OpBackend.CUDA_ROPE_SM90,))
    monkeypatch.setenv("RL_KERNEL_MODE", "strict")
    assert "CUDA_ROPE_SM90" in {item["backend"] for item in registry.arch_filtered_backends}
    assert registry.get_op("rope").backend is OpBackend.TRITON_ROPE
    assert registry.arch_fallbacks == {} and not warnings_logged


def test_broken_wrapper_of_a_dropped_backend_does_not_break_dispatch(monkeypatch):
    registry = _make_registry(monkeypatch, SM120)
    _install_dummy_loader(monkeypatch, registry)
    load = registry._load_backend

    def broken(backend):
        if backend is OpBackend.CUDA_ROPE_SM90:
            raise ImportError("wrapper bug", name="rl_engine.missing")
        return load(backend)

    monkeypatch.setattr(registry, "_load_backend", broken)
    assert registry.get_op("rope").backend is OpBackend.TRITON_ROPE
    assert registry.arch_fallbacks == {}


def test_contract_dispatch_provenance_names_the_arch(monkeypatch):
    from tests.contracts.operators.test_logprob_contract import _contract

    registry = _make_registry(monkeypatch, SM120)
    _install_dummy_loader(monkeypatch, registry)
    provenance = registry.get_logprob_op(_contract()).provenance
    assert provenance["platform"] == "cuda" and provenance["cuda_arch"]["sm"] == "sm_120"


def _make_mixed_registry(monkeypatch, ccs):
    """A registry in a process that sees ``ccs[i]`` as cuda:i, with cuda:0 current."""

    current = [0]

    def index(device):
        resolved = None if device is None else torch.device(device).index
        return current[0] if resolved is None else resolved

    @contextlib.contextmanager
    def device_context(device):
        previous, current[0] = current[0], index(device)
        ccs[current[0]]  # an unknown ordinal raises, as in torch
        try:
            yield
        finally:
            current[0] = previous

    _make_registry(monkeypatch, ccs[0])
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    monkeypatch.setattr(torch.cuda, "device", device_context)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: ccs[index(device)])
    return KernelRegistry(), current


# Op type -> what an SM90 device and an SM120 device select when ``_C`` exports all kernels.
_MIXED_SELECTIONS = {
    "rope": ("CUDA_ROPE_SM90", "TRITON_ROPE"),
    "linear_logp": ("CUDA_FUSED_LINEAR_LOGP_SM90", "TRITON_LINEAR_LOGP"),
    "embedding": ("CUDA_SM90_EMBEDDING", "PYTORCH_NATIVE_EMBEDDING"),
    "lm_head": ("CUDA_SM90_LM_HEAD", "PYTORCH_NATIVE_LM_HEAD"),
    "logp": ("CUDA_FUSED_LOGP_SM90", "CUDA_FUSED_LOGP_GENERIC"),
}


@pytest.mark.parametrize("ccs", [(SM90, SM120), (SM120, SM90)], ids=["sm90_first", "sm120_first"])
def test_mixed_architectures_select_per_device(monkeypatch, ccs):
    registry, current = _make_mixed_registry(monkeypatch, ccs)
    _install_dummy_loader(monkeypatch, registry)
    for _ in range(2):  # the second round runs with both gates and all instances cached
        for op_type, (on_sm90, on_sm120) in _MIXED_SELECTIONS.items():
            for device, cc in enumerate(ccs):
                expected = on_sm90 if cc == SM90 else on_sm120
                assert registry.get_op(op_type, f"cuda:{device}").backend.name == expected
                # Without a device, the current one decides, not the one at construction.
                current[0] = device
                assert registry.get_op(op_type).backend.name == expected
            current[0] = 0
    assert registry.cuda_arch.capability == ccs[0]


def test_mixed_architectures_report_fallbacks_per_device(monkeypatch, warnings_logged):
    registry, _ = _make_mixed_registry(monkeypatch, (SM90, SM120))
    _install_dummy_loader(monkeypatch, registry)
    monkeypatch.setenv("RL_KERNEL_MODE", "strict")
    assert registry.get_op("rope", "cuda:0").backend is OpBackend.CUDA_ROPE_SM90
    assert registry.arch_fallbacks == {}
    with pytest.raises(RuntimeError, match="TRITON_ROPE on sm_120.*CUDA_ROPE_SM90"):
        registry.get_op("rope", "cuda:1")
    assert registry.get_op("rope", "cuda:0").backend is OpBackend.CUDA_ROPE_SM90

    # Same op, both devices fall back: one warning per architecture.
    monkeypatch.setenv("RL_KERNEL_MODE", "audit")
    registry, _ = _make_mixed_registry(monkeypatch, (SM103, SM120))
    _install_dummy_loader(monkeypatch, registry)
    for device in ("cuda:0", "cuda:1", "cuda:0", "cuda:1"):
        registry.get_op("rope", device)
    warned = [m for m in warnings_logged if "'rope' uses TRITON_ROPE" in m]
    assert len(warned) == 2 and "sm_103" in warned[0] and "sm_120" in warned[1]


@pytest.mark.parametrize("order", [(0, 1), (1, 0)], ids=["sm120_first", "sm90_first"])
def test_constructor_verdicts_are_kept_per_architecture(monkeypatch, order):
    # DetGemmOp checks the current device when cuBLASLt is requested: it must be
    # refused for the SM120 device and built for the SM90 one, in either order.
    registry, _ = _make_mixed_registry(monkeypatch, (SM120, SM90))

    def load(backend):
        def init(self):
            if backend is OpBackend.CUDA_DET_GEMM:
                if registry_module.torch.cuda.get_device_capability()[0] != 9:
                    raise RuntimeError("validated only on SM90")

        return type(f"Dummy{backend.name}", (), {"backend": backend, "__init__": init})

    monkeypatch.setattr(registry, "_load_backend", load)
    expected = (OpBackend.TRITON_DET_GEMM, OpBackend.CUDA_DET_GEMM)
    for device in order:
        assert registry.get_op("det_gemm", f"cuda:{device}").backend is expected[device]


def test_invalid_device_raises_and_disables_nothing(monkeypatch):
    registry, _ = _make_mixed_registry(monkeypatch, (SM120,))
    _install_dummy_loader(monkeypatch, registry)
    for _ in range(2):  # the second round runs with the cuda:0 instance cached
        with pytest.raises(IndexError):
            registry.get_op("rope", "cuda:5")
        assert registry.get_op("rope", "cuda:0").backend is OpBackend.TRITON_ROPE


def test_mixed_architectures_gate_contract_dispatch(monkeypatch):
    from tests.contracts.operators.test_logprob_contract import _contract

    registry, current = _make_mixed_registry(monkeypatch, (SM120, SM90))
    _install_dummy_loader(monkeypatch, registry)
    for device, sm in (("cuda:0", "sm_120"), ("cuda:1", "sm_90")):
        dispatch = registry.get_logprob_op(_contract(), device=device)
        assert dispatch.provenance["cuda_arch"]["sm"] == sm
    current[0] = 1
    assert registry.get_logprob_op(_contract()).provenance["cuda_arch"]["sm"] == "sm_90"

    # The error lists every candidate that was considered for the device.
    def considered(device):
        with pytest.raises(RuntimeError, match="No logprob backend") as error:
            registry.get_logprob_op(_contract(), requested_backend="none", device=device)
        return str(error.value)

    assert "CUDA_BATCH_INVARIANT_LOGP_SM90" in considered("cuda:1")
    assert "CUDA_BATCH_INVARIANT_LOGP_SM90" not in considered("cuda:0")


def test_backend_registered_after_dispatch_reaches_every_architecture(monkeypatch):
    from tests.runtime.test_attention_dispatch import _capability, _contract

    registry, _ = _make_mixed_registry(monkeypatch, (SM120, SM90))
    _install_dummy_loader(monkeypatch, registry)
    registry.get_op("rope", "cuda:1")  # builds the lists of the second architecture
    registry.register_attention_backend(
        OpBackend.ROCM_STRICT_ATTENTION, _capability(), platform="cuda", prepend=True
    )
    for device, sm in (("cuda:0", "sm_120"), ("cuda:1", "sm_90")):
        dispatch = registry.get_attention_op(
            _contract(), requested_backend="test.strict.core", device=device
        )
        assert dispatch.op.backend is OpBackend.ROCM_STRICT_ATTENTION
        assert dispatch.provenance["cuda_arch"]["sm"] == sm


def test_unreadable_second_device_is_warned_about(monkeypatch, warnings_logged):
    registry, _ = _make_mixed_registry(monkeypatch, (SM120, None))
    _install_dummy_loader(monkeypatch, registry)
    assert registry.get_op("rope", "cuda:1").backend is OpBackend.TRITON_ROPE
    assert any("capability of device cuda:1" in m for m in warnings_logged)


def test_malformed_force_cc_raises_instead_of_leaving_the_registry_ungated(monkeypatch):
    _make_registry(monkeypatch, SM120)
    monkeypatch.setenv(cuda_arch.FORCE_CC_ENV, "12")
    with pytest.raises(ValueError, match="RL_KERNEL_FORCE_CC: cannot parse CUDA compute"):
        KernelRegistry()


def test_unreadable_capability_is_warned_about(monkeypatch, warnings_logged):
    _make_registry(monkeypatch, SM120)

    def unreadable(*args):
        raise RuntimeError("no device")

    monkeypatch.setattr(registry_module.torch.cuda, "get_device_capability", unreadable)
    assert KernelRegistry().cuda_arch is None
    assert any("backends are not gated" in m for m in warnings_logged)


def test_unknown_binary_verdict_keeps_portable_backends(monkeypatch):
    registry = _make_registry(monkeypatch, SM120, binary_ok=None)
    assert registry._priority_map["cuda"]["swiglu"][0] is OpBackend.CUDA_SWIGLU


@pytest.mark.parametrize("cc", [SM90, SM103, SM120], ids=["sm90", "sm103", "sm120"])
def test_simulation_api_matches_constructed_registry(monkeypatch, cc):
    base = _ungated_registry(monkeypatch)
    simulated, filtered = base.cuda_candidates_for_arch(
        make_arch(*cc),
        extension=_fake_extension(_ALL_SYMBOLS),
        sm90_logp_enabled=True,
        binary_probe=lambda module, arch: None,
    )
    real = _make_registry(monkeypatch, cc)
    for op_type, candidates in simulated.items():
        if op_type == "ws2_attention":
            continue
        assert real._priority_map["cuda"][op_type] == candidates, op_type
    assert filtered == real.arch_filtered_backends
    # The simulation never mutates the registry it is called on.
    assert OpBackend.CUDA_ROPE_SM90 in base._priority_map["cuda"]["rope"]


def test_forced_cc_drives_gating_on_a_real_cuda_host(monkeypatch):
    registry_sm90 = _make_registry(monkeypatch, SM90)
    assert OpBackend.CUDA_ROPE_SM90 in registry_sm90._priority_map["cuda"]["rope"]
    monkeypatch.setenv(cuda_arch.FORCE_CC_ENV, "12.0")
    forced = KernelRegistry()
    assert forced.cuda_arch is not None and forced.cuda_arch.is_simulated
    assert OpBackend.CUDA_ROPE_SM90 not in forced._priority_map["cuda"]["rope"]


def test_forced_cc_on_a_real_cuda_host_warns_once_per_registry(monkeypatch):
    import logging

    records = []

    class _Capture(logging.Handler):
        def emit(self, record):
            records.append(record.getMessage())

    log = registry_module.logger
    handler, level = _Capture(level=logging.WARNING), log.level
    log.addHandler(handler)
    log.setLevel(logging.WARNING)
    try:
        _make_registry(monkeypatch, SM90)
        assert not [m for m in records if cuda_arch.FORCE_CC_ENV in m]
        monkeypatch.setenv(cuda_arch.FORCE_CC_ENV, "12.0")
        KernelRegistry()
    finally:
        log.removeHandler(handler)
        log.setLevel(level)
    forced = [m for m in records if cuda_arch.FORCE_CC_ENV in m]
    assert len(forced) == 1
    assert "'12.0'" in forced[0] and "sm_120" in forced[0]


def test_compiled_but_disallowed_sm90_kernels_are_reported(monkeypatch):
    registry = _make_registry(monkeypatch, SM120)
    reported = {f["backend"]: f["reason"] for f in registry.arch_filtered_backends}
    for name in (
        "CUDA_FUSED_LOGP_SM90",
        "CUDA_FUSED_LINEAR_LOGP_SM90",
        "CUDA_BATCH_INVARIANT_LOGP_SM90",
        "CUDA_SM90_EMBEDDING",
        "CUDA_SM90_LM_HEAD",
    ):
        assert reported[name].startswith("not inserted:"), name


def test_portability_script_simulation_mode(monkeypatch, capsys):
    import importlib.util
    import json
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "tools" / "env" / "sm120_portability_check.py"
    spec = importlib.util.spec_from_file_location("sm120_portability_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.delenv(cuda_arch.FORCE_CC_ENV, raising=False)
    assert module.main(["--simulate", "--cc", "12.0", "--assume-sm90-build"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "simulation" and report["arch"]["sm"] == "sm_120"
    assert report["arch"]["max_smem_optin_bytes"] == 101376
    ops = report["ops"]
    assert ops["rope"]["first_choice"] == "TRITON_ROPE"
    assert ops["batch_invariant_logp"]["first_choice"] == "TRITON_BATCH_INVARIANT_LOGP"
