# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Wan 2.1/2.2 strict FA4 attention contract, negative, and GPU tests."""

from __future__ import annotations

import copy
import types

import pytest
import torch

from rl_engine.backends.cuda.attention.deterministic_attn import (
    DeterministicAttentionCoreResult,
    RLKernelDeterministicAttentionCore,
)
from rl_engine.backends.cuda.attention.flash_attn import (
    StrictFlashAttention4Core,
    StrictFlashAttentionUnavailable,
)
from rl_engine.backends.cuda.model_specific.wan import fa4_attention as wan_module
from rl_engine.backends.cuda.model_specific.wan.fa4_attention import (
    CONTRACT,
    DEFAULT_BACKEND_ID,
    HEAD_DIM,
    LEGAL_HEADS,
    SCALE,
    WanAttentionFA4,
)
from rl_engine.contracts.operators.attention import (
    STRICT_ATTENTION_FA4_SCHEDULE_ID,
    STRICT_ATTENTION_PRODUCTION_CORE_ID,
    SplitKVSpec,
)
from rl_engine.reference.attention.standard_attn import NativeAttentionOp
from rl_engine.validation.operators.wan_attention_fa4 import (
    WanAttentionReferenceResult,
    WanAttentionShape,
    assert_bits_equal,
    assert_tensor_mapping_bits_equal,
    check_reference_rms,
    compare_attention_results,
    make_wan_inputs,
    native_fp32_attention_reference,
)

pytestmark = [pytest.mark.ws1]

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.fixture(autouse=True)
def _cleanup_cuda_after_test():
    yield
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


@pytest.fixture
def allow_cpu_wrapper_inputs(monkeypatch):
    monkeypatch.setattr(
        WanAttentionFA4,
        "_validate_inputs",
        staticmethod(lambda q, k, v: None),
    )


class _FakeFA4:
    """CPU fake FA4 CuTe op with the strict control signature."""

    def __init__(self, *, lse_requires_grad: bool = False) -> None:
        self.calls: list[dict[str, object]] = []
        self.lse_requires_grad = lse_requires_grad

    def __call__(
        self,
        q,
        k,
        v,
        *,
        softmax_scale=None,
        causal=False,
        num_splits=0,
        pack_gqa=None,
        deterministic=False,
        return_lse=False,
    ):
        self.calls.append(
            {
                "q_shape": tuple(q.shape),
                "k_shape": tuple(k.shape),
                "v_shape": tuple(v.shape),
                "q_contiguous": q.is_contiguous(),
                "k_contiguous": k.is_contiguous(),
                "v_contiguous": v.is_contiguous(),
                "softmax_scale": softmax_scale,
                "causal": causal,
                "num_splits": num_splits,
                "pack_gqa": pack_gqa,
                "deterministic": deterministic,
                "return_lse": return_lse,
            }
        )
        if self.lse_requires_grad:
            lse = q.float().sum(dim=-1).transpose(1, 2)
        else:
            lse = torch.zeros(
                q.size(0),
                q.size(2),
                q.size(1),
                dtype=torch.float32,
                device=q.device,
            )
        out = q + torch.zeros_like(q) * (k.sum() + v.sum())
        return out, lse


def _fake_core(monkeypatch, op: _FakeFA4) -> StrictFlashAttention4Core:
    core = StrictFlashAttention4Core(_op=op, _package_version="4.test")
    monkeypatch.setattr(core, "_validate_bshd_inputs", lambda *_args, **_kwargs: None)
    return core


def _cpu_inputs(*, batch=1, sq=4, skv=6, heads=12, head_dim=128):
    q = torch.randn(batch, sq, heads, head_dim, dtype=torch.bfloat16)
    k = torch.randn(batch, skv, heads, head_dim, dtype=torch.bfloat16)
    v = torch.randn(batch, skv, heads, head_dim, dtype=torch.bfloat16)
    return q, k, v


def _run_candidate(wrapper, q, k, v, grad_out, *, with_lse: bool = False):
    q_leaf = q.detach().requires_grad_(True)
    k_leaf = k.detach().requires_grad_(True)
    v_leaf = v.detach().requires_grad_(True)
    with torch.enable_grad():
        if with_lse:
            result = wrapper.forward_with_lse(q_leaf, k_leaf, v_leaf)
            out = result.out
            lse = result.lse
        else:
            out = wrapper(q_leaf, k_leaf, v_leaf)
            lse = None
        dq, dk, dv = torch.autograd.grad(out, (q_leaf, k_leaf, v_leaf), grad_out)
    return (
        WanAttentionReferenceResult(
            out=out.detach(),
            dq=dq.detach(),
            dk=dk.detach(),
            dv=dv.detach(),
        ),
        lse,
    )


def _assert_results_bits(actual, expected, *, prefix: str = "") -> None:
    assert_tensor_mapping_bits_equal(
        {"out": actual.out, "dq": actual.dq, "dk": actual.dk, "dv": actual.dv},
        {"out": expected.out, "dq": expected.dq, "dk": expected.dk, "dv": expected.dv},
        label=prefix,
    )


def _valid_provenance(kv_tokens: int) -> dict[str, object]:
    return {
        "strict_core_id": STRICT_ATTENTION_PRODUCTION_CORE_ID,
        "strict_schedule": STRICT_ATTENTION_FA4_SCHEDULE_ID,
        "attention_backend": DEFAULT_BACKEND_ID,
        "fa_api_source": "flash_attn.cute.interface",
        "fa_package_version": "4.test",
        "num_splits": 1,
        "deterministic_backward": True,
        "dropout_p": 0.0,
        "split_kv": {
            "requested_split_kv_policy": "disabled",
            "requested_split_kv_size": None,
            "actual_split_kv_policy": "disabled",
            "actual_split_kv_size": None,
            "actual_split_kv_count": 1,
            "actual_split_boundaries": [[0, kv_tokens]],
            "split_kv_merge_order": "global_block_index",
            "split_kv_accum_dtype": "fp32",
            "split_kv_downcast_at": "final_write",
            "split_kv_backend": DEFAULT_BACKEND_ID,
            "split_kv_plan_source": "contract_exact",
            "split_kv_fallback": False,
            "split_kv_fallback_reason": None,
        },
        "merge_order": "global_block_index",
        "accum_dtype": "fp32",
        "downcast_at": "final_write",
        "fallback": False,
        "fallback_reason": None,
        "native_attention_arithmetic": True,
        "production_ready": True,
        "reference_only": False,
    }


class _CorruptibleCore(StrictFlashAttention4Core):
    def __init__(self, op, corrupt=None) -> None:
        super().__init__(_op=op, _package_version="4.test")
        self.corrupt = corrupt or (lambda result: result)
        self.calls = 0
        self._validate_bshd_inputs = lambda *_args, **_kwargs: None

    def forward_bshd_with_lse(self, q, k, v, **kwargs):
        self.calls += 1
        result = super().forward_bshd_with_lse(q, k, v, **kwargs)
        return self.corrupt(result)


def _corrupt_provenance(mutate):
    def corrupt(result):
        provenance = copy.deepcopy(result.provenance)
        mutate(provenance)
        return DeterministicAttentionCoreResult(
            out=result.out,
            lse=result.lse,
            provenance=provenance,
        )

    return corrupt


def _replace_provenance(value):
    def corrupt(result):
        return DeterministicAttentionCoreResult(
            out=result.out,
            lse=result.lse,
            provenance=value,
        )

    return corrupt


def _prov_delete(path):
    def mutate(provenance):
        target = provenance
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]

    return mutate


def _prov_set(path, value):
    def mutate(provenance):
        target = provenance
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return mutate


def test_wan_constants_and_readback_cpu(monkeypatch):
    assert CONTRACT == "wan-attention-fa4-v1"
    assert LEGAL_HEADS == (12, 24)
    assert HEAD_DIM == 128
    assert DEFAULT_BACKEND_ID == "flash_attention_4.cute"
    assert SCALE == pytest.approx(1.0 / (128.0**0.5), abs=0.0, rel=1e-15)

    op = _FakeFA4()
    core = _fake_core(monkeypatch, op)
    wrapper = WanAttentionFA4(core=core)
    readback = wrapper.readback()
    assert op.calls == []
    assert readback["contract"] == CONTRACT
    assert readback["strict_core_id"] == STRICT_ATTENTION_PRODUCTION_CORE_ID
    assert readback["strict_schedule"] == STRICT_ATTENTION_FA4_SCHEDULE_ID
    assert readback["backend_id"] == DEFAULT_BACKEND_ID
    assert readback["attention_backend"] == DEFAULT_BACKEND_ID
    assert readback["fa_api_source"] == "flash_attn.cute.interface"
    assert readback["fa_package_version"] == "4.test"
    assert readback["num_splits"] == 1
    assert readback["deterministic_backward"] is True
    assert readback["split_kv"]["mode"] == "disabled"
    assert readback["split_kv_policy"] == "disabled"
    assert readback["fallback"] is False
    assert readback["reference_only"] is False
    assert readback["production_ready"] is True
    assert readback["native_attention_arithmetic"] is True
    assert readback["causal"] is False
    assert readback["scale"] == SCALE
    assert readback["legal_heads"] == [12, 24]
    assert readback["head_dim"] == 128
    assert readback["dtype"] == "bf16"
    assert wrapper.last_provenance is None


def test_wan_records_strict_fa4_kwargs_and_shapes_cpu(monkeypatch, allow_cpu_wrapper_inputs):
    op = _FakeFA4()
    core = _fake_core(monkeypatch, op)
    wrapper = WanAttentionFA4(core=core)
    q, k, v = _cpu_inputs(sq=4, skv=4)
    result = wrapper.forward_with_lse(q, k, v)
    assert len(op.calls) == 1
    call = op.calls[0]
    assert call["softmax_scale"] == SCALE
    assert call["causal"] is False
    assert call["num_splits"] == 1
    assert call["pack_gqa"] is False
    assert call["deterministic"] is True
    assert call["return_lse"] is True
    assert call["q_shape"] == (1, 4, 12, 128)
    assert call["k_shape"] == (1, 4, 12, 128)
    assert call["v_shape"] == (1, 4, 12, 128)
    assert call["q_contiguous"] and call["k_contiguous"] and call["v_contiguous"]
    assert result.out.shape == q.shape
    assert result.out.dtype is torch.bfloat16
    assert result.lse.shape == (1, 12, 4)
    assert result.lse.dtype is torch.float32
    assert result.lse.requires_grad is False
    assert torch.isfinite(result.lse).all()
    provenance = wrapper.last_provenance
    assert provenance["contract"] == CONTRACT
    assert provenance["heads"] == 12
    assert provenance["q_tokens"] == 4
    assert provenance["kv_tokens"] == 4
    assert provenance["causal"] is False
    assert provenance["scale"] == SCALE
    assert provenance["dtype"] == "bf16"
    assert provenance["backend_id"] == DEFAULT_BACKEND_ID
    assert provenance["num_splits"] == 1
    assert provenance["deterministic_backward"] is True
    assert provenance["split_kv"]["actual_split_kv_policy"] == "disabled"

    q_cross, k_cross, v_cross = _cpu_inputs(sq=3, skv=7)
    cross_result = wrapper(q_cross, k_cross, v_cross)
    assert len(op.calls) == 2
    cross_call = op.calls[1]
    assert cross_call["q_shape"] == (1, 3, 12, 128)
    assert cross_call["k_shape"] == (1, 7, 12, 128)
    assert cross_call["v_shape"] == (1, 7, 12, 128)
    assert cross_call["pack_gqa"] is False
    assert cross_result.shape == q_cross.shape
    assert wrapper.last_provenance["kv_tokens"] == 7
    assert wrapper.last_provenance["split_kv"]["actual_split_boundaries"] == [[0, 7]]


def test_wan_wrapper_rejects_invalid_strict_config_cpu():
    with pytest.raises(ValueError, match="WanAttentionFA4.*Split-KV to be disabled"):
        WanAttentionFA4(split_kv=SplitKVSpec.fixed(128))
    with pytest.raises(ValueError, match="WanAttentionFA4.*Split-KV to be disabled"):
        WanAttentionFA4(split_kv=SplitKVSpec.auto())
    with pytest.raises(ValueError, match="WanAttentionFA4 split_kv must be a SplitKVSpec"):
        WanAttentionFA4(split_kv="disabled")
    for value in (False, 0, 1, "true", None):
        with pytest.raises(ValueError, match="WanAttentionFA4 requires deterministic=True"):
            WanAttentionFA4(deterministic=value)
    with pytest.raises(ValueError, match="WanAttentionFA4 core injection requires"):
        WanAttentionFA4(core=object())
    with pytest.raises(ValueError, match="WanAttentionFA4 core injection requires"):
        WanAttentionFA4(core=types.SimpleNamespace())


@pytest.mark.parametrize(
    "spec",
    [SplitKVSpec.fixed(128), SplitKVSpec.auto()],
    ids=["fixed", "auto"],
)
def test_wan_and_core_reject_split_kv_cpu(spec):
    with pytest.raises(ValueError, match="Split-KV to be disabled"):
        StrictFlashAttention4Core(split_kv=spec)
    with pytest.raises(ValueError, match="WanAttentionFA4.*Split-KV to be disabled"):
        WanAttentionFA4(split_kv=spec)


def test_wan_wrapper_rejects_invalid_inputs_cpu(monkeypatch):
    op = _FakeFA4()
    core = _fake_core(monkeypatch, op)
    wrapper = WanAttentionFA4(core=core)

    def zeros(batch=1, sq=4, skv=6, heads=12, head_dim=128, dtype=torch.bfloat16):
        return (
            torch.zeros(batch, sq, heads, head_dim, dtype=dtype),
            torch.zeros(batch, skv, heads, head_dim, dtype=dtype),
            torch.zeros(batch, skv, heads, head_dim, dtype=dtype),
        )

    q, k, v = zeros()
    invalid_cases = [
        ("not_tensor", (None, k, v), "must be a torch.Tensor"),
        (
            "q_3d",
            (torch.zeros(4, 12 * 128, dtype=torch.bfloat16), k, v),
            "must be 4-D BSHD",
        ),
        (
            "q_5d",
            (torch.zeros(1, 1, 4, 12, 128, dtype=torch.bfloat16), k, v),
            "must be 4-D BSHD",
        ),
        ("heads_16", zeros(heads=16), "heads must be one of"),
        ("heads_40", zeros(heads=40), "heads must be one of"),
        ("heads_56", zeros(heads=56), "heads must be one of"),
        ("head_dim_64", zeros(head_dim=64), "head_dim must be 128"),
        ("head_dim_256", zeros(head_dim=256), "head_dim must be 128"),
        ("fp16", zeros(dtype=torch.float16), "must use BF16"),
        ("fp32", zeros(dtype=torch.float32), "must use BF16"),
        (
            "mixed_dtype",
            (q, k.float(), v),
            "k must use BF16",
        ),
        (
            "k_v_mismatch",
            (
                q,
                torch.zeros(1, 5, 12, 128, dtype=torch.bfloat16),
                torch.zeros(1, 6, 12, 128, dtype=torch.bfloat16),
            ),
            "k/v shapes must match",
        ),
        (
            "batch_mismatch",
            (
                torch.zeros(2, 4, 12, 128, dtype=torch.bfloat16),
                k,
                v,
            ),
            "batch sizes must match",
        ),
        (
            "gqa",
            (
                torch.zeros(1, 4, 24, 128, dtype=torch.bfloat16),
                torch.zeros(1, 6, 12, 128, dtype=torch.bfloat16),
                torch.zeros(1, 6, 12, 128, dtype=torch.bfloat16),
            ),
            "equal Q/K/V head counts",
        ),
        (
            "empty_sq",
            (
                torch.zeros(1, 0, 12, 128, dtype=torch.bfloat16),
                k,
                v,
            ),
            "non-empty B, Sq, H, D",
        ),
        (
            "empty_skv",
            (
                q,
                torch.zeros(1, 0, 12, 128, dtype=torch.bfloat16),
                torch.zeros(1, 0, 12, 128, dtype=torch.bfloat16),
            ),
            "non-empty B, Skv, H, D",
        ),
        (
            "empty_batch",
            (
                torch.zeros(0, 4, 12, 128, dtype=torch.bfloat16),
                torch.zeros(0, 6, 12, 128, dtype=torch.bfloat16),
                torch.zeros(0, 6, 12, 128, dtype=torch.bfloat16),
            ),
            "non-empty B, Sq, H, D",
        ),
        ("cpu_tensor", (q, k, v), "must be a CUDA tensor"),
    ]
    for _name, args, pattern in invalid_cases:
        with pytest.raises(ValueError, match=f"WanAttentionFA4.*{pattern}"):
            wrapper(*args)
    assert op.calls == []


def test_wan_wrapper_rejects_mask_and_unknown_kwargs_cpu(monkeypatch):
    op = _FakeFA4()
    core = _fake_core(monkeypatch, op)
    wrapper = WanAttentionFA4(core=core)
    q, k, v = _cpu_inputs()
    mask = torch.ones(1, 6, dtype=torch.bool)
    with pytest.raises(TypeError):
        wrapper(q, k, v, key_padding_mask=mask)
    with pytest.raises(TypeError):
        wrapper(q, k, v, causal=False)
    with pytest.raises(TypeError):
        wrapper.forward_with_lse(q, k, v, causal=False)
    assert op.calls == []


_STATIC_CORE_MUTATIONS = [
    ("core_id", "other.core", "core_id"),
    ("strict_schedule", "other.schedule", "strict_schedule"),
    ("backend_id", "flash_attention_4.cute.paged", "backend_id"),
    ("num_splits", 2, "num_splits"),
    ("num_splits", True, "num_splits"),
    ("num_splits", 1.0, "num_splits"),
    ("deterministic_backward", False, "deterministic_backward"),
    ("deterministic_backward", 1, "deterministic_backward"),
    ("split_kv", SplitKVSpec.fixed(128), "split_kv"),
    ("split_kv", SplitKVSpec.auto(), "split_kv"),
    ("split_kv", None, "split_kv"),
    ("split_kv", "disabled", "split_kv"),
    ("merge_order", "arrival_order", "merge_order"),
    ("accum_dtype", "bf16", "accum_dtype"),
    ("downcast_at", "per_split", "downcast_at"),
    ("fallback", True, "fallback"),
    ("fallback", 1, "fallback"),
    ("reference_only", True, "reference_only"),
    ("reference_only", None, "reference_only"),
    ("production_ready", False, "production_ready"),
    ("native_attention_arithmetic", False, "native_attention_arithmetic"),
    ("api_source", "torch.sdpa", "api_source"),
    ("api_source", None, "api_source"),
    ("package_version", "", "package_version"),
    ("package_version", None, "package_version"),
]


@pytest.mark.parametrize(
    ("attribute", "value", "match"),
    _STATIC_CORE_MUTATIONS,
    ids=[
        f"{case[0]}-{index}"
        for index, case in enumerate(_STATIC_CORE_MUTATIONS)
    ],
)
def test_wan_wrapper_rejects_mutated_core_controls_cpu(
    attribute, value, match, monkeypatch
):
    q, k, v = _cpu_inputs()

    construction_op = _FakeFA4()
    construction_core = _fake_core(monkeypatch, construction_op)
    monkeypatch.setattr(construction_core, attribute, value, raising=False)
    with pytest.raises(RuntimeError, match=f"WanAttentionFA4.*{match}"):
        WanAttentionFA4(core=construction_core)
    assert construction_op.calls == []

    call_op = _FakeFA4()
    call_core = _fake_core(monkeypatch, call_op)
    wrapper = WanAttentionFA4(core=call_core)
    monkeypatch.setattr(call_core, attribute, value, raising=False)
    with pytest.raises(RuntimeError, match=f"WanAttentionFA4.*{match}"):
        wrapper(q, k, v)
    assert call_op.calls == []


_MISSING_CORE_ATTRIBUTES = [
    "core_id",
    "strict_schedule",
    "backend_id",
    "num_splits",
    "deterministic_backward",
    "split_kv",
    "merge_order",
    "accum_dtype",
    "downcast_at",
    "fallback",
    "reference_only",
    "production_ready",
    "native_attention_arithmetic",
    "api_source",
    "package_version",
]


class _HidingDescriptor:
    """Descriptor that can make one control attribute disappear after init."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.hidden = False

    def __get__(self, instance, owner=None):
        if instance is None:
            return self
        if self.hidden:
            raise AttributeError(self.name)
        return instance.__dict__[f"_stored_control_{self.name}"]

    def __set__(self, instance, value) -> None:
        instance.__dict__[f"_stored_control_{self.name}"] = value


@pytest.mark.parametrize("attribute", _MISSING_CORE_ATTRIBUTES)
def test_wan_wrapper_rejects_missing_core_controls_cpu(attribute, monkeypatch):
    op = _FakeFA4()
    descriptor = _HidingDescriptor(attribute)
    core_type = type(
        f"_MissingWanControl_{attribute}",
        (StrictFlashAttention4Core,),
        {attribute: descriptor},
    )
    core = core_type(_op=op, _package_version="4.test")
    monkeypatch.setattr(core, "_validate_bshd_inputs", lambda *_a, **_k: None)
    descriptor.hidden = True
    with pytest.raises(RuntimeError, match=f"WanAttentionFA4.*missing control.*{attribute}"):
        WanAttentionFA4(core=core)
    assert op.calls == []


_TOP_LEVEL_PROVENANCE_FIELDS = [
    "strict_core_id",
    "strict_schedule",
    "attention_backend",
    "fa_api_source",
    "fa_package_version",
    "num_splits",
    "deterministic_backward",
    "dropout_p",
    "split_kv",
    "merge_order",
    "accum_dtype",
    "downcast_at",
    "fallback",
    "fallback_reason",
    "native_attention_arithmetic",
    "production_ready",
    "reference_only",
]

_SPLIT_KV_PROVENANCE_FIELDS = [
    "requested_split_kv_policy",
    "actual_split_kv_policy",
    "actual_split_kv_size",
    "actual_split_kv_count",
    "actual_split_boundaries",
    "split_kv_merge_order",
    "split_kv_accum_dtype",
    "split_kv_downcast_at",
    "split_kv_backend",
    "split_kv_fallback",
    "split_kv_fallback_reason",
]


@pytest.mark.parametrize("field", _TOP_LEVEL_PROVENANCE_FIELDS)
def test_wan_provenance_rejects_missing_top_level_field_cpu(
    field, monkeypatch, allow_cpu_wrapper_inputs
):
    op = _FakeFA4()
    core = _CorruptibleCore(op, corrupt=_corrupt_provenance(_prov_delete((field,))))
    wrapper = WanAttentionFA4(core=core)
    q, k, v = _cpu_inputs()
    with pytest.raises(RuntimeError, match=f"WanAttentionFA4.*{field}"):
        wrapper(q, k, v)
    assert core.calls == 1 and len(op.calls) == 1


@pytest.mark.parametrize("field", _SPLIT_KV_PROVENANCE_FIELDS)
def test_wan_provenance_rejects_missing_split_kv_field_cpu(
    field, monkeypatch, allow_cpu_wrapper_inputs
):
    op = _FakeFA4()
    core = _CorruptibleCore(
        op,
        corrupt=_corrupt_provenance(_prov_delete(("split_kv", field))),
    )
    wrapper = WanAttentionFA4(core=core)
    q, k, v = _cpu_inputs()
    with pytest.raises(RuntimeError, match=f"WanAttentionFA4.*{field}"):
        wrapper(q, k, v)
    assert core.calls == 1 and len(op.calls) == 1


@pytest.mark.parametrize(
    "provenance",
    [None, [], "disabled", 0, ()],
    ids=["none", "list", "str", "int", "tuple"],
)
def test_wan_provenance_rejects_non_dict_cpu(
    provenance, monkeypatch, allow_cpu_wrapper_inputs
):
    op = _FakeFA4()
    core = _CorruptibleCore(op, corrupt=_replace_provenance(provenance))
    wrapper = WanAttentionFA4(core=core)
    q, k, v = _cpu_inputs()
    with pytest.raises(RuntimeError, match="WanAttentionFA4.*expected dict"):
        wrapper(q, k, v)
    assert core.calls == 1 and len(op.calls) == 1


_PROVENANCE_VALUE_CASES = [
    ("strict_core_id_bad", ("strict_core_id",), "other.core"),
    ("strict_schedule_bad", ("strict_schedule",), "other.schedule"),
    ("attention_backend_paged", ("attention_backend",), "flash_attention_4.cute.paged"),
    ("fa_api_source_invalid", ("fa_api_source",), "torch.sdpa"),
    ("fa_api_source_none", ("fa_api_source",), None),
    ("fa_package_version_empty", ("fa_package_version",), ""),
    ("fa_package_version_blank", ("fa_package_version",), "   "),
    ("fa_package_version_none", ("fa_package_version",), None),
    ("fa_package_version_int", ("fa_package_version",), 4),
    ("num_splits_two", ("num_splits",), 2),
    ("num_splits_bool", ("num_splits",), True),
    ("num_splits_float", ("num_splits",), 1.0),
    ("num_splits_str", ("num_splits",), "1"),
    ("deterministic_false", ("deterministic_backward",), False),
    ("deterministic_int", ("deterministic_backward",), 1),
    ("deterministic_str", ("deterministic_backward",), "true"),
    ("deterministic_none", ("deterministic_backward",), None),
    ("merge_order_bad", ("merge_order",), "arrival_order"),
    ("accum_dtype_bad", ("accum_dtype",), "bf16"),
    ("downcast_bad", ("downcast_at",), "per_split"),
    ("fallback_true", ("fallback",), True),
    ("fallback_int", ("fallback",), 1),
    ("fallback_none", ("fallback",), None),
    ("fallback_reason_set", ("fallback_reason",), "fallback"),
    ("fallback_reason_empty", ("fallback_reason",), ""),
    ("native_arithmetic_false", ("native_attention_arithmetic",), False),
    ("native_arithmetic_int", ("native_attention_arithmetic",), 1),
    ("production_ready_false", ("production_ready",), False),
    ("production_ready_int", ("production_ready",), 1),
    ("reference_only_true", ("reference_only",), True),
    ("reference_only_none", ("reference_only",), None),
    ("dropout_nonzero", ("dropout_p",), 0.1),
    ("dropout_bool", ("dropout_p",), True),
    ("dropout_str", ("dropout_p",), "0.0"),
    ("split_kv_none", ("split_kv",), None),
    ("split_kv_list", ("split_kv",), []),
    ("split_kv_str", ("split_kv",), "disabled"),
    ("requested_policy_fixed", ("split_kv", "requested_split_kv_policy"), "fixed"),
    ("requested_policy_auto", ("split_kv", "requested_split_kv_policy"), "auto"),
    ("requested_policy_none", ("split_kv", "requested_split_kv_policy"), None),
    ("requested_policy_bool", ("split_kv", "requested_split_kv_policy"), True),
    ("actual_policy_fixed", ("split_kv", "actual_split_kv_policy"), "fixed"),
    ("actual_policy_auto", ("split_kv", "actual_split_kv_policy"), "auto"),
    ("actual_policy_none", ("split_kv", "actual_split_kv_policy"), None),
    ("actual_size_set", ("split_kv", "actual_split_kv_size"), 128),
    ("actual_size_false", ("split_kv", "actual_split_kv_size"), False),
    ("actual_size_str", ("split_kv", "actual_split_kv_size"), "1"),
    ("actual_count_two", ("split_kv", "actual_split_kv_count"), 2),
    ("actual_count_bool", ("split_kv", "actual_split_kv_count"), True),
    ("actual_count_float", ("split_kv", "actual_split_kv_count"), 1.0),
    ("actual_count_str", ("split_kv", "actual_split_kv_count"), "1"),
    ("actual_count_none", ("split_kv", "actual_split_kv_count"), None),
    ("boundaries_short", ("split_kv", "actual_split_boundaries"), [[0, 5]]),
    ("boundaries_long", ("split_kv", "actual_split_boundaries"), [[0, 7]]),
    ("boundaries_start_one", ("split_kv", "actual_split_boundaries"), [[1, 6]]),
    ("boundaries_bool", ("split_kv", "actual_split_boundaries"), [[False, 6]]),
    ("boundaries_float", ("split_kv", "actual_split_boundaries"), [[0, 6.0]]),
    ("boundaries_flat", ("split_kv", "actual_split_boundaries"), [0, 6]),
    ("boundaries_tuple", ("split_kv", "actual_split_boundaries"), ((0, 6),)),
    ("boundaries_str", ("split_kv", "actual_split_boundaries"), "0,6"),
    ("boundaries_none", ("split_kv", "actual_split_boundaries"), None),
    ("boundaries_empty", ("split_kv", "actual_split_boundaries"), []),
    (
        "boundaries_two",
        ("split_kv", "actual_split_boundaries"),
        [[0, 6], [6, 12]],
    ),
    ("split_merge_order_bad", ("split_kv", "split_kv_merge_order"), "arrival_order"),
    ("split_accum_dtype_bad", ("split_kv", "split_kv_accum_dtype"), "bf16"),
    ("split_downcast_bad", ("split_kv", "split_kv_downcast_at"), "per_split"),
    ("split_backend_empty", ("split_kv", "split_kv_backend"), ""),
    ("split_backend_blank", ("split_kv", "split_kv_backend"), "   "),
    ("split_backend_none", ("split_kv", "split_kv_backend"), None),
    ("split_fallback_true", ("split_kv", "split_kv_fallback"), True),
    ("split_fallback_int", ("split_kv", "split_kv_fallback"), 1),
    ("split_fallback_none", ("split_kv", "split_kv_fallback"), None),
    ("split_fallback_reason_set", ("split_kv", "split_kv_fallback_reason"), "fallback"),
    ("split_fallback_reason_empty", ("split_kv", "split_kv_fallback_reason"), ""),
    ("split_fallback_reason_int", ("split_kv", "split_kv_fallback_reason"), 123),
]


@pytest.mark.parametrize(
    ("name", "path", "value"),
    _PROVENANCE_VALUE_CASES,
    ids=[case[0] for case in _PROVENANCE_VALUE_CASES],
)
def test_wan_provenance_rejects_bad_values_cpu(
    name, path, value, monkeypatch, allow_cpu_wrapper_inputs
):
    op = _FakeFA4()
    core = _CorruptibleCore(op, corrupt=_corrupt_provenance(_prov_set(path, value)))
    wrapper = WanAttentionFA4(core=core)
    q, k, v = _cpu_inputs()
    with pytest.raises(RuntimeError, match=f"WanAttentionFA4.*{path[-1]}"):
        wrapper(q, k, v)
    assert core.calls == 1 and len(op.calls) == 1


def test_wan_accepts_valid_provenance_and_merges_fields_cpu(
    monkeypatch, allow_cpu_wrapper_inputs
):
    op = _FakeFA4()
    core = _CorruptibleCore(
        op,
        corrupt=lambda result: DeterministicAttentionCoreResult(
            out=result.out,
            lse=result.lse,
            provenance=_valid_provenance(6),
        ),
    )
    wrapper = WanAttentionFA4(core=core)
    q, k, v = _cpu_inputs()
    result = wrapper.forward_with_lse(q, k, v)
    assert result.out.shape == q.shape
    assert result.provenance["contract"] == CONTRACT
    assert result.provenance["heads"] == 12
    assert result.provenance["q_tokens"] == 4
    assert result.provenance["kv_tokens"] == 6
    assert result.provenance["strict_core_id"] == STRICT_ATTENTION_PRODUCTION_CORE_ID
    assert result.provenance["split_kv"]["actual_split_boundaries"] == [[0, 6]]
    assert core.calls == 1 and len(op.calls) == 1


_RESULT_CORRUPTIONS = [
    (
        "out_shape",
        lambda result: DeterministicAttentionCoreResult(
            out=result.out[:, :-1],
            lse=result.lse,
            provenance=result.provenance,
        ),
        "out must match q shape",
    ),
    (
        "out_dtype",
        lambda result: DeterministicAttentionCoreResult(
            out=result.out.float(),
            lse=result.lse,
            provenance=result.provenance,
        ),
        "out must match q shape",
    ),
    (
        "lse_shape",
        lambda result: DeterministicAttentionCoreResult(
            out=result.out,
            lse=result.lse[:, :, :-1],
            provenance=result.provenance,
        ),
        "lse must be FP32",
    ),
    (
        "lse_dtype",
        lambda result: DeterministicAttentionCoreResult(
            out=result.out,
            lse=result.lse.to(torch.bfloat16),
            provenance=result.provenance,
        ),
        "lse must be FP32",
    ),
    (
        "result_type",
        lambda result: types.SimpleNamespace(
            out=result.out,
            lse=result.lse,
            provenance=result.provenance,
        ),
        "expected DeterministicAttentionCoreResult",
    ),
    (
        "out_not_tensor",
        lambda result: DeterministicAttentionCoreResult(
            out=None,
            lse=result.lse,
            provenance=result.provenance,
        ),
        "out and lse must be tensors",
    ),
]


@pytest.mark.parametrize(
    ("name", "corrupt", "match"),
    _RESULT_CORRUPTIONS,
    ids=[case[0] for case in _RESULT_CORRUPTIONS],
)
def test_wan_rejects_malformed_core_results_cpu(
    name, corrupt, match, monkeypatch, allow_cpu_wrapper_inputs
):
    op = _FakeFA4()
    core = _CorruptibleCore(op, corrupt=corrupt)
    wrapper = WanAttentionFA4(core=core)
    q, k, v = _cpu_inputs()
    with pytest.raises(RuntimeError, match=match):
        wrapper(q, k, v)
    assert core.calls == 1 and len(op.calls) == 1
    assert wrapper.last_provenance is None


def test_wan_forward_with_lse_matches_call_and_gradient_path_cpu(
    monkeypatch, allow_cpu_wrapper_inputs
):
    op = _FakeFA4(lse_requires_grad=True)
    core = _fake_core(monkeypatch, op)
    wrapper = WanAttentionFA4(core=core)
    q, k, v = _cpu_inputs()
    grad_out = torch.randn_like(q)
    call_result, _ = _run_candidate(wrapper, q, k, v, grad_out, with_lse=False)
    lse_result, lse = _run_candidate(wrapper, q, k, v, grad_out, with_lse=True)
    assert lse is not None
    assert lse.shape == (1, 12, 4)
    assert lse.dtype is torch.float32
    assert torch.isfinite(lse).all()
    assert lse.requires_grad is False
    _assert_results_bits(call_result, lse_result, prefix="call_vs_forward_with_lse")
    with torch.no_grad():
        no_grad_out = wrapper(q, k, v)
    assert_bits_equal(no_grad_out, call_result.out, name="no_grad_vs_grad_out")


def test_wan_noncontiguous_inputs_match_contiguous_cpu(
    monkeypatch, allow_cpu_wrapper_inputs
):
    op = _FakeFA4()
    core = _fake_core(monkeypatch, op)
    wrapper = WanAttentionFA4(core=core)
    base_q = torch.randn(1, 4, 24, 128, dtype=torch.bfloat16, requires_grad=True)
    base_k = torch.randn(1, 6, 24, 128, dtype=torch.bfloat16, requires_grad=True)
    base_v = torch.randn(1, 6, 24, 128, dtype=torch.bfloat16, requires_grad=True)
    q_nc = base_q[:, :, ::2, :]
    k_nc = base_k[:, :, ::2, :]
    v_nc = base_v[:, :, ::2, :]
    assert not q_nc.is_contiguous()
    assert not k_nc.is_contiguous()
    assert not v_nc.is_contiguous()
    grad_out = torch.randn(1, 4, 12, 128, dtype=torch.bfloat16)

    out_nc = wrapper(q_nc, k_nc, v_nc)
    dq_base, dk_base, dv_base = torch.autograd.grad(
        out_nc, (base_q, base_k, base_v), grad_out
    )
    assert all(
        call["q_contiguous"] and call["k_contiguous"] and call["v_contiguous"]
        for call in op.calls
    )

    q_contig = q_nc.detach().contiguous().requires_grad_(True)
    k_contig = k_nc.detach().contiguous().requires_grad_(True)
    v_contig = v_nc.detach().contiguous().requires_grad_(True)
    out_contig = wrapper(q_contig, k_contig, v_contig)
    dq_contig, dk_contig, dv_contig = torch.autograd.grad(
        out_contig, (q_contig, k_contig, v_contig), grad_out
    )
    assert_bits_equal(out_nc, out_contig, name="noncontig_out")
    assert_bits_equal(dq_base[:, :, ::2, :], dq_contig, name="noncontig_dq")
    assert_bits_equal(dk_base[:, :, ::2, :], dk_contig, name="noncontig_dk")
    assert_bits_equal(dv_base[:, :, ::2, :], dv_contig, name="noncontig_dv")


def test_wan_missing_fa4_fails_closed_without_fallback_cpu(monkeypatch):
    import rl_engine.backends.cuda.attention.flash_attn as flash_attn_module

    def unavailable():
        raise StrictFlashAttentionUnavailable("missing FA4 CuTe package")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("fallback must never execute for WanAttentionFA4")

    monkeypatch.setattr(flash_attn_module, "_load_fa4_cute_op", unavailable)
    monkeypatch.setattr(RLKernelDeterministicAttentionCore, "__init__", forbidden)
    monkeypatch.setattr(NativeAttentionOp, "__call__", forbidden)
    with pytest.raises(StrictFlashAttentionUnavailable, match="missing FA4"):
        WanAttentionFA4()


def test_wan_module_lazy_entrypoints_fail_closed_when_fa4_unavailable_cpu(monkeypatch):
    import rl_engine.backends.cuda.attention.flash_attn as flash_attn_module

    def unavailable():
        raise StrictFlashAttentionUnavailable("missing FA4 CuTe package")

    monkeypatch.setattr(flash_attn_module, "_load_fa4_cute_op", unavailable)
    monkeypatch.setattr(wan_module, "_DEFAULT_WRAPPER", None)
    q, k, v = _cpu_inputs()
    for call in (
        lambda: wan_module.readback(),
        lambda: wan_module.attention(q, k, v),
        lambda: wan_module.forward_with_lse(q, k, v),
    ):
        with pytest.raises(StrictFlashAttentionUnavailable, match="missing FA4"):
            call()
        assert wan_module._DEFAULT_WRAPPER is None


def test_wan_real_core_unit_guard_helpers_cpu(monkeypatch):
    op = _FakeFA4()
    core = _fake_core(monkeypatch, op)
    q, k, v = _cpu_inputs()
    result = core.forward_bshd_with_lse(
        q,
        k,
        v,
        causal=False,
        scale=SCALE,
        output_dtype=q.dtype,
    )
    assert result.out.shape == q.shape
    assert result.provenance["num_splits"] == 1
    assert result.provenance["deterministic_backward"] is True
    assert result.provenance["split_kv"]["actual_split_boundaries"] == [[0, 6]]


# --------------------------------------------------------------------------- #
# GPU qualification tests (H20 target; require CUDA + FA4 CuTe package)
# --------------------------------------------------------------------------- #


def _accuracy_shapes() -> list[WanAttentionShape]:
    shapes = [
        WanAttentionShape("self", heads, tokens, tokens)
        for heads in (12, 24)
        for tokens in (1, 127, 128, 129, 512, 1024, 2048)
    ]
    shapes.extend(
        [
            WanAttentionShape("self", 24, 2640, 2640),
            WanAttentionShape("self", 12, 9360, 9360),
        ]
    )
    shapes.extend(
        WanAttentionShape("cross", heads, sq, skv)
        for heads in (12, 24)
        for skv in (512, 1024)
        for sq in (1, 127, 512, 1024, 2048)
    )
    shapes.extend(
        [
            WanAttentionShape("cross", 12, 9360, 512),
            WanAttentionShape("cross", 24, 2640, 1024),
        ]
    )
    return shapes


_ACCURACY_SHAPES = _accuracy_shapes()


@pytest.mark.cuda_only
@requires_cuda
@pytest.mark.parametrize(
    "shape",
    _ACCURACY_SHAPES,
    ids=[shape.label for shape in _ACCURACY_SHAPES],
)
def test_wan_accuracy_gpu(shape):
    wrapper = WanAttentionFA4()
    inputs = make_wan_inputs(shape, device="cuda")
    candidate, lse = _run_candidate(
        wrapper,
        inputs.q,
        inputs.k,
        inputs.v,
        inputs.grad_out,
        with_lse=True,
    )
    reference = native_fp32_attention_reference(
        inputs.q,
        inputs.k,
        inputs.v,
        inputs.grad_out,
    )
    rms_report = check_reference_rms(reference, label=shape.label)
    assert rms_report["passed"]
    comparison = compare_attention_results(candidate, reference, dtype=torch.bfloat16)
    assert comparison["passed"], comparison
    assert lse is not None
    assert lse.shape == (shape.batch, shape.heads, shape.q_tokens)
    assert lse.dtype is torch.float32
    assert torch.isfinite(lse).all()
    assert lse.requires_grad is False
    provenance = wrapper.last_provenance
    assert provenance["contract"] == CONTRACT
    assert provenance["strict_core_id"] == STRICT_ATTENTION_PRODUCTION_CORE_ID
    assert provenance["strict_schedule"] == STRICT_ATTENTION_FA4_SCHEDULE_ID
    assert provenance["attention_backend"] == DEFAULT_BACKEND_ID
    assert provenance["num_splits"] == 1
    assert provenance["deterministic_backward"] is True
    assert provenance["split_kv"]["actual_split_kv_policy"] == "disabled"
    assert provenance["fallback"] is False
    assert provenance["reference_only"] is False
    assert provenance["production_ready"] is True
    assert provenance["native_attention_arithmetic"] is True
    assert str(provenance["fa_package_version"]).strip()
    assert provenance["fa_api_source"] in (
        "flash_attn.cute.interface",
        "vllm.vllm_flash_attn.cute.interface",
    )


def _repeat_shapes() -> list[WanAttentionShape]:
    shapes = [
        WanAttentionShape("self", heads, tokens, tokens)
        for heads in (12, 24)
        for tokens in (128, 1024, 9360)
    ]
    shapes.extend(
        WanAttentionShape("cross", heads, sq, skv)
        for heads in (12, 24)
        for skv in (512, 1024)
        for sq in (128, 1024, 9360)
    )
    return shapes


_REPEAT_SHAPES = _repeat_shapes()


@pytest.mark.cuda_only
@requires_cuda
@pytest.mark.parametrize(
    "shape",
    _REPEAT_SHAPES,
    ids=[shape.label for shape in _REPEAT_SHAPES],
)
def test_wan_exact_repeats_gpu(shape):
    wrapper = WanAttentionFA4()
    fresh_wrapper = WanAttentionFA4()
    inputs = make_wan_inputs(shape, device="cuda")

    with torch.no_grad():
        out_same_1 = wrapper(inputs.q, inputs.k, inputs.v)
        out_same_2 = wrapper(inputs.q, inputs.k, inputs.v)
        out_new = fresh_wrapper(inputs.q, inputs.k, inputs.v)
        lse_result_1 = wrapper.forward_with_lse(inputs.q, inputs.k, inputs.v)
        lse_result_same = wrapper.forward_with_lse(inputs.q, inputs.k, inputs.v)
        lse_result_2 = fresh_wrapper.forward_with_lse(inputs.q, inputs.k, inputs.v)
    assert_bits_equal(out_same_1, out_same_2, name="forward_only_same_instance")
    assert_bits_equal(out_same_1, out_new, name="forward_only_new_instance")
    assert_bits_equal(
        lse_result_1.out,
        out_same_1,
        name="forward_with_lse_vs_call",
    )
    assert_bits_equal(
        lse_result_1.lse,
        lse_result_same.lse,
        name="lse_repeat_same_instance",
    )
    assert_bits_equal(
        lse_result_1.lse,
        lse_result_2.lse,
        name="lse_repeat_new_instance",
    )
    assert lse_result_1.lse.shape == (shape.batch, shape.heads, shape.q_tokens)
    assert lse_result_1.lse.dtype is torch.float32
    assert torch.isfinite(lse_result_1.lse).all()
    assert lse_result_1.lse.requires_grad is False

    result_same_1, _ = _run_candidate(
        wrapper, inputs.q, inputs.k, inputs.v, inputs.grad_out
    )
    result_same_2, _ = _run_candidate(
        wrapper, inputs.q, inputs.k, inputs.v, inputs.grad_out
    )
    result_new, _ = _run_candidate(
        fresh_wrapper, inputs.q, inputs.k, inputs.v, inputs.grad_out
    )
    assert_bits_equal(
        out_same_1,
        result_same_1.out,
        name="no_grad_vs_grad_forward_out",
    )
    _assert_results_bits(result_same_1, result_same_2, prefix="repeat_same_instance")
    _assert_results_bits(result_same_1, result_new, prefix="repeat_new_instance")
    provenance = wrapper.last_provenance
    assert provenance["deterministic_backward"] is True
    assert provenance["num_splits"] == 1
    assert provenance["split_kv"]["actual_split_kv_policy"] == "disabled"
    assert str(provenance["fa_package_version"]).strip()


def _batch_cases():
    cases = []
    for heads in (12, 24):
        for tokens in (128, 1024, 9360):
            for batch in (2, 3):
                shape = WanAttentionShape("self", heads, tokens, tokens, batch=batch)
                cases.append((shape, batch, None))
    for heads in (12, 24):
        for skv in (512, 1024):
            for sq in (128, 1024, 9360):
                for batch in (2, 3):
                    for shared_text in (False, True):
                        shape = WanAttentionShape("cross", heads, sq, skv, batch=batch)
                        cases.append((shape, batch, shared_text))
    return cases


_BATCH_CASES = _batch_cases()


def _batch_case_id(case):
    shape, batch, shared = case
    suffix = "" if shared is None else f"-shared{int(shared)}"
    return f"{shape.kind}-h{shape.heads}-q{shape.q_tokens}-kv{shape.kv_tokens}-b{batch}{suffix}"


@pytest.mark.cuda_only
@requires_cuda
@pytest.mark.parametrize(
    ("shape", "batch_size", "shared_text"),
    _BATCH_CASES,
    ids=[_batch_case_id(case) for case in _BATCH_CASES],
)
def test_wan_alone_vs_batch_gpu(shape, batch_size, shared_text):
    wrapper = WanAttentionFA4()
    inputs = make_wan_inputs(shape, device="cuda")
    if shared_text:
        assert shared_text is not None
        for index in range(1, batch_size):
            inputs.k[index : index + 1].copy_(inputs.k[0:1])
            inputs.v[index : index + 1].copy_(inputs.v[0:1])

    tracked = [0, batch_size - 1]
    alone: dict[int, WanAttentionReferenceResult] = {}
    for index in tracked:
        alone_result, _ = _run_candidate(
            wrapper,
            inputs.q[index : index + 1].contiguous(),
            inputs.k[index : index + 1].contiguous(),
            inputs.v[index : index + 1].contiguous(),
            inputs.grad_out[index : index + 1].contiguous(),
        )
        alone[index] = alone_result

    batch_result, _ = _run_candidate(
        wrapper,
        inputs.q,
        inputs.k,
        inputs.v,
        inputs.grad_out,
    )
    for index in tracked:
        _assert_results_bits(
            WanAttentionReferenceResult(
                out=batch_result.out[index : index + 1],
                dq=batch_result.dq[index : index + 1],
                dk=batch_result.dk[index : index + 1],
                dv=batch_result.dv[index : index + 1],
            ),
            alone[index],
            prefix=f"batch_sample_{index}",
        )

    permutation = [1, 0] if batch_size == 2 else [2, 0, 1]
    perm_tensor = torch.tensor(permutation, device="cuda", dtype=torch.long)
    shuffled_result, _ = _run_candidate(
        wrapper,
        inputs.q.index_select(0, perm_tensor),
        inputs.k.index_select(0, perm_tensor),
        inputs.v.index_select(0, perm_tensor),
        inputs.grad_out.index_select(0, perm_tensor),
    )
    for index in tracked:
        new_index = permutation.index(index)
        _assert_results_bits(
            WanAttentionReferenceResult(
                out=shuffled_result.out[new_index : new_index + 1],
                dq=shuffled_result.dq[new_index : new_index + 1],
                dk=shuffled_result.dk[new_index : new_index + 1],
                dv=shuffled_result.dv[new_index : new_index + 1],
            ),
            alone[index],
            prefix=f"shuffled_sample_{index}_at_{new_index}",
        )


@pytest.mark.cuda_only
@requires_cuda
def test_wan_forward_with_lse_call_bits_gpu():
    shape = WanAttentionShape("self", 12, 128, 128)
    inputs = make_wan_inputs(shape, device="cuda")
    wrapper = WanAttentionFA4()
    call_result, _ = _run_candidate(
        wrapper,
        inputs.q,
        inputs.k,
        inputs.v,
        inputs.grad_out,
        with_lse=False,
    )
    lse_result, lse = _run_candidate(
        wrapper,
        inputs.q,
        inputs.k,
        inputs.v,
        inputs.grad_out,
        with_lse=True,
    )
    assert lse is not None
    assert lse.shape == (1, 12, 128)
    assert lse.dtype is torch.float32
    assert torch.isfinite(lse).all()
    assert lse.requires_grad is False
    _assert_results_bits(call_result, lse_result, prefix="gpu_call_vs_forward_with_lse")


@pytest.mark.cuda_only
@requires_cuda
def test_wan_noncontiguous_inputs_gpu():
    shape = WanAttentionShape("cross", 12, 128, 512)
    inputs = make_wan_inputs(shape, device="cuda")
    wrapper = WanAttentionFA4()
    q_base = torch.zeros(
        1,
        shape.q_tokens,
        shape.heads * 2,
        HEAD_DIM,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    k_base = torch.zeros(
        1,
        shape.kv_tokens,
        shape.heads * 2,
        HEAD_DIM,
        device="cuda",
        dtype=torch.bfloat16,
        requires_grad=True,
    )
    v_base = torch.zeros_like(k_base, requires_grad=True)
    with torch.no_grad():
        q_base[:, :, ::2, :].copy_(inputs.q)
        k_base[:, :, ::2, :].copy_(inputs.k)
        v_base[:, :, ::2, :].copy_(inputs.v)
    q_nc = q_base[:, :, ::2, :]
    k_nc = k_base[:, :, ::2, :]
    v_nc = v_base[:, :, ::2, :]
    assert not q_nc.is_contiguous()
    out_nc = wrapper(q_nc, k_nc, v_nc)
    dq_base, dk_base, dv_base = torch.autograd.grad(
        out_nc, (q_base, k_base, v_base), inputs.grad_out
    )

    candidate = WanAttentionReferenceResult(
        out=out_nc.detach(),
        dq=dq_base[:, :, ::2, :].detach(),
        dk=dk_base[:, :, ::2, :].detach(),
        dv=dv_base[:, :, ::2, :].detach(),
    )
    contiguous_candidate, _ = _run_candidate(
        wrapper,
        inputs.q,
        inputs.k,
        inputs.v,
        inputs.grad_out,
    )
    _assert_results_bits(candidate, contiguous_candidate, prefix="gpu_noncontiguous")
    reference = native_fp32_attention_reference(
        inputs.q,
        inputs.k,
        inputs.v,
        inputs.grad_out,
    )
    comparison = compare_attention_results(candidate, reference, dtype=torch.bfloat16)
    assert comparison["passed"], comparison


@pytest.mark.cuda_only
@requires_cuda
def test_wan_shared_kv_leaf_semantics_gpu():
    shape = WanAttentionShape("cross", 12, 128, 512, batch=2)
    inputs = make_wan_inputs(shape, device="cuda")
    wrapper = WanAttentionFA4()
    base_k = inputs.k[0:1].detach().clone().requires_grad_(True)
    base_v = inputs.v[0:1].detach().clone().requires_grad_(True)
    expanded_k = base_k.expand(shape.batch, -1, -1, -1)
    expanded_v = base_v.expand(shape.batch, -1, -1, -1)
    q_batch = inputs.q.detach().requires_grad_(True)
    out = wrapper(q_batch, expanded_k, expanded_v)
    dq, dk_aggregate, dv_aggregate = torch.autograd.grad(
        out, (q_batch, base_k, base_v), inputs.grad_out
    )

    reference_dk = torch.zeros_like(base_k, dtype=torch.float32)
    reference_dv = torch.zeros_like(base_v, dtype=torch.float32)
    for index in range(shape.batch):
        alone_result, _ = _run_candidate(
            wrapper,
            inputs.q[index : index + 1].contiguous(),
            inputs.k[0:1].contiguous(),
            inputs.v[0:1].contiguous(),
            inputs.grad_out[index : index + 1].contiguous(),
        )
        sample_out = out[index : index + 1].detach()
        assert_bits_equal(
            sample_out,
            alone_result.out,
            name=f"shared_kv_out_{index}",
        )
        assert_bits_equal(
            dq[index : index + 1],
            alone_result.dq,
            name=f"shared_kv_dq_{index}",
        )
        reference = native_fp32_attention_reference(
            inputs.q[index : index + 1].contiguous(),
            inputs.k[0:1].contiguous(),
            inputs.v[0:1].contiguous(),
            inputs.grad_out[index : index + 1].contiguous(),
        )
        reference_dk += reference.dk
        reference_dv += reference.dv

    from rl_engine.contracts.numerical import load_contract, resolve_tolerance

    contract = load_contract()
    for name, actual, reference in (
        ("dk", dk_aggregate.float(), reference_dk),
        ("dv", dv_aggregate.float(), reference_dv),
    ):
        limit = resolve_tolerance(
            contract,
            judgment="gradient_accuracy",
            op_class="attention",
            dtype=torch.bfloat16,
        )
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(
            actual,
            reference,
            atol=limit.atol,
            rtol=limit.rtol,
            msg=f"shared K/V aggregate {name}",
        )


@pytest.mark.cuda_only
@requires_cuda
def test_wan_real_readback_gpu():
    wrapper = WanAttentionFA4()
    readback = wrapper.readback()
    assert readback["contract"] == CONTRACT
    assert readback["strict_core_id"] == STRICT_ATTENTION_PRODUCTION_CORE_ID
    assert readback["strict_schedule"] == STRICT_ATTENTION_FA4_SCHEDULE_ID
    assert readback["backend_id"] == DEFAULT_BACKEND_ID
    assert readback["num_splits"] == 1
    assert readback["deterministic_backward"] is True
    assert readback["split_kv"]["mode"] == "disabled"
    assert readback["fallback"] is False
    assert readback["reference_only"] is False
    assert readback["fa_api_source"] in (
        "flash_attn.cute.interface",
        "vllm.vllm_flash_attn.cute.interface",
    )
    assert str(readback["fa_package_version"]).strip()


@pytest.mark.cuda_only
@requires_cuda
def test_wan_rejects_mixed_device_inputs_gpu():
    op = _FakeFA4()
    core = StrictFlashAttention4Core(_op=op, _package_version="4.test")
    wrapper = WanAttentionFA4(core=core)
    q = torch.zeros(1, 4, 12, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(1, 6, 12, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.zeros(1, 6, 12, 128, device="cpu", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="WanAttentionFA4.*v must be a CUDA tensor"):
        wrapper(q, k, v)
    with pytest.raises(ValueError, match="WanAttentionFA4.*must be a CUDA tensor"):
        wrapper(q.to("cpu"), k, k)
    assert op.calls == []
