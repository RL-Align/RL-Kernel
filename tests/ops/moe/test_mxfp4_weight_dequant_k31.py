# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi K3.1 MXFP4 Rev 4 acceptance on CPU and Hopper SM90."""

from __future__ import annotations

import ctypes
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypedDict

import pytest
import torch

from rl_engine.backends.extension import _C
from rl_engine.moe import mx_format as mx
from rl_engine.ops.moe.mxfp4_weight_dequant import (
    K31MXFP4WeightContract,
    MXFP4ContractError,
    mxfp4_apply_epilogue,
    mxfp4_dequant_provenance,
    mxfp4_dequant_weight,
    stack_k31_expert_mxfp4_weights,
    validate_e8m0_scale,
    validate_finite_scale,
    validate_k31_mxfp4_weight_pair,
)
from rl_engine.reference.moe import mxfp4_weight_dequant as ref

_HOPPER = (
    torch.version.hip is None
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (9, 0)
)
_HOPPER_ONLY = pytest.mark.skipif(not _HOPPER, reason="requires NVIDIA Hopper SM90")
_DEVICES = ["cpu", pytest.param("cuda", marks=_HOPPER_ONLY)]
_DTYPES = [torch.bfloat16, torch.float32]
_BITS = {torch.bfloat16: torch.int16, torch.float32: torch.int32}
_ASSETS = Path(__file__).resolve().parents[3] / "docs/assets/validation/kimi-k31-mxfp4-dequant"
_MAGNITUDES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


class _EpilogueGains(TypedDict):
    lora_scale: float
    out_scale: float


def _assert_bits(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    bits = _BITS.get(actual.dtype, actual.dtype)
    assert torch.equal(actual.contiguous().view(bits).cpu(), expected.contiguous().view(bits).cpu())


def _dequant(
    device: str, packed: torch.Tensor, scales: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    if device == "cuda":
        return mxfp4_dequant_weight(packed, scales, dtype=dtype)
    return (
        ref.mxfp4_dequant_bf16(packed, scales)
        if dtype == torch.bfloat16
        else (ref.mxfp4_dequant_fp32(packed, scales))
    )


def _assert_oracle(
    device: str, packed: torch.Tensor, scales: torch.Tensor, expected: torch.Tensor
) -> None:
    codec = mx.mx_dequantize(mx.MXTensor(packed.cpu(), scales.cpu(), "e2m1", tuple(expected.shape)))
    _assert_bits(codec, expected)
    for dtype in _DTYPES:
        _assert_bits(_dequant(device, packed, scales, dtype), expected.to(dtype))


def _scalar_fp32(nibble: int, code: int) -> float:
    sign = -1.0 if nibble & 8 else 1.0
    return ctypes.c_float(math.ldexp(sign * _MAGNITUDES[nibble & 7], code - 127)).value


def _scalar_rows(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    rows = []
    for row, codes in zip(packed.tolist(), scales.tolist(), strict=True):
        rows.append(
            [
                _scalar_fp32(nibble, codes[i // 16])
                for i, byte in enumerate(row)
                for nibble in (byte & 15, byte >> 4)
            ]
        )
    return torch.tensor(rows, dtype=torch.float32)


def test_nibble_order_and_pack_roundtrip() -> None:
    nibbles = mx.e2m1_encode(torch.tensor([[0.5, 1.0] * 16]))
    scales = torch.tensor([[127]], dtype=torch.uint8)
    weight = ref.pack_mxfp4_weight(nibbles, scales)
    assert weight.codes.tolist() == [[0x21] * 16]
    unpacked, actual_scales = ref.unpack_mxfp4_weight(weight)
    assert torch.equal(unpacked, nibbles) and torch.equal(scales, actual_scales)
    assert mx.e2m1_decode(unpacked)[0, :2].tolist() == [0.5, 1.0]
    with pytest.raises(MXFP4ContractError, match="nibbles"):
        ref.pack_mxfp4_weight(nibbles + 16, scales)


@pytest.mark.parametrize("device", _DEVICES)
def test_exhaustive_4080_ieee_pairs(device: str) -> None:
    nibbles = torch.arange(16, dtype=torch.uint8).repeat(255, 2)
    packed = mx.pack_nibbles(nibbles).to(device)
    scales = torch.arange(255, dtype=torch.uint8, device=device).view(-1, 1)
    expected = torch.tensor(
        [[_scalar_fp32(n, code) for n in range(16)] * 2 for code in range(255)],
        dtype=torch.float32,
    )
    _assert_oracle(device, packed, scales, expected)
    for dtype, subnormal, neg_zero, inf_bits in (
        (torch.float32, 0x00400000, -0x80000000, 0x7F800000),
        (torch.bfloat16, 0x0040, -0x8000, 0x7F80),
    ):
        actual = _dequant(device, packed, scales, dtype).cpu()[:, :16]
        bits = actual.view(_BITS[dtype])
        assert bits[0, 2] == subnormal
        assert torch.all(bits[:, 8] == neg_zero) and torch.all(bits[:, 0] == 0)
        inf_nibbles = {253: [6, 7, 14, 15], 254: [4, 5, 6, 7, 12, 13, 14, 15]}
        assert torch.isinf(actual).nonzero().tolist() == [
            [code, n] for code, ns in inf_nibbles.items() for n in ns
        ]
        for code, ns in inf_nibbles.items():
            for n in ns:
                assert bits[code, n] == (inf_bits + neg_zero if n & 8 else inf_bits)
    scales[-1] = 255
    with pytest.raises(ValueError, match="255"):
        _dequant(device, packed, scales, torch.bfloat16)


def _config() -> dict:
    return {
        "num_hidden_layers": 93,
        "first_k_dense_replace": 1,
        "num_experts": 896,
        "routed_expert_hidden_size": 3584,
        "moe_intermediate_size": 3072,
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "mxfp4-pack-quantized",
            "quantization_status": "compressed",
            "ignore": [
                r"re:.*self_attn.*",
                r"re:.*shared_experts.*",
                r"re:.*mlp\.(gate|up|gate_up|down)_proj.*",
                r"re:.*block_sparse_moe\.gate$",
                r"re:.*block_sparse_moe\.routed_expert_(up|down)_proj.*",
                r"re:.*lm_head.*",
                r"re:.*vision_tower.*",
                r"re:.*mm_projector.*",
            ],
            "config_groups": {
                "group_0": {
                    "format": "mxfp4-pack-quantized",
                    "targets": ["Linear"],
                    "input_activations": None,
                    "output_activations": None,
                    "weights": {
                        "type": "float",
                        "num_bits": 4,
                        "symmetric": True,
                        "group_size": 32,
                        "scale_dtype": "torch.uint8",
                        "dynamic": False,
                        "strategy": "group",
                        "actorder": None,
                        "block_structure": None,
                        "zp_dtype": None,
                    },
                }
            },
        },
    }


def test_checkpoint_contract_raw_and_normalized_configs() -> None:
    text = _config()
    contract = K31MXFP4WeightContract.from_config({"text_config": text})
    assert contract == K31MXFP4WeightContract.from_text_config(SimpleNamespace(**text))
    for optional_key in ("actorder", "block_structure"):
        trimmed = _config()
        del trimmed["quantization_config"]["config_groups"]["group_0"]["weights"][optional_key]
        assert contract == K31MXFP4WeightContract.from_text_config(trimmed)
    raw = text.pop("quantization_config")
    group = raw.pop("config_groups")["group_0"]
    weights = group["weights"]
    weights["weight_type"] = weights.pop("type")
    text["quantization"] = SimpleNamespace(**raw, targets=tuple(group["targets"]), **weights)
    assert contract == K31MXFP4WeightContract.from_config(SimpleNamespace(**text))
    assert (
        contract.checkpoint_projection(
            "language_model.model.layers.92.block_sparse_moe.experts.895.w3.weight_scale"
        )
        == "w3"
    )
    assert [contract.logical_shape(p) for p in ("w1", "w2", "w3", "w13")] == [
        (3072, 3584),
        (3584, 3072),
        (3072, 3584),
        (6144, 3584),
    ]
    assert "k31-mxfp4-dequant-cuda-v1" in mxfp4_dequant_provenance().values()
    assert "k31-mxfp4-epilogue-cuda-v1" in mxfp4_dequant_provenance().values()


@pytest.mark.parametrize(
    "path,bad",
    [
        (("quant_method",), "fp8"),
        (("format",), "dense"),
        (("quantization_status",), "uncompressed"),
        (("ignore",), ["re:.*experts.*"]),
        (("config_groups", "group_0", "targets"), ["Embedding"]),
        (("config_groups", "group_0", "input_activations"), {}),
        (("config_groups", "group_0", "output_activations"), {}),
        (("config_groups", "group_0", "weights", "group_size"), 16),
        (("config_groups", "group_0", "weights", "scale_dtype"), "torch.float32"),
        (("config_groups", "group_0", "weights", "num_bits"), 8),
        (("config_groups", "group_0", "weights", "type"), "int"),
        (("config_groups", "group_0", "weights", "dynamic"), True),
        (("config_groups", "group_0", "weights", "symmetric"), False),
        (("config_groups", "group_0", "weights", "strategy"), "tensor"),
        (("config_groups", "group_0", "weights", "actorder"), "group"),
        (("config_groups", "group_0", "weights", "block_structure"), [32]),
        (("config_groups", "group_0", "weights", "zp_dtype"), "torch.uint8"),
    ],
)
def test_rejects_unpinned_quant_config(path: tuple[str, ...], bad: object) -> None:
    text = _config()
    target = text["quantization_config"]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = bad
    with pytest.raises(MXFP4ContractError, match=path[-1]):
        K31MXFP4WeightContract.from_text_config(text)
    if path[-1] == "actorder":
        normalized = SimpleNamespace(
            quant_method="compressed-tensors",
            format="mxfp4-pack-quantized",
            quantization_status="compressed",
            ignore=tuple(text["quantization_config"]["ignore"]),
            targets=("Linear",),
            num_bits=4,
            symmetric=True,
            group_size=32,
            scale_dtype="torch.uint8",
            dynamic=False,
            weight_type="float",
            actorder="group",
        )
        with pytest.raises(MXFP4ContractError, match="actorder"):
            K31MXFP4WeightContract.validate_quantization_metadata(normalized, normalized=True)


@pytest.mark.parametrize(
    "suffix",
    [
        "layers.0.block_sparse_moe.experts.0.w1",
        "layers.93.block_sparse_moe.experts.0.w1",
        "layers.1.block_sparse_moe.experts.896.w1",
        "layers.1.block_sparse_moe.experts.0.w1.weight",
        "layers.1.block_sparse_moe.shared_experts.w1",
        "layers.1.block_sparse_moe.gate",
        "layers.1.block_sparse_moe.routed_expert_up_proj",
        "layers.0.mlp.down_proj",
        "layers.1.self_attn.q_proj",
        "lm_head",
        "vision_tower",
        "mm_projector",
    ],
)
def test_rejects_nonexpert_checkpoint_keys(suffix: str) -> None:
    with pytest.raises(MXFP4ContractError, match="expert key"):
        K31MXFP4WeightContract().checkpoint_projection(suffix)


@pytest.mark.parametrize(
    "shape,scale_shape,packed_dtype,scale_device,match",
    [
        ((2, 16), (1, 1), torch.uint8, "cpu", "leading"),
        ((2, 2, 16), (1, 2, 1), torch.uint8, "cpu", "leading"),
        ((2, 16), (1, 2, 1), torch.uint8, "cpu", "rank"),
        ((2, 15), (2, 1), torch.uint8, "cpu", "block-32"),
        ((2, 0), (2, 0), torch.uint8, "cpu", "block-32"),
        ((2, 16), (2, 1), torch.uint8, "meta", "same device"),
        ((2, 16), (2, 1), torch.bfloat16, "cpu", "uint8"),
        ((2, 16), (2, 1), torch.float32, "cpu", "uint8"),
    ],
)
def test_weight_metadata_guards(shape, scale_shape, packed_dtype, scale_device, match) -> None:
    packed = torch.zeros(shape, dtype=packed_dtype)
    scales = torch.zeros(scale_shape, dtype=torch.uint8, device=scale_device)
    for fn in (validate_k31_mxfp4_weight_pair, ref.mxfp4_dequant_fp32, mxfp4_dequant_weight):
        with pytest.raises(MXFP4ContractError, match=match):
            fn(packed, scales)


@pytest.mark.parametrize("missing", ["dequant_bf16", "dequant_fp32", "epilogue"])
def test_partial_extension_fails_closed(monkeypatch, missing):
    from rl_engine.backends.cuda.moe import mxfp4_weight_dequant as backend

    ext = SimpleNamespace()
    for name in ("dequant_bf16", "dequant_fp32", "epilogue"):
        if name != missing:
            setattr(ext, "k31_mxfp4_" + name, lambda: None)
    monkeypatch.setattr(backend, "_C", ext)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (9, 0))
    monkeypatch.setattr(torch.version, "hip", None)
    with pytest.raises(RuntimeError, match="k31_mxfp4_" + missing):
        backend._require_sm90(torch.device("cuda"))


@pytest.mark.parametrize("device", _DEVICES)
def test_single_block_epilogue_scales(device: str) -> None:
    # One K=32 block per row. Independent pre-scaled products are exact here.
    x = torch.tensor([[1.0, 0.5], [-2.0, 1.0]], device=device).repeat(1, 16)
    w = torch.tensor([[1.5, 1.0], [0.5, -3.0]], device=device).repeat(1, 16)
    rows = torch.tensor([126, 129], dtype=torch.uint8, device=device)
    cols = torch.tensor([128, 125], dtype=torch.uint8, device=device)
    acc = (x[:, None, :] * w[None, :, :]).sum(-1)
    scaled_x = x * x.new_tensor([[0.5], [4.0]])
    scaled_w = w * w.new_tensor([[2.0], [0.25]])
    expected = (scaled_x[:, None, :] * scaled_w[None, :, :]).sum(-1).bfloat16()
    epilogue = mxfp4_apply_epilogue if device == "cuda" else ref.mxfp4_epilogue
    out = epilogue(acc, validate_e8m0_scale(rows), validate_e8m0_scale(cols))
    assert isinstance(out, torch.Tensor)
    _assert_bits(out, expected)


@_HOPPER_ONLY
def test_repeated_validated_calls_do_not_extract_scalars(monkeypatch):
    codes = torch.full((2, 16), 0x22, dtype=torch.uint8, device="cuda")
    weight = validate_k31_mxfp4_weight_pair(codes, codes.new_full((2, 1), 127))
    rows = validate_e8m0_scale(codes.new_full((2,), 127))
    routing = validate_finite_scale(torch.ones(2, device="cuda"))

    def reject_item(*args, **kwargs):
        pytest.fail("unexpected scalar read after validation")

    with monkeypatch.context() as patch:
        patch.setattr(torch.Tensor, "item", reject_item)
        for _ in range(2):
            acc = mxfp4_dequant_weight(weight, dtype=torch.float32)
            out = mxfp4_apply_epilogue(acc, row_scale=rows, out_scale_vec=routing)
    assert isinstance(out, torch.Tensor)
    _assert_bits(out, torch.ones_like(out))


def test_load_guards_and_cpu_dispatch() -> None:
    packed = torch.zeros((2, 16), dtype=torch.uint8)
    scales = torch.full((2, 1), 255, dtype=torch.uint8)
    with pytest.raises(MXFP4ContractError, match="255"):
        validate_k31_mxfp4_weight_pair(packed, scales)
    with pytest.raises(MXFP4ContractError, match="255"):
        validate_e8m0_scale(scales[:, 0])
    with pytest.raises(MXFP4ContractError, match="non-finite"):
        validate_finite_scale(torch.tensor([1.0, float("inf")]))
    with pytest.raises(MXFP4ContractError, match="SM90"):
        mxfp4_dequant_weight(packed, scales.fill_(127))
    with pytest.raises(MXFP4ContractError, match="SM90"):
        mxfp4_apply_epilogue(torch.ones(1, 1))
    with pytest.raises(MXFP4ContractError, match="expected exactly one packed"):
        stack_k31_expert_mxfp4_weights([{"w1.weight": torch.ones(1, 32, dtype=torch.bfloat16)}])


def _bits_digest(*values: torch.Tensor) -> str:
    return hashlib.sha256(
        b"".join(x.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes() for x in values)
    ).hexdigest()


@pytest.mark.parametrize("device", _DEVICES)
def test_fingerprint_across_chunk_boundaries(device: str, monkeypatch: pytest.MonkeyPatch):
    from rl_engine.contracts.operators import mxfp4_weight

    monkeypatch.setattr(mxfp4_weight, "_FINGERPRINT_CHUNK_BYTES", 17)
    packed = torch.arange(96, device=device, dtype=torch.uint8).view(2, 3, 16)
    scales = torch.arange(6, device=device, dtype=torch.uint8).view(2, 3, 1)
    vec = torch.arange(23, device=device, dtype=torch.float32)
    handle = validate_k31_mxfp4_weight_pair(packed, scales)
    assert handle.fingerprint == _bits_digest(packed, scales)
    assert validate_finite_scale(vec).fingerprint == _bits_digest(vec)


def test_clone_first_validates_and_hashes_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    packed = torch.full((2, 16), 0x21, dtype=torch.uint8)
    scales = torch.full((2, 1), 127, dtype=torch.uint8)
    row = torch.full((2,), 128, dtype=torch.uint8)
    routing = torch.ones(2)
    initial = [_bits_digest(packed, scales), _bits_digest(row), _bits_digest(routing)]
    original_clone = torch.Tensor.clone
    mutations = {
        packed.data_ptr(): 0x88,
        scales.data_ptr(): 255,
        row.data_ptr(): 255,
        routing.data_ptr(): float("inf"),
    }

    def clone_then_mutate(tensor: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        copy = original_clone(tensor, *args, **kwargs)
        if tensor.data_ptr() in mutations:
            tensor.view(-1).fill_(mutations.pop(tensor.data_ptr()))
        return copy

    monkeypatch.setattr(torch.Tensor, "clone", clone_then_mutate)
    handles = (
        validate_k31_mxfp4_weight_pair(packed, scales),
        validate_e8m0_scale(row),
        validate_finite_scale(routing),
    )
    assert [handle.fingerprint for handle in handles] == initial
    assert not mutations
    # The snapshot still contains the bad code after the caller has been repaired.
    bad = torch.full((1,), 255, dtype=torch.uint8)
    mutations[bad.data_ptr()] = 127
    with pytest.raises(MXFP4ContractError, match="255"):
        validate_e8m0_scale(bad)
    assert bad.item() == 127


@_HOPPER_ONLY
@pytest.mark.parametrize("dtype", _DTYPES)
def test_unaligned_contiguous_at_direct_and_public_boundary(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    buf = torch.arange(33, dtype=torch.uint8, device="cuda")
    packed = buf[1:].view(2, 16)
    scales = torch.tensor([[0], [254]], dtype=torch.uint8, device="cuda")
    assert packed.is_contiguous() and packed.data_ptr() % 16 == 1
    name = "k31_mxfp4_dequant_bf16" if dtype == torch.bfloat16 else "k31_mxfp4_dequant_fp32"
    direct = getattr(_C, name)
    expected = direct(packed.clone(), scales)
    assert packed.data_ptr() % 16 == 1
    _assert_bits(direct(packed, scales), expected)
    calls = []

    def check_dispatch(codes: torch.Tensor, codes_scale: torch.Tensor) -> torch.Tensor:
        assert codes.data_ptr() == packed.data_ptr() and codes.data_ptr() % 16 == 1
        calls.append(True)
        return direct(codes, codes_scale)

    monkeypatch.setattr(_C, name, check_dispatch)
    _assert_bits(mxfp4_dequant_weight(packed, scales, dtype=dtype), expected)
    assert calls == [True]


@_HOPPER_ONLY
@pytest.mark.parametrize("dtype", _DTYPES)
def test_transposed_sliced_and_chunked(dtype: torch.dtype) -> None:
    packed = torch.randint(0, 256, (4, 8, 32), dtype=torch.uint8, device="cuda")
    scales = torch.randint(0, 255, (4, 8, 2), dtype=torch.uint8, device="cuda")
    packed, scales = packed[:, ::2].transpose(0, 1), scales[:, ::2].transpose(0, 1)
    assert not packed.is_contiguous() and not scales.is_contiguous()
    kernel = _C.k31_mxfp4_dequant_bf16 if dtype == torch.bfloat16 else _C.k31_mxfp4_dequant_fp32
    with pytest.raises(RuntimeError, match="contiguous"):
        kernel(packed, scales)
    expected = kernel(packed.contiguous(), scales.contiguous())
    _assert_bits(mxfp4_dequant_weight(packed, scales, dtype=dtype), expected)
    for i in range(packed.shape[0]):
        _assert_bits(mxfp4_dequant_weight(packed[i], scales[i], dtype=dtype), expected[i])
        _assert_bits(
            mxfp4_dequant_weight(packed[i, :1], scales[i, :1], dtype=dtype), expected[i, :1]
        )


@_HOPPER_ONLY
@pytest.mark.parametrize("projection,experts", [("w1", 1), ("w3", 16), ("w2", 64), ("w13", 1)])
def test_full_projection_shape(projection: str, experts: int) -> None:
    n, k = K31MXFP4WeightContract().logical_shape(projection)
    g = torch.Generator(device="cuda").manual_seed(92410)
    packed = torch.randint(
        0, 256, (experts, n, k // 2), dtype=torch.uint8, device="cuda", generator=g
    )
    scales = torch.randint(
        0, 255, (experts, n, k // 32), dtype=torch.uint8, device="cuda", generator=g
    )
    for dtype in _DTYPES:
        actual = mxfp4_dequant_weight(packed, scales, dtype=dtype)
        assert actual.shape == (experts, n, k)
        # Audit every element while bounding the PyTorch oracle's intermediate allocations.
        for expert in range(experts):
            expected = mx.mx_dequantize(
                mx.MXTensor(packed[expert], scales[expert], "e2m1", (n, k))
            ).to(dtype)
            assert torch.equal(actual[expert].view(_BITS[dtype]), expected.view(_BITS[dtype]))
        del actual


@_HOPPER_ONLY
@pytest.mark.parametrize("dtype", _DTYPES)
def test_64bit_packed_byte_offset(dtype: torch.dtype) -> None:
    # Input load itself passes INT32_MAX bytes, so both output layouts exercise
    # 64-bit indexing independently of the element size and output strides.
    shape = (2, 65537, 16384)
    packed = torch.zeros(shape, device="cuda", dtype=torch.uint8)
    scales = torch.full((2, 65537, 1024), 127, device="cuda", dtype=torch.uint8)
    row_offset = (shape[0] * shape[1] - 1) * shape[2]
    assert row_offset > 2**31 - 1
    packed[-1, -1, :16] = 0x21
    packed[-1, -1, -16:] = 0x88
    scales[-1, -1, 0] = 128
    kernel = _C.k31_mxfp4_dequant_bf16 if dtype == torch.bfloat16 else _C.k31_mxfp4_dequant_fp32
    actual = kernel(packed, scales)
    _assert_bits(actual[-1, -1, :32], torch.tensor([1.0, 2.0] * 16, dtype=dtype))
    _assert_bits(actual[-1, -1, -32:], torch.full((32,), -0.0, dtype=dtype))
    assert actual[0, 0, 0].item() == 0.0


@_HOPPER_ONLY
def test_direct_guards_and_eager_validation() -> None:
    packed = torch.zeros((2, 16), dtype=torch.uint8, device="cuda")
    scales = torch.full((2, 1), 127, dtype=torch.uint8, device="cuda")
    for kernel in (_C.k31_mxfp4_dequant_bf16, _C.k31_mxfp4_dequant_fp32):
        with pytest.raises(RuntimeError, match="leading"):
            kernel(packed, scales[:1])
        with pytest.raises(RuntimeError, match="CUDA"):
            kernel(packed, scales.cpu())
    with pytest.raises(MXFP4ContractError, match="255"):
        mxfp4_dequant_weight(packed, scales.fill_(255))
    acc = torch.ones((2, 32), device="cuda")
    with pytest.raises(MXFP4ContractError, match="non-finite"):
        mxfp4_apply_epilogue(acc, out_scale_vec=torch.full((2,), float("inf"), device="cuda"))
    with pytest.raises(RuntimeError, match="contiguous"):
        _C.k31_mxfp4_epilogue(acc.T)


@_HOPPER_ONLY
def test_graph_replay_isolates_all_caller_aliases() -> None:
    packed = torch.arange(32, dtype=torch.uint8, device="cuda").view(2, 16)
    scales = torch.full((2, 1), 127, dtype=torch.uint8, device="cuda")
    row = torch.tensor([128, 127], dtype=torch.uint8, device="cuda")
    col = torch.full((32,), 126, dtype=torch.uint8, device="cuda")
    routing = torch.tensor([0.5, -2.0], device="cuda")
    weight = validate_k31_mxfp4_weight_pair(packed, scales)
    rows, cols = validate_e8m0_scale(row), validate_e8m0_scale(col)
    route = validate_finite_scale(routing)
    expected_fp32 = mxfp4_dequant_weight(weight, dtype=torch.float32)
    expected_bf16 = mxfp4_dequant_weight(weight)
    expected_epi = mxfp4_apply_epilogue(expected_fp32, rows, cols, out_scale_vec=route)
    assert isinstance(expected_epi, torch.Tensor)
    fingerprints = [_bits_digest(packed, scales), *map(_bits_digest, (row, col, routing))]
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fp32 = mxfp4_dequant_weight(weight, dtype=torch.float32)
        bf16 = mxfp4_dequant_weight(weight)
        out = mxfp4_apply_epilogue(fp32, rows, cols, out_scale_vec=route)
    assert isinstance(out, torch.Tensor)
    packed.view(-1).fill_(0x88)
    for tensor in (scales, row, col):
        tensor.view(-1).fill_(255)
    routing.view(1, 2).fill_(float("inf"))
    for _ in range(3):
        graph.replay()
        for actual, expected in ((fp32, expected_fp32), (bf16, expected_bf16), (out, expected_epi)):
            _assert_bits(actual, expected)
    assert [h.fingerprint for h in (weight, rows, cols, route)] == fingerprints


@_HOPPER_ONLY
@pytest.mark.parametrize("dtype", [torch.uint8, torch.int32])
def test_graph_dynamic_routing_sticky_flag(dtype: torch.dtype) -> None:
    acc = torch.ones((2, 32), device="cuda")
    routing = torch.ones(2, device="cuda")
    flag_storage = torch.full((3,), 17, dtype=dtype, device="cuda")
    flag = flag_storage[1:2]
    with pytest.raises(MXFP4ContractError, match="requires"):
        mxfp4_apply_epilogue(acc, out_scale_vec=routing, allow_dynamic_routing_in_graph=True)
    with pytest.raises(MXFP4ContractError, match="requires"):
        mxfp4_apply_epilogue(acc, out_nonfinite_flag=flag, allow_dynamic_routing_in_graph=True)
    # Eager mode must still enforce finite out_scale_vec even with opt-in flag.
    bad_routing = torch.tensor([1.0, math.inf], device="cuda")
    with pytest.raises(MXFP4ContractError, match="non-finite"):
        mxfp4_apply_epilogue(
            acc,
            out_scale_vec=bad_routing,
            out_nonfinite_flag=flag,
            allow_dynamic_routing_in_graph=True,
        )
    # Finite eager warmup with opt-in flag succeeds before graph capture.
    warmup = mxfp4_apply_epilogue(
        acc, out_scale_vec=routing, out_nonfinite_flag=flag, allow_dynamic_routing_in_graph=True
    )
    assert isinstance(warmup, torch.Tensor)
    _assert_bits(warmup, torch.ones((2, 32), dtype=torch.bfloat16))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = mxfp4_apply_epilogue(
            acc, out_scale_vec=routing, out_nonfinite_flag=flag, allow_dynamic_routing_in_graph=True
        )
    assert isinstance(result, torch.Tensor)
    for first, last, expected in [(1.0, 1.0, 0), (math.inf, 1.0, 1), (1.0, math.nan, 1)]:
        flag.zero_()
        routing[1] = first
        graph.replay()
        routing[1] = last
        graph.replay()
        torch.cuda.synchronize()
        assert flag_storage.tolist() == [17, expected, 17]
        if last == 1.0:
            assert result[1, 0].item() == 1.0


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("n", [1, 32, 256])
def test_finite_inputs_to_canonical_bf16_nan(device: str, n: int) -> None:
    epilogue = mxfp4_apply_epilogue if device == "cuda" else ref.mxfp4_epilogue
    acc = torch.full((1, n), 4.0, device=device)
    row = torch.full((1,), 254, dtype=torch.uint8, device=device)
    routing = torch.zeros(1, device=device)
    out = epilogue(acc, row_scale=row, out_scale_vec=routing)
    assert isinstance(out, torch.Tensor)
    assert torch.all(out.view(torch.int16) == 0x7FFF)
    with pytest.raises(ValueError, match="non-finite|divisible"):
        epilogue(acc, row_scale=row, out_scale_vec=routing, requant=True)


@pytest.mark.parametrize("device", _DEVICES)
def test_epilogue_order_precision_and_non_fma(device: str) -> None:
    epilogue = mxfp4_apply_epilogue if device == "cuda" else ref.mxfp4_epilogue
    cases = [
        (2.0, 1.0, 1.0, 3.0, 9.0),
        (-1.0, 1.0 + 2**-9, 1.0, 1.0, 2**-9),
        (-1.0078123807907104, 1.0078125, 0.9999998807907104, 1.0, 0.0),
    ]
    for a, d, gain, scale, expected in cases:
        acc = torch.full((1, 1), a, device=device)
        delta = torch.full((1, 1), d, device=device)
        actual = epilogue(acc, delta=delta, lora_scale=gain, out_scale=scale)
        assert isinstance(actual, torch.Tensor)
        _assert_bits(actual, torch.full((1, 1), expected, dtype=torch.bfloat16))
        staged = ref.mxfp4_epilogue_fp32_ref(acc, delta=delta, lora_scale=gain, out_scale=scale)
        _assert_bits(staged, torch.full((1, 1), expected))
    wide = ref.mxfp4_epilogue_fp64_ref(acc, delta=delta, lora_scale=gain, out_scale=scale)
    assert wide.item() == -9.313225746154785e-10

    # Row before column matters at an overflow, and delta follows both scales.
    row = torch.tensor([254, 128], dtype=torch.uint8, device=device)
    col = torch.tensor([0], dtype=torch.uint8, device=device)
    acc = torch.full((2, 1), 4.0, device=device)
    delta = torch.ones_like(acc)
    out = epilogue(acc, row_scale=row, col_scale=col, delta=delta)
    assert isinstance(out, torch.Tensor)
    _assert_bits(out, torch.tensor([[math.inf], [1.0]], dtype=torch.bfloat16))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("dtype", _DTYPES)
def test_epilogue_wide_audit_requant_and_batch_invariance(device: str, dtype: torch.dtype) -> None:
    epilogue = mxfp4_apply_epilogue if device == "cuda" else ref.mxfp4_epilogue
    g = torch.Generator().manual_seed(92410)
    acc = (torch.rand((7, 64), generator=g).T + 0.5).to(dtype).to(device).T
    delta = torch.rand((64, 7), generator=g).to(dtype).to(device).T
    row = torch.arange(123, 130, dtype=torch.uint8, device=device)
    col = torch.arange(122, 186, dtype=torch.uint8, device=device) % 7 + 124
    routing = torch.arange(1, 8, dtype=torch.float32, device=device) / 5
    kwargs: _EpilogueGains = {"lora_scale": 0.7, "out_scale": 0.9}
    args = (acc, row, col, delta)
    out = epilogue(*args, out_scale_vec=routing, **kwargs)
    expected = ref.mxfp4_epilogue(*args, out_scale_vec=routing, **kwargs)
    assert isinstance(out, torch.Tensor) and isinstance(expected, torch.Tensor)
    _assert_bits(out, expected)
    wide = ref.mxfp4_epilogue_fp64_ref(*args, out_scale_vec=routing, **kwargs)
    # Independently evaluate in FP64 on positive, well-conditioned values.
    independent = (
        (
            acc.double() * (2.0 ** (row.int() - 127))[:, None] * (2.0 ** (col.int() - 127))[None, :]
            + ctypes.c_float(0.7).value * delta.double()
        )
        * routing[:, None]
        * ctypes.c_float(0.9).value
    )
    torch.testing.assert_close(wide, independent, rtol=1e-14, atol=0.0)
    torch.testing.assert_close(out.double(), wide, rtol=0.004, atol=0.0)
    perm = torch.tensor([6, 2, 4, 0, 1, 5, 3], device=device)
    perm_out = epilogue(
        acc[perm], row[perm], col, delta[perm], out_scale_vec=routing[perm], **kwargs
    )
    single = epilogue(acc[3:4], row[3:4], col, delta[3:4], out_scale_vec=routing[3:4], **kwargs)
    assert isinstance(perm_out, torch.Tensor) and isinstance(single, torch.Tensor)
    _assert_bits(perm_out, out[perm])
    _assert_bits(single, out[3:4])
    quant = epilogue(*args, out_scale_vec=routing, requant=True, **kwargs)
    golden = mx.mx_quantize(expected.cpu(), "e4m3")
    assert isinstance(quant, mx.MXTensor)
    assert quant.shape == golden.shape and quant.elem_format == golden.elem_format
    _assert_bits(quant.codes, golden.codes)
    _assert_bits(quant.scales, golden.scales)


@pytest.mark.parametrize("device", _DEVICES)
def test_epilogue_guards_and_requant_extremes(device: str) -> None:
    epilogue = mxfp4_apply_epilogue if device == "cuda" else ref.mxfp4_epilogue
    acc = torch.zeros((2, 32), device=device)
    invalid: list[tuple[dict[str, Any], str]] = [
        ({"delta": acc[:1]}, "delta"),
        ({"out_scale_vec": acc[:, :1]}, "out_scale_vec"),
        ({"out_scale_vec": torch.tensor([1, math.nan], device=device)}, "non-finite"),
        ({"row_scale": torch.full((2,), 255, dtype=torch.uint8, device=device)}, "255"),
        ({"col_scale": torch.ones(1, dtype=torch.uint8, device=device)}, "col_scale"),
        ({"out_scale": math.inf}, "finite"),
        ({"lora_scale": 1e50}, "finite"),
    ]
    for opts, match in invalid:
        with pytest.raises(MXFP4ContractError, match=match):
            epilogue(acc, **opts)
    with pytest.raises(ValueError, match="non-finite"):
        epilogue(acc.fill_(math.inf), requant=True)

    tiny = 2.0**-133
    extreme = torch.tensor(
        [[-0.0, 0.0] * 16, [-tiny, 0.0, tiny, 2**-126] * 8, [448, -511] * 16],
        device=device,
    )
    result = epilogue(extreme, requant=True)
    assert isinstance(result, mx.MXTensor)
    expected = mx.mx_quantize(extreme.cpu().bfloat16(), "e4m3")
    _assert_bits(result.codes, expected.codes)
    _assert_bits(result.scales, expected.scales)


def _item07_bundle(device: str) -> SimpleNamespace:
    # Consume the golden synthesizer and fixture dataclass directly when Item 07
    # is available. The standalone fixture below matches its exact storage ABI.
    try:
        fixtures = importlib.import_module("rl_engine.validation.k31_capacity_fixture.fixtures")
    except ModuleNotFoundError as exc:
        if exc.name != "rl_engine.validation.k31_capacity_fixture":
            raise
        fixtures = None
    name = "layers.1.block_sparse_moe.experts.w1"
    full_shape = (896, 3072, 3584)
    materialized_shape = (1, 3072, 3584)
    if fixtures is None:
        codes = torch.full((3072, 1792), 0x21, dtype=torch.uint8, device=device)
        scales = torch.full((3072, 112), 121, dtype=torch.uint8, device=device)
        entry_type = SimpleNamespace
    else:
        codes, scales = fixtures.golden_synth_mxfp4(3072, 3584, 92410, device=device)
        entry_type = fixtures.K31FixtureTensor
    entry = entry_type(
        name=name,
        full_shape=full_shape,
        materialized_shape=materialized_shape,
        dtype="mxfp4",
        tensor=codes.view(1, 3072, 1792),
        scales=scales.view(1, 3072, 112),
        row_checksums=torch.empty(0),
        scale_checksums=torch.empty(0),
    )
    return SimpleNamespace(tensors={name: entry})


@pytest.mark.parametrize("device", _DEVICES)
def test_item07_shape_preserving_fixture(device: str) -> None:
    bundle = _item07_bundle(device)
    entry = bundle.tensors["layers.1.block_sparse_moe.experts.w1"]
    mx_weight = ref.stack_expert_w1_w3_mxfp4(entry, projection="w1")
    assert mx_weight.shape == (1, 3072, 3584)
    owned = stack_k31_expert_mxfp4_weights(bundle, projection="w1", layer=1)
    assert owned.shape == mx_weight.shape
    assert owned.fingerprint == _bits_digest(entry.tensor, entry.scales)
    if device == "cuda":
        out = mxfp4_dequant_weight(owned)[0, [0, -1]]
        expected = ref.mxfp4_dequant_bf16(entry.tensor[0, [0, -1]], entry.scales[0, [0, -1]])
        _assert_bits(out, expected)


def test_stack_checkpoint_w13_preserves_row_order_and_digest() -> None:
    schema = K31MXFP4WeightContract()
    experts = []
    for expert in range(2):
        prefix = f"language_model.model.layers.1.block_sparse_moe.experts.{expert}"
        record = {}
        for i, projection in enumerate(("w1", "w3", "w2")):
            packed, scales = schema.packed_shapes(projection)
            record[f"{prefix}.{projection}.weight_packed"] = torch.full(
                packed, 0x21 + 2 * expert + i, dtype=torch.uint8
            )
            record[f"{prefix}.{projection}.weight_scale"] = torch.full(
                scales, 127 + 2 * expert + i, dtype=torch.uint8
            )
        experts.append(record)
    w13 = ref.stack_expert_w1_w3_mxfp4(experts)
    w2 = ref.stack_expert_w1_w3_mxfp4(experts[0], projection="w2")
    assert w13.shape == (2, 6144, 3584) and w2.shape == (1, 3584, 3072)
    assert w13.codes[:, [0, 3072], 0].tolist() == [[0x21, 0x22], [0x23, 0x24]]
    assert w13.scales[:, [0, 3072], 0].tolist() == [[127, 128], [129, 130]]
    assert stack_k31_expert_mxfp4_weights(experts).fingerprint == _bits_digest(
        w13.codes, w13.scales
    )
    assert stack_k31_expert_mxfp4_weights(experts, layer=1).fingerprint == _bits_digest(
        w13.codes, w13.scales
    )


def _expert_record(
    schema: K31MXFP4WeightContract,
    *,
    layer: int | None,
    expert: int | None,
    byte: int,
    scale: int,
) -> dict[str, torch.Tensor]:
    prefix = (
        f"language_model.model.layers.{layer}.block_sparse_moe.experts.{expert}."
        if layer is not None and expert is not None
        else ""
    )
    packed_shape, scale_shape = schema.packed_shapes("w1")
    return {
        f"{prefix}w1.weight_packed": torch.full(packed_shape, byte, dtype=torch.uint8),
        f"{prefix}w1.weight_scale": torch.full(scale_shape, scale, dtype=torch.uint8),
    }


def test_loader_rejects_wrong_layer_mixed_layers_duplicates_and_group_index() -> None:
    schema = K31MXFP4WeightContract()
    l1_e0 = _expert_record(schema, layer=1, expert=0, byte=0x22, scale=127)
    l2_e0 = _expert_record(schema, layer=2, expert=0, byte=0x44, scale=127)
    l2_e1 = _expert_record(schema, layer=2, expert=1, byte=0x44, scale=127)
    rel = _expert_record(schema, layer=None, expert=None, byte=0x22, scale=127)

    with pytest.raises(MXFP4ContractError, match="expected layer 1"):
        stack_k31_expert_mxfp4_weights([l2_e0], projection="w1", layer=1)
    with pytest.raises(MXFP4ContractError, match="expected layer 1"):
        stack_k31_expert_mxfp4_weights(l2_e0, projection="w1", layer=1)
    with pytest.raises(MXFP4ContractError, match="mix experts from layers"):
        stack_k31_expert_mxfp4_weights([l1_e0, l2_e1], projection="w1")
    with pytest.raises(MXFP4ContractError, match="duplicate routed expert id 0"):
        stack_k31_expert_mxfp4_weights([l1_e0, l1_e0], projection="w1", layer=1)
    with pytest.raises(MXFP4ContractError, match="mix qualified and relative"):
        stack_k31_expert_mxfp4_weights([l1_e0, rel], projection="w1")
    with pytest.raises(MXFP4ContractError, match="out of range"):
        stack_k31_expert_mxfp4_weights([rel], projection="w1", layer=0)

    # Checkpoint entry with actorder group-index tensor is rejected.
    with_g_idx = dict(l1_e0)
    with_g_idx["language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_g_idx"] = (
        torch.arange(3584, dtype=torch.int32) // 32
    )
    with pytest.raises(MXFP4ContractError, match="group-index"):
        stack_k31_expert_mxfp4_weights([with_g_idx], projection="w1", layer=1)

    # Item 07 bundle key vs entry name layer mismatch is rejected.
    bundle = _item07_bundle("cpu")
    entry = bundle.tensors["layers.1.block_sparse_moe.experts.w1"]
    mismatched_entry = SimpleNamespace(
        name="layers.2.block_sparse_moe.experts.w1",
        full_shape=entry.full_shape,
        materialized_shape=entry.materialized_shape,
        dtype=entry.dtype,
        tensor=entry.tensor,
        scales=entry.scales,
    )
    bad_bundle = SimpleNamespace(tensors={"layers.1.block_sparse_moe.experts.w1": mismatched_entry})
    with pytest.raises(MXFP4ContractError, match="expected layer 1"):
        stack_k31_expert_mxfp4_weights(bad_bundle, projection="w1", layer=1)
    with pytest.raises(MXFP4ContractError, match="expected layer 1"):
        stack_k31_expert_mxfp4_weights(mismatched_entry, projection="w1", layer=1)


@pytest.mark.parametrize("device", _DEVICES)
def test_epilogue_resolves_negative_bit_views(device: str) -> None:
    epilogue = mxfp4_apply_epilogue if device == "cuda" else ref.mxfp4_epilogue
    neg_three = torch.ops.aten._neg_view(torch.full((1, 4), 3.0, device=device))
    assert neg_three.is_contiguous() and neg_three.is_neg()

    out_acc = epilogue(neg_three)
    assert isinstance(out_acc, torch.Tensor)
    _assert_bits(out_acc, torch.full((1, 4), -3.0, dtype=torch.bfloat16))

    out_delta = epilogue(torch.ones((1, 4), device=device), delta=neg_three)
    assert isinstance(out_delta, torch.Tensor)
    _assert_bits(out_delta, torch.full((1, 4), -2.0, dtype=torch.bfloat16))

    neg_route = torch.ops.aten._neg_view(torch.full((1,), 2.0, device=device))
    assert neg_route.is_contiguous() and neg_route.is_neg()
    out_route = epilogue(torch.full((1, 4), 3.0, device=device), out_scale_vec=neg_route)
    assert isinstance(out_route, torch.Tensor)
    _assert_bits(out_route, torch.full((1, 4), -6.0, dtype=torch.bfloat16))

    validated_route = validate_finite_scale(neg_route)
    out_validated = epilogue(torch.full((1, 4), 3.0, device=device), out_scale_vec=validated_route)
    assert isinstance(out_validated, torch.Tensor)
    _assert_bits(out_validated, torch.full((1, 4), -6.0, dtype=torch.bfloat16))

    if device == "cuda":
        with pytest.raises(RuntimeError, match="negative view"):
            _C.k31_mxfp4_epilogue(neg_three, None, None, None, 1.0, None, 1.0, False, None)


@_HOPPER_ONLY
def test_dequant_resolves_negative_bit_uint8_views() -> None:
    packed_src = torch.full((1, 16), (-0x22) & 0xFF, dtype=torch.uint8, device="cuda")
    scales_src = torch.full((1, 1), (-127) & 0xFF, dtype=torch.uint8, device="cuda")
    neg_packed = torch.ops.aten._neg_view(packed_src)
    neg_scales = torch.ops.aten._neg_view(scales_src)
    normal_packed = torch.full((1, 16), 0x22, dtype=torch.uint8, device="cuda")
    normal_scales = torch.full((1, 1), 127, dtype=torch.uint8, device="cuda")
    assert neg_packed.is_contiguous() and neg_packed.is_neg()
    assert neg_scales.is_contiguous() and neg_scales.is_neg()
    expected = torch.ones((1, 32), dtype=torch.bfloat16)

    for p, s in ((neg_packed, normal_scales), (normal_packed, neg_scales)):
        _assert_bits(mxfp4_dequant_weight(p, s), expected)
        _assert_bits(mxfp4_dequant_weight(validate_k31_mxfp4_weight_pair(p, s)), expected)
        with pytest.raises(RuntimeError, match="negative view"):
            _C.k31_mxfp4_dequant_bf16(p, s)


@pytest.mark.parametrize("device", _DEVICES)
def test_real_shard_02_first_rows(device: str) -> None:
    evidence = json.loads((_ASSETS / "shard-02-first-rows.json").read_text())
    assert evidence["revision"] == "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
    assert evidence["header_bytes"] == 818696
    contract = K31MXFP4WeightContract()
    prefix = "language_model.model.layers.1.block_sparse_moe.experts.0."
    values = 0
    for projection in ("w1", "w2", "w3"):
        specs = [
            evidence["tensors"][f"{prefix}{projection}.{suffix}"]
            for suffix in ("weight_packed", "weight_scale")
        ]
        assert [(item["dtype"], tuple(item["shape"])) for item in specs] == [
            ("U8", shape) for shape in contract.packed_shapes(projection)
        ]
        packed, scales = [
            torch.tensor([list(bytes.fromhex(item["first_row_hex"]))], dtype=torch.uint8)
            for item in specs
        ]
        expected = _scalar_rows(packed, scales)
        _assert_oracle(device, packed.to(device), scales.to(device), expected)
        values += expected.numel()
    assert values == 10240


@pytest.mark.parametrize("device", _DEVICES)
def test_optional_full_real_shard(device: str) -> None:
    path = os.getenv("RLK_KIMI_K31_SHARD_PATH")
    if not path:
        pytest.skip("set RLK_KIMI_K31_SHARD_PATH to the pinned Shard #2 file")
    evidence = json.loads((_ASSETS / "shard-02-first-rows.json").read_text())
    with Path(path).open("rb") as handle:
        size = int.from_bytes(handle.read(8), "little")
        assert size == evidence["header_bytes"]
        header = handle.read(size)
        assert hashlib.sha256(header).hexdigest() == evidence["header_sha256"]
    safe_open = pytest.importorskip("safetensors").safe_open
    with safe_open(path, framework="pt") as handle:
        for projection in ("w1", "w2", "w3"):
            prefix = "language_model.model.layers.1.block_sparse_moe.experts.0."
            packed_key = f"{prefix}{projection}.weight_packed"
            packed = handle.get_tensor(packed_key).to(device)
            scales = handle.get_tensor(f"{prefix}{projection}.weight_scale").to(device)
            owned = validate_k31_mxfp4_weight_pair(packed, scales, module_key=packed_key)
            for dtype in _DTYPES:
                expected = ref.mxfp4_dequant_fp32(packed.cpu(), scales.cpu()).to(dtype)
                actual = (
                    mxfp4_dequant_weight(owned, dtype=dtype)
                    if device == "cuda"
                    else _dequant(device, packed, scales, dtype)
                )
                _assert_bits(actual, expected)
