# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

import hashlib
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor

from rl_engine.backends.cuda.gemm.det_gemm import det_gemm_backend
from rl_engine.contracts.numerical import load_contract
from rl_engine.contracts.operators.dsa_indexer import (
    BF16_PROFILE,
    FP8_CACHE_PROFILE,
    PAGE_SIZE,
    DSAIndexerContract,
    packed_causal_ranges,
    validate_fp8_cache,
    validate_row_ranges,
)
from rl_engine.kernels.ops.pytorch.topk import stable_topk_per_row
from rl_engine.ops.attention import dsa_indexer as ops
from rl_engine.reference.attention.dsa_indexer import (
    dsa_head_gate_fp8_ref,
    dsa_indexer_project_fp64,
    dsa_indexer_scores_fp32_ref,
    dsa_indexer_scores_fp64,
    dsa_quantize_fp8_cache_ref,
    dsa_quantize_q_fp8_ref,
    dsa_store_fp8_cache_ref,
    layer_norm_fp32_ref,
)

BF16 = torch.bfloat16
FP8 = torch.float8_e4m3fn
A = DSAIndexerContract.kimi_k31()
B = DSAIndexerContract.kimi_k31(profile=FP8_CACHE_PROFILE)
PROFILE_CASES = pytest.mark.parametrize("contract", [A, B], ids=["bf16", "fp8_cache"])
HOPPER = pytest.mark.skipif(
    torch.version.hip is not None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (9, 0),
    reason="requires NVIDIA CUDA Hopper SM90",
)


def _bits(actual: Tensor, expected: Tensor) -> None:
    view_dtype = {torch.float32: torch.int32, BF16: torch.int16, FP8: torch.uint8}
    assert actual.dtype == expected.dtype
    dtype = view_dtype[actual.dtype]
    torch.testing.assert_close(
        actual.contiguous().view(dtype), expected.contiguous().view(dtype), rtol=0, atol=0
    )


def _bounds(rows: int, width: int, *, device: str | torch.device) -> tuple[Tensor, Tensor]:
    starts = torch.zeros(rows, dtype=torch.int32, device=device)
    return starts, torch.full_like(starts, width)


def _topk_ranges(device: str) -> None:
    scores = torch.tensor([[0.0, 1.0, -torch.inf], [0.0, -0.0, -torch.inf]], device=device)
    starts, ends = _bounds(2, 2, device=device)
    topk = ops.dsa_indexer_topk(scores, starts, ends)
    assert topk.dtype == torch.int32 and topk.shape == (2, 2048)
    assert topk[:, :2].tolist() == [[1, 0], [0, 1]]
    assert (topk[:, 2:] == -1).all()
    assert ops.dsa_indexer_topk(scores, starts, ends + 1)[:, :3].tolist() == [
        [1, 0, 2],
        [0, 1, 2],
    ]
    assert scores[1, :2].view(torch.int32).tolist() == [0, -2147483648]


def test_pinned_release_indexer_metadata():
    """Read just the config, index and safetensors headers for the 24 DSA layers."""
    root = os.environ.get("RLK_KIMI_K31_CHECKPOINT_DIR")
    if not root:
        pytest.skip("set RLK_KIMI_K31_CHECKPOINT_DIR for the pinned checkpoint metadata")
    checkpoint = Path(root)
    config = (checkpoint / "config.json").read_bytes()
    index = (checkpoint / "model.safetensors.index.json").read_bytes()
    # SHA-256 values from the pinned Kimi-K3.1-Pro release manifest (80aff651).
    assert hashlib.sha256(config).hexdigest() == (
        "d95037631e3f23bf527a9f476f25209b231b46853a84877b9c56d5672b8d1202"
    )
    assert hashlib.sha256(index).hexdigest() == (
        "6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925"
    )
    release = json.loads(config)
    assert DSAIndexerContract.from_config(release) == A
    dsa = release["text_config"]["dsa_config"]
    assert dsa["index_rope_dim"] == 0
    # The release config uses one-based layer numbers, the checkpoint uses zero-based keys.
    expected = {
        f"language_model.model.layers.{layer - 1}.self_attn.indexer.k_norm.{suffix}"
        for layer in dsa["dsa_layers"]
        for suffix in ("weight", "bias")
    }
    mapping = json.loads(index)["weight_map"]
    assert len(expected) == 48
    assert {k for k in mapping if ".indexer.k_norm." in k} == expected
    for shard in {mapping[k] for k in expected}:
        with (checkpoint / shard).open("rb") as handle:
            length = int.from_bytes(handle.read(8), "little")
            assert 0 < length <= 100_000_000
            header = json.loads(handle.read(length))
        for key in expected:
            if mapping[key] == shard:
                assert header[key]["dtype"] == "BF16", key
                assert header[key]["shape"] == [A.index_head_dim], key


def test_standalone_config_factories():
    data = asdict(A)
    data.pop("profile")
    data.pop("scale_fmt")
    text = {name: data.pop(name) for name in ("q_lora_rank", "hidden_size")}
    text["dsa_config"] = data
    assert DSAIndexerContract.from_config({"text_config": text}) == A
    assert DSAIndexerContract.from_config({"text_config": text}, selector="item16") == replace(
        A, selector="item16"
    )
    assert DSAIndexerContract.from_text_config(data, profile=FP8_CACHE_PROFILE) == B
    assert DSAIndexerContract.from_config(SimpleNamespace(**{**text, **data})) == A
    assert DSAIndexerContract.from_config(SimpleNamespace(**{**data, "hidden_size": 7168})) == A
    obj = SimpleNamespace(text_config=SimpleNamespace(dsa_config=SimpleNamespace(**data)))
    assert DSAIndexerContract.from_config(obj) == A
    assert A.profile == BF16_PROFILE and B.qk_dtype == FP8
    with pytest.raises(ValueError, match="index_num_heads"):
        DSAIndexerContract.from_config({"text_config": {"dsa_config": {}}})
    with pytest.raises(ValueError, match="scale_fmt"):
        DSAIndexerContract.from_text_config(
            {"dsa_config": {**data, "scale_fmt": "ue8m0"}}, profile=FP8_CACHE_PROFILE
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("index_num_heads", 64),
        ("index_head_dim", 64),
        ("index_rope_dim", 64),
        ("index_k_norm_type", "rmsnorm"),
        ("index_topk", 512),
        ("index_topk_freq", 2),
        ("index_skip_topk_offset", 0),
        ("q_lora_rank", 512),
        ("hidden_size", 4096),
        ("scale_fmt", "ue8m0"),
        ("profile", "fp8"),
        ("index_rope_dim", False),
    ],
)
def test_config_fails_closed(field, value):
    with pytest.raises(ValueError, match=field):
        replace(B, **{field: value})


@pytest.mark.parametrize("bounds", [[1, 4], [0, 4, 2, 4], [0, 3], [], [0, -1, 4]])
def test_bad_cu_seqlens(bounds):
    with pytest.raises(ValueError, match="cu_seqlens"):
        packed_causal_ranges(
            torch.tensor(bounds, dtype=torch.int64), rows=1, width=4, device=torch.device("cpu")
        )


@pytest.mark.parametrize("bounds", [(-1, 0), (2, 1), (0, 5), (5, 5)])
def test_bad_ranges(bounds):
    starts, ends = (torch.tensor([end]) for end in bounds)
    with pytest.raises(ValueError, match="row ranges"):
        validate_row_ranges(starts, ends, rows=1, width=4, device=starts.device)


@pytest.mark.parametrize("default_device", ["cpu", "meta"])
def test_packed_causal_ranges(default_device):
    bounds = torch.tensor([0, 2, 2, 5, 8], device="cpu")
    with torch.device(default_device):
        starts, ends = packed_causal_ranges(
            bounds, rows=5, width=8, query_start=2, device=bounds.device
        )
    assert starts.dtype == ends.dtype == torch.int32
    assert starts.tolist() == [2, 2, 2, 5, 5]
    assert ends.tolist() == [3, 4, 5, 6, 7]
    with pytest.raises(ValueError, match="query slice"):
        packed_causal_ranges(bounds, rows=2, width=8, query_start=7, device=bounds.device)


@HOPPER
@pytest.mark.parametrize("boundaries_device", ["cpu", "cuda"])
def test_packed_prefill_with_cuda_default_device(boundaries_device):
    with torch.device("cuda"):
        bounds = torch.tensor([0, 2], dtype=torch.int32, device=boundaries_device)
        q = torch.ones((2, 32, 128), dtype=BF16, device="cuda")
        k = torch.ones((2, 128), dtype=BF16, device="cuda")
        weights = torch.ones((2, 32), device="cuda")
        starts, ends = packed_causal_ranges(bounds, rows=2, width=2, device=q.device)
        scores = ops.dsa_indexer_scores_prefill(q, k, weights, cu_seqlens=bounds)

    assert starts.device == ends.device == q.device
    assert starts.tolist() == [0, 0] and ends.tolist() == [1, 2]
    expected = torch.tensor([[4096.0, -torch.inf], [4096.0, 4096.0]], device=q.device)
    _bits(scores, expected)


def test_handoff_cpu():
    _topk_ranges("cpu")


def test_handoff_pins_item_16_and_forwards_out(monkeypatch):
    calls = []
    buf = torch.empty((1, 2048), dtype=torch.int32)

    def select(scores, starts, ends, *, contract, impl, check_ranges, out):
        calls.append(impl)
        assert contract.top_k == 2048 and contract.tie_rule == "larger_index"
        assert impl == "golden" and not check_ranges and out is buf
        assert starts.tolist() == [1] and ends.tolist() == [3]
        return out.copy_(stable_topk_per_row(scores, starts, ends, contract.top_k))

    module = "rl_engine.ops.attention.dsa_topk"
    monkeypatch.setitem(
        sys.modules,
        module,
        SimpleNamespace(DSATopKContract=SimpleNamespace, dsa_topk_select=select),
    )
    args = torch.tensor([[100.0, 0.0, -0.0, 100.0]]), torch.tensor([1]), torch.tensor([3])
    result = ops.dsa_indexer_topk(*args, out=buf)
    assert not calls and result is buf and result[0, :3].tolist() == [0, 1, -1]
    pinned = DSAIndexerContract.kimi_k31(selector="item16")
    result = ops.dsa_indexer_topk(*args, contract=pinned, out=buf)
    assert calls == ["golden"] and result is buf and result[0, :3].tolist() == [0, 1, -1]
    monkeypatch.setitem(sys.modules, module, None)
    with pytest.raises(ModuleNotFoundError):
        ops.dsa_indexer_topk(*args, contract=pinned)


def test_pinned_profile_and_selector_provenance():
    a, b = (ops.dsa_indexer_provenance(c) for c in (A, B))
    assert a["profile"] == BF16_PROFILE and b["profile"] == FP8_CACHE_PROFILE
    assert a["index_rope_dim"] == b["index_rope_dim"] == 0
    assert a["qk_dtype"] != b["qk_dtype"]
    assert a["selector"] == "stable_topk"
    assert ops.dsa_indexer_provenance(replace(A, selector="item16"))["selector"] == "item16"
    with pytest.raises(ValueError, match="selector"):
        replace(A, selector="auto")


def test_trusted_decode_preserves_structural_checks():
    q = torch.empty((2, 32, 128), dtype=BF16)
    cache = torch.empty((1, PAGE_SIZE, 128), dtype=BF16)
    w = torch.empty((2, 32), dtype=torch.float32)
    table = torch.zeros((2, 1), dtype=torch.int32)
    starts, ends = _bounds(2, PAGE_SIZE, device="cpu")
    args = q, cache, w, table, ends
    kwargs = dict(check=False, max_context_len=PAGE_SIZE, zero_starts=starts)
    with pytest.raises(ValueError, match="max_context_len"):
        ops.dsa_indexer_scores_decode(*args, check=False, zero_starts=starts)
    with pytest.raises(ValueError, match="zero_starts"):
        ops.dsa_indexer_scores_decode(*args, check=False, max_context_len=PAGE_SIZE)
    with pytest.raises(ValueError, match="zero_starts"):
        ops.dsa_indexer_scores_decode(*args, zero_starts=starts + 1)
    with pytest.raises(ValueError, match="block_table"):
        ops.dsa_indexer_scores_decode(q, cache, w, table.long(), ends, **kwargs)
    with pytest.raises(ValueError, match="row_ends"):
        ops.dsa_indexer_scores_decode(q, cache, w, table, ends.long(), **kwargs)
    with pytest.raises(ValueError, match="out"):
        ops.dsa_indexer_scores_decode(*args, **kwargs, out=torch.empty((2, 1)))
    with pytest.raises(ValueError, match="out"):
        ops.dsa_indexer_scores_decode(*args, **kwargs, out=torch.empty((PAGE_SIZE, 2)).t())
    with pytest.raises(ValueError, match="int64 loc"):
        ops.dsa_indexer_store_k_fp8(
            q[:, 0].contiguous(),
            torch.empty((1, PAGE_SIZE * 132), dtype=torch.uint8),
            starts,
            check=False,
        )
    with pytest.raises(ValueError, match="distinct"):
        ops.dsa_indexer_store_k_fp8(
            q[:, 0].contiguous(), torch.empty((1, PAGE_SIZE * 132), dtype=torch.uint8), starts
        )
    with pytest.raises(ValueError, match="separate storage"):
        scores = torch.empty((2, 2048))
        ops.dsa_indexer_topk(scores, starts, ends, check=False, out=scores.view(torch.int32))
    with pytest.raises(TypeError, match="check must be a bool"):
        ops.dsa_indexer_topk(torch.empty((2, 64)), starts, ends, check=None)
    with pytest.raises(ValueError, match="row_starts"):
        ops.dsa_indexer_topk(torch.empty((2, 64)), starts.long(), ends, check=False)
    with pytest.raises(ValueError, match="row ranges"):
        ops.dsa_indexer_topk(torch.empty((2, 64)), starts, ends + 1)


def test_cache_alignment_and_cuda_only_cpu():
    width = PAGE_SIZE * 132
    validate_fp8_cache(torch.empty((2, width + 32), dtype=torch.uint8)[:, :width], PAGE_SIZE)
    bad = torch.empty((2, width + 4), dtype=torch.uint8)[:, 1 : width + 1]
    assert bad.data_ptr() % 4 == 1
    with pytest.raises(ValueError, match="base pointer"):
        validate_fp8_cache(bad, PAGE_SIZE)
    with pytest.raises(ValueError, match="page stride"):
        validate_fp8_cache(torch.empty((2, width + 1), dtype=torch.uint8)[:, :width], PAGE_SIZE)
    with pytest.raises(ValueError, match="unit byte stride"):
        validate_fp8_cache(torch.empty((2, width * 2), dtype=torch.uint8)[:, ::2], PAGE_SIZE)
    with pytest.raises(RuntimeError, match="NVIDIA CUDA Hopper"):
        ops.dsa_indexer_quantize_k_fp8(torch.zeros((1, 128), dtype=BF16))


def _probe(contract: DSAIndexerContract, cancellation: bool, device: str):
    fp8 = contract == B
    q = torch.zeros((1, 32, 128), device=device)
    k = torch.ones((1, 128), device=device)
    weights = torch.zeros((1, 32), device=device)
    if cancellation:
        q[0, 0, :] = 2**-9 if fp8 else 2**-20
        q[0, 0, 0], q[0, 0, -1] = (448.0, -448.0) if fp8 else (16.0, -16.0)
        if fp8:
            k[0, 1:-1] = 2**-8
        weights[0, 0] = 1.0
    else:
        q[0, :2, 0] = 1.0
        q[0, 1, 1] = 2**-9 if fp8 else 2**-17
        if fp8:
            k[0, 1] = 2**-8
        weights[0, 1] = 1 + 2**-7
        weights[0, 0] = -weights[0, 1]
    scales = torch.ones(1, device=device) if fp8 else None
    return q.to(contract.qk_dtype), k.to(contract.qk_dtype), weights, scales


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=HOPPER)])
@PROFILE_CASES
@pytest.mark.parametrize("cancellation", [False, True], ids=["non_fma", "cancellation"])
def test_profile_native_arithmetic_probe(contract, cancellation, device):
    q, k, weights, scales = _probe(contract, cancellation, device)
    starts, ends = _bounds(1, 1, device=device)
    expected = dsa_indexer_scores_fp32_ref(q, k, weights, starts, ends, k_scale=scales)
    if cancellation:
        assert expected.view(torch.int32).item() == 0
        oracle = dsa_indexer_scores_fp64(q, k, weights, starts, ends, k_scale=scales)
        assert oracle.item() == (0.0009613037109375 if contract == B else 0.0001201629638671875)
    else:
        assert expected.item() == 7.62939453125e-6
        assert expected.item() != 7.68899917602539e-6
    if device == "cuda":
        actual = ops.dsa_indexer_scores_prefill(
            q, k, weights, starts, ends, k_scale=scales, contract=contract
        )
        _bits(actual, expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=HOPPER)])
def test_lossless_fp8_head_gate_delta(device):
    q = torch.zeros((1, 32, 128), device=device, dtype=BF16)
    k = torch.zeros((1, 128), device=device, dtype=BF16)
    q[0, 0, 0], q[0, 0, 1] = 448, 1
    k[0, 1], k[0, 2] = 1, 448
    gate = torch.ones((1, 32), device=device, dtype=BF16)
    if device == "cuda":
        q8, qs, wb = ops.dsa_indexer_quantize_q_and_gate_fp8(q, gate)
        k8, ks = ops.dsa_indexer_quantize_k_fp8(k)
        score = ops.dsa_indexer_scores_prefill
    else:
        q8, qs, wb = dsa_quantize_q_fp8_ref(q, gate)
        k8, ks = dsa_quantize_fp8_cache_ref(k)
        score = dsa_indexer_scores_fp32_ref
    assert qs[0, 0].item() == ks[0].item() == 1.0
    _bits(wb[0, :1], torch.tensor([0.015623331069946289], device=device))
    _bits(q8.float() * qs[..., None], q.float())
    _bits(k8.float() * ks[:, None], k.float())
    starts, ends = _bounds(1, 1, device=device)
    profile_a = ops.dsa_indexer_weights_bf16(gate)
    if device == "cuda":
        a = score(q, k, profile_a, starts, ends)
        b = score(q8, k8, wb, starts, ends, k_scale=ks, contract=B)
    else:
        a = score(q, k, profile_a, starts, ends)
        b = score(q8, k8, wb, starts, ends, k_scale=ks)
    assert a.item() == 0.015625
    assert b.item() == 0.015623331069946289


@HOPPER
def test_projection_accuracy_forward_only_and_bit_invariance():
    rng = torch.Generator(device="cuda").manual_seed(53)
    shapes = [(17, 1536), (17, 7168), (4096, 1536), (128, 7168), (128,), (128,), (32, 7168)]
    tensors = [(torch.randn(s, device="cuda", generator=rng) * 0.125).to(BF16) for s in shapes]
    for tensor in tensors:
        tensor.requires_grad_()
    ql, hidden, wq, wk, norm_w, norm_b, wp = tensors

    actual = ops.dsa_indexer_project(*tensors)
    for output in actual:
        assert output.dtype == BF16 and not output.requires_grad and output.grad_fn is None
    assert all(tensor.requires_grad and tensor.grad is None for tensor in tensors)
    with torch.no_grad():
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            q32 = (ql.float() @ wq.float().T).view(17, 32, 128)
            raw_key = (hidden.float() @ wk.float().T).to(BF16)
            key32 = layer_norm_fp32_ref(raw_key, norm_w, norm_b)
            gate32 = hidden.float() @ wp.float().T
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        expected64 = dsa_indexer_project_fp64(*tensors)
    tolerance = load_contract()["accuracy"]["default"]["reduction"]["bfloat16"]
    atol, rtol = tolerance["atol"], tolerance["rtol"]
    for output, fp32, fp64 in zip(actual, (q32, key32, gate32), expected64, strict=True):
        torch.testing.assert_close(output.float(), fp32, atol=atol, rtol=rtol)
        torch.testing.assert_close(output.double(), fp64, atol=atol, rtol=rtol)

    # Use an exactly controlled GEMM output to check the entire affine norm bitwise.
    raw = torch.linspace(-2, 2, 128, device="cuda").to(BF16)
    first_hidden = torch.zeros_like(hidden[:1])
    first_hidden[0, 0] = 1
    key_weight = torch.zeros_like(wk)
    key_weight[:, 0] = raw
    normalized = ops.dsa_indexer_project(ql[:1], first_hidden, wq, key_weight, norm_w, norm_b, wp)[
        1
    ]
    _bits(normalized, layer_norm_fp32_ref(raw[None], norm_w, norm_b).to(BF16))

    solo = ops.dsa_indexer_project(ql[5:6], hidden[5:6], *tensors[2:])
    perm = torch.randperm(17, device="cuda", generator=rng)
    permuted = ops.dsa_indexer_project(ql[perm], hidden[perm], *tensors[2:])
    for full, single, reordered in zip(actual, solo, permuted, strict=True):
        _bits(full[5:6], single)
        _bits(full[perm], reordered)
    batch_q = ql.detach().repeat(31, 1)
    batch_hidden = hidden.detach().repeat(31, 1)
    for batch_size in (64, 512):
        batch = ops.dsa_indexer_project(
            batch_q[:batch_size], batch_hidden[:batch_size], *tensors[2:]
        )
        for single, output in zip(solo, batch, strict=True):
            _bits(output[5:6], single)
    _bits(ops.dsa_indexer_weights_bf16(actual[2]), actual[2].float() * (1 / 64))


@HOPPER
def test_projection_preserves_fp32_residual_across_k_tiles(monkeypatch):
    q_lora = torch.zeros((1, 1536), dtype=BF16, device="cuda")
    hidden = torch.zeros((1, 7168), dtype=BF16, device="cuda")
    k_positions = [0, 32, 64]
    q_lora[0, k_positions] = 1
    hidden[0, k_positions] = 1
    products = torch.tensor([1.0, 2**-10, -1.0], dtype=BF16, device="cuda")
    wq_b = q_lora.new_zeros((4096, 1536))
    wk = hidden.new_zeros((128, 7168))
    weights_proj = hidden.new_zeros((32, 7168))
    for weight in (wq_b, wk, weights_proj):
        weight[0, k_positions] = products

    norm_weight = hidden.new_ones(128)
    norm_bias = hidden.new_zeros(128)
    expected_raw = hidden.new_zeros((1, 128))
    expected_raw[0, 0] = 2**-10
    layer_norm = ops.cuda_op(hidden, "layer_norm")

    def check_layer_norm_input(tensor, name):
        assert name == "layer_norm"

        def check(raw, weight, bias):
            _bits(raw, expected_raw)
            return layer_norm(raw, weight, bias)

        return check

    monkeypatch.setattr(ops, "cuda_op", check_layer_norm_input)
    q, k, gate = ops.dsa_indexer_project(
        q_lora, hidden, wq_b, wk, norm_weight, norm_bias, weights_proj
    )
    _bits(q[0, 0, :1], expected_raw[0, :1])
    _bits(gate[0, :1], expected_raw[0, :1])
    _bits(k, layer_norm_fp32_ref(expected_raw, norm_weight, norm_bias).to(BF16))


@HOPPER
@pytest.mark.parametrize("ambient_backend", [None, "auto", "cublaslt_nosplitk"])
def test_projection_to_top2048_is_batch_invariant(monkeypatch, ambient_backend):
    if ambient_backend is None:
        monkeypatch.delenv("RL_KERNEL_DET_GEMM_BACKEND", raising=False)
    else:
        monkeypatch.setenv("RL_KERNEL_DET_GEMM_BACKEND", ambient_backend)
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8")
    monkeypatch.setenv("CUBLASLT_WORKSPACE_SIZE", "1")
    assert det_gemm_backend() == "cublaslt_nosplitk"

    rng = torch.Generator(device="cuda").manual_seed(92415)
    shapes = [(256, 1536), (256, 7168), (4096, 1536), (128, 7168), (128,), (128,), (32, 7168)]
    q_lora, hidden, *params = [
        (torch.randn(shape, device="cuda", generator=rng) * 0.125).to(BF16) for shape in shapes
    ]
    row = slice(26, 27)
    batch_q, batch_k, batch_gate = ops.dsa_indexer_project(q_lora, hidden, *params)
    solo_q, solo_k, solo_gate = ops.dsa_indexer_project(q_lora[row], hidden[row], *params)
    for batch, solo in ((batch_q, solo_q), (batch_k, solo_k), (batch_gate, solo_gate)):
        _bits(batch[row], solo)

    history = torch.randn((4095, 128), dtype=BF16, device="cuda", generator=rng)
    for contract in (A, B):
        batch = _prepare(contract, batch_q, torch.cat((history, batch_k[row])), batch_gate)
        solo = _prepare(contract, solo_q, torch.cat((history, solo_k)), solo_gate)
        batch_starts, batch_ends = _bounds(256, 4096, device="cuda")
        prefill_q, prefill_k, prefill_weights, prefill_scales = batch
        decode_q, decode_k, decode_weights, decode_scales = solo
        batch_scores = ops.dsa_indexer_scores_prefill(
            prefill_q,
            prefill_k,
            prefill_weights,
            batch_starts,
            batch_ends,
            contract=contract,
            k_scale=prefill_scales,
        )
        solo_scores = ops.dsa_indexer_scores_prefill(
            decode_q,
            decode_k,
            decode_weights,
            batch_starts[row],
            batch_ends[row],
            contract=contract,
            k_scale=decode_scales,
        )
        _bits(batch_scores[row], solo_scores)
        batch_indices = ops.dsa_indexer_topk(
            batch_scores, batch_starts, batch_ends, contract=contract
        )
        solo_indices = ops.dsa_indexer_topk(
            solo_scores, batch_starts[row], batch_ends[row], contract=contract
        )
        assert torch.equal(batch_indices[row], solo_indices)


def _prepare(contract, q, k, raw_gate):
    if contract == B:
        q8, _, w = ops.dsa_indexer_quantize_q_and_gate_fp8(q, raw_gate)
        k8, ks = ops.dsa_indexer_quantize_k_fp8(k)
        return q8, k8, w, ks
    return q, k, ops.dsa_indexer_weights_bf16(raw_gate), None


@HOPPER
@PROFILE_CASES
@pytest.mark.parametrize("distribution", ["normal", "wide_exponent"])
def test_scorer_matches_sequential_fp32(contract, distribution):
    rng = torch.Generator(device="cuda").manual_seed(139)
    q = torch.randn((3, 32, 128), device="cuda", generator=rng)
    k = torch.randn((73, 128), device="cuda", generator=rng)
    gate = torch.randn((3, 32), device="cuda", generator=rng).to(BF16)
    if distribution == "wide_exponent":
        q *= torch.exp2(torch.linspace(-12, 12, 128, device="cuda"))
        k *= torch.exp2(torch.linspace(12, -12, 128, device="cuda"))
    q, k, weights, scale = _prepare(contract, q.to(BF16), k.to(BF16), gate)
    starts = torch.tensor([3, 31, 73], device="cuda")
    ends = torch.tensor([70, 40, 73], device="cuda")
    got = ops.dsa_indexer_scores_prefill(
        q, k, weights, starts, ends, k_scale=scale, contract=contract
    )
    want = dsa_indexer_scores_fp32_ref(q, k, weights, starts, ends, k_scale=scale)
    _bits(got, want)
    if distribution == "normal":
        oracle = dsa_indexer_scores_fp64(q, k, weights, starts, ends, k_scale=scale)
        torch.testing.assert_close(got.double(), oracle, atol=1e-4, rtol=1e-4)


@HOPPER
def test_fp8_queries_ieee_division_and_head_gate():
    rng = torch.Generator(device="cuda").manual_seed(521)
    q = torch.randn((7, 32, 128), device="cuda", generator=rng).to(BF16)
    gate = torch.randn((32, 7), device="cuda", generator=rng).to(BF16).T
    q[0, 0] = 0
    q[0, 1] = 0
    q[0, 1, :4] = torch.tensor([1.0, 2**-16, -(2**-16), -0.0], device="cuda")
    q[0, 2, 0] = 1.015625
    actual = ops.dsa_indexer_quantize_q_and_gate_fp8(q, gate)
    expected = dsa_quantize_q_fp8_ref(q, gate)
    for a, e in zip(actual, expected, strict=True):
        _bits(a, e)
    codes, scales, weights = actual
    assert codes.view(torch.uint8)[0, 1, 1:4].tolist() == [3, 131, 128]
    _bits(weights, dsa_head_gate_fp8_ref(gate, scales))


@HOPPER
def test_fp8_writer_matches_sglang_arithmetic_and_reads_reference_pages():
    page_size, pages = 64, 3
    width = page_size * 132
    rng = torch.Generator(device="cuda").manual_seed(401)
    k = torch.randn((130, 128), device="cuda", generator=rng).to(BF16)
    k[0] *= 0
    k[1] = torch.linspace(-1, 1, 128, device="cuda")
    k[1, 0] = 1.015625
    k[1, 1:4] = torch.tensor([0.5, -(2**-16), -0.0], device="cuda")
    storage = torch.full((pages, width + 32), 0xA5, device="cuda", dtype=torch.uint8)
    expected_storage = storage.clone()
    buf, expected = storage[:, :width], expected_storage[:, :width]
    page_order = torch.tensor([[2, 0, 1]], device="cuda")
    slots = (page_order.T * page_size + torch.arange(page_size, device="cuda")).flatten()[: len(k)]
    loc = torch.stack((slots, slots), dim=1)[:, 1]
    assert not loc.is_contiguous() and buf.stride(0) > width
    ops.dsa_indexer_store_k_fp8(k, buf, loc)
    dsa_store_fp8_cache_ref(k, expected, loc, page_size)
    torch.testing.assert_close(storage, expected_storage, atol=0, rtol=0)

    codes, scale = ops.dsa_indexer_quantize_k_fp8(k)
    reference_codes, reference_scale = dsa_quantize_fp8_cache_ref(k)
    _bits(codes, reference_codes)
    _bits(scale, reference_scale)
    _bits(scale[1:2], torch.tensor([0.0022670200560241938], device="cuda"))
    expected_key_bytes = expected[:, : page_size * 128].view(pages, page_size, 128)
    expected_scales = expected[:, page_size * 128 :].view(torch.float32)
    physical = loc // page_size, loc % page_size
    assert torch.equal(codes.view(torch.uint8), expected_key_bytes[physical])
    _bits(scale, expected_scales[physical])

    q = torch.randn((1, 32, 128), device="cuda", generator=rng).to(BF16)
    q, _, weights = ops.dsa_indexer_quantize_q_and_gate_fp8(q, q[:, :, 0])
    start, end = _bounds(1, len(k), device="cuda")
    direct = ops.dsa_indexer_scores_prefill(
        q, codes, weights, start, end, contract=B, k_scale=scale
    )
    for cache in (buf, expected):
        paged = ops.dsa_indexer_scores_decode(
            q, cache, weights, page_order, end, contract=B, max_context_len=192
        )
        _bits(paged[:, : len(k)], direct)
        assert torch.isneginf(paged[:, len(k) :]).all()


def _cache(contract, k, loc, pages):
    if contract == B:
        cache = torch.empty((pages, PAGE_SIZE * 132), device=k.device, dtype=torch.uint8)
        ops.dsa_indexer_store_k_fp8(k, cache, loc)
    else:
        cache = torch.empty((pages, PAGE_SIZE, 128), device=k.device, dtype=BF16)
        cache.view(-1, 128)[loc] = k
    return cache


@HOPPER
@PROFILE_CASES
def test_packed_batch_chunk_permutation_and_paged_bit_invariance(contract):
    rng = torch.Generator(device="cuda").manual_seed(31)
    q_raw = torch.randn((512, 32, 128), device="cuda", generator=rng).to(BF16)
    k_raw = torch.randn((512, 128), device="cuda", generator=rng).to(BF16)
    gate = torch.randn((512, 32), device="cuda", generator=rng).to(BF16)
    q, keys, weights, scale = _prepare(contract, q_raw, k_raw, gate)
    cu = torch.tensor([0, 13, 506, 512])
    prefill_kwargs = {"contract": contract, "k_scale": scale}
    full = ops.dsa_indexer_scores_prefill(q, keys, weights, cu_seqlens=cu, **prefill_kwargs)
    starts, ends = packed_causal_ranges(cu, rows=512, width=512, device=q.device)
    columns = torch.arange(512, device="cuda")
    padding = (columns < starts[:, None]) | (columns >= ends[:, None])
    assert torch.isneginf(full[padding]).all()

    for row_count in (1, 17, 64):
        chunk = slice(13, 13 + row_count)
        scored = ops.dsa_indexer_scores_prefill(
            q[chunk], keys, weights[chunk], cu_seqlens=cu, query_start=13, **prefill_kwargs
        )
        _bits(scored, full[chunk])
        _bits(scored[:1], full[13:14])

    perm = torch.randperm(512, device="cuda", generator=rng)
    permuted = ops.dsa_indexer_scores_prefill(
        q[perm], keys, weights[perm], starts[perm], ends[perm], **prefill_kwargs
    )
    _bits(permuted, full[perm])
    second = slice(13, 506)
    if scale is not None:
        prefill_kwargs["k_scale"] = scale[second]
    unpacked = ops.dsa_indexer_scores_prefill(
        q[second],
        keys[second],
        weights[second],
        cu_seqlens=torch.tensor([0, 493]),
        **prefill_kwargs,
    )
    _bits(unpacked, full[second, second])

    # Physically reorder pages and leave unused block-table entries invalid.
    docs = torch.full((3, 8), -1, device="cuda", dtype=torch.int32)
    reordered = torch.randperm(10, generator=rng, device="cuda").int()
    docs[0, 0], docs[1], docs[2, 0] = reordered[0], reordered[1:9], reordered[9]
    local_keys = columns - starts
    seq_ids = torch.bucketize(columns, cu[1:].to(q.device), right=True)
    locations = (docs[seq_ids, local_keys // PAGE_SIZE] * PAGE_SIZE + local_keys % PAGE_SIZE).long()
    cache = _cache(contract, k_raw, locations, 10)
    lengths = ends - starts
    paged = ops.dsa_indexer_scores_decode(
        q, cache, weights, docs[seq_ids], lengths, max_context_len=512, contract=contract
    )
    valid = columns < lengths[:, None]
    aligned = torch.gather(full, 1, (columns + starts[:, None]).clamp_max(511).long())
    _bits(paged[valid], aligned[valid])
    assert torch.isneginf(paged[~valid]).all()
    for row_count in (1, 17, 64):
        sub = slice(13, 13 + row_count)
        decoded = ops.dsa_indexer_scores_decode(
            q[sub],
            cache,
            weights[sub],
            docs[seq_ids[sub]],
            lengths[sub],
            max_context_len=512,
            contract=contract,
        )
        _bits(decoded, paged[sub])
    reordered_pages = ops.dsa_indexer_scores_decode(
        q[perm],
        cache,
        weights[perm],
        docs[seq_ids[perm]],
        lengths[perm],
        max_context_len=512,
        contract=contract,
    )
    _bits(reordered_pages, paged[perm])


@HOPPER
@PROFILE_CASES
@pytest.mark.parametrize("length", [4096, 8192])
@pytest.mark.parametrize("ties", [False, True], ids=["random", "heavy_ties"])
def test_sparse_top2048_packed_vs_paged(contract, length, ties):
    rng = torch.Generator(device="cuda").manual_seed(65)
    prefix, suffix = 7, 3
    width = length + prefix + suffix
    q = torch.randn((1, 32, 128), device="cuda", generator=rng).to(BF16)
    k = torch.randn((width, 128), device="cuda", generator=rng).to(BF16)
    gate = torch.randn((1, 32), device="cuda", generator=rng).to(BF16)
    if ties:
        q.fill_(1)
        k.fill_(-1)
        gate[0, :16] = -1
        gate[0, 16:] = 1
    q, keys, weights, scale = _prepare(contract, q, k, gate)
    cu = torch.tensor([0, prefix, prefix + length, width])
    packed = ops.dsa_indexer_scores_prefill(
        q,
        keys,
        weights,
        cu_seqlens=cu,
        query_start=prefix + length - 1,
        k_scale=scale,
        contract=contract,
    )
    assert torch.isneginf(packed[:, :prefix]).all()
    assert torch.isneginf(packed[:, prefix + length :]).all()
    pages = length // PAGE_SIZE
    table = torch.randperm(pages, device="cuda", generator=rng).int()[None]
    slots = (table.T * PAGE_SIZE + torch.arange(PAGE_SIZE, device="cuda")).flatten()
    cache = _cache(contract, k[prefix : prefix + length], slots, pages)
    starts, ends = _bounds(1, length, device="cuda")
    paged = ops.dsa_indexer_scores_decode(q, cache, weights, table, ends, contract=contract)
    _bits(packed[:, prefix : prefix + length], paged)
    prefill_indices = ops.dsa_indexer_topk(
        packed, starts + prefix, ends + prefix, contract=contract
    )
    decode_indices = ops.dsa_indexer_topk(paged, starts, ends, contract=contract)
    assert torch.equal(prefill_indices, decode_indices)
    if ties:
        assert (paged.view(torch.int32) == 0).all()
        expected = torch.arange(length - 1, length - 2049, -1, device="cuda", dtype=torch.int32)
        assert torch.equal(decode_indices[0], expected)
    else:
        assert (decode_indices >= 0).all() and decode_indices.unique().numel() == 2048


@HOPPER
def test_handoff_cuda():
    _topk_ranges("cuda")


@HOPPER
def test_cuda_inputs_fail_closed():
    q = torch.zeros((1, 32, 128), device="cuda", dtype=BF16)
    k = torch.zeros((1, 128), device="cuda", dtype=BF16)
    w = torch.zeros((1, 32), device="cuda")
    starts, ends = _bounds(1, 1, device="cuda")
    with pytest.raises(ValueError, match="q must be torch.float8"):
        ops.dsa_indexer_scores_prefill(q, k, w, starts, ends, contract=B)
    with pytest.raises(ValueError, match="keys must be torch.bfloat16"):
        ops.dsa_indexer_scores_prefill(q, k.to(FP8), w, starts, ends)
    with pytest.raises(ValueError, match="requires FP32 k_scale"):
        ops.dsa_indexer_scores_prefill(q.to(FP8), k.to(FP8), w, starts, ends, contract=B)
    with pytest.raises(ValueError, match="strictly positive"):
        ops.dsa_indexer_scores_prefill(
            q.to(FP8), k.to(FP8), w, starts, ends, contract=B, k_scale=w[0, :1]
        )
    with pytest.raises(ValueError, match="ue8m0|scale_fmt"):
        replace(B, scale_fmt="ue8m0")
    width = PAGE_SIZE * 132
    misaligned = torch.empty((2, width + 4), device="cuda", dtype=torch.uint8)[:, 1 : width + 1]
    bad_stride = torch.empty((2, width + 1), device="cuda", dtype=torch.uint8)[:, :width]
    for cache in (misaligned, bad_stride):
        with pytest.raises(ValueError, match="aligned"):
            ops.dsa_indexer_store_k_fp8(k, cache, starts)
        with pytest.raises(ValueError, match="aligned"):
            ops.dsa_indexer_scores_decode(q.to(FP8), cache, w, starts[None], ends, contract=B)
    with pytest.raises(ValueError, match="cu_seqlens"):
        ops.dsa_indexer_scores_prefill(q, k, w, cu_seqlens=torch.tensor([0, 2]))
    with pytest.raises(ValueError, match="row ranges"):
        ops.dsa_indexer_scores_prefill(q, k, w, starts, ends + 1)
    cache = k.expand(64, 128).reshape(1, 64, 128)
    with pytest.raises(ValueError, match="physical pages"):
        ops.dsa_indexer_scores_decode(q, cache, w, -ends[None], ends)
    with pytest.raises(ValueError, match="distinct"):
        ops.dsa_indexer_store_k_fp8(
            k.expand(2, 128),
            torch.empty((1, width), dtype=torch.uint8, device="cuda"),
            starts.expand(2),
        )


@HOPPER
@PROFILE_CASES
def test_empty_inputs_and_masked_nan(contract):
    q = torch.ones((1, 32, 128), device="cuda", dtype=BF16)
    k = torch.ones((2, 128), device="cuda", dtype=BF16)
    q, keys, weights, scale = _prepare(contract, q, k, q[..., 0])
    keys.view(torch.uint8)[1].fill_(0xFF)
    starts, ends = _bounds(1, 1, device="cuda")
    assert ops.dsa_indexer_scores_prefill(
        q[:0], keys, weights[:0], starts[:0], ends[:0], k_scale=scale, contract=contract
    ).shape == (0, 2)
    assert ops.dsa_indexer_scores_prefill(
        q,
        keys[:0],
        weights,
        starts,
        starts,
        k_scale=None if scale is None else scale[:0],
        contract=contract,
    ).shape == (1, 0)
    result = ops.dsa_indexer_scores_prefill(
        q, keys, weights, starts, ends, k_scale=scale, contract=contract
    )
    assert torch.isfinite(result[:, :1]).all()
    assert torch.isneginf(result[:, 1:]).all()


@HOPPER
@PROFILE_CASES
def test_capture_store_decode_select_replays_with_new_metadata(contract):
    rows, width = 3, 4096
    pages = width // PAGE_SIZE
    rng = torch.Generator(device="cuda").manual_seed(92415)
    q = torch.randn((rows, 32, 128), device="cuda", generator=rng, dtype=BF16)
    gate = torch.randn((rows, 32), device="cuda", generator=rng, dtype=BF16)
    keys = torch.randn((width, 128), device="cuda", generator=rng, dtype=BF16)
    slots = torch.arange(width, device="cuda", dtype=torch.int64)
    cache = _cache(contract, keys, slots, pages)
    expected_cache = cache.clone()
    update = keys[:rows].clone()
    loc = slots[:rows].clone()
    if contract == B:
        q, _, weights = ops.dsa_indexer_quantize_q_and_gate_fp8(q, gate)
    else:
        weights = ops.dsa_indexer_weights_bf16(gate)
    table = torch.arange(pages, device="cuda", dtype=torch.int32).repeat(rows, 1)
    starts, ends = _bounds(rows, width, device="cuda")
    scores = torch.empty((rows, width), device="cuda", dtype=torch.float32)
    indices = torch.empty((rows, 2048), device="cuda", dtype=torch.int32)

    def run():
        if contract == B:
            ops.dsa_indexer_store_k_fp8(update, cache, loc, check=False)
        result = ops.dsa_indexer_scores_decode(
            q,
            cache,
            weights,
            table,
            ends,
            contract=contract,
            check=False,
            zero_starts=starts,
            max_context_len=width,
            out=scores,
        )
        assert result is scores
        assert (
            ops.dsa_indexer_topk(result, starts, ends, contract=contract, check=False, out=indices)
            is indices
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        run()
    for lengths in ([0, 63, 2049], [1, 2051, 4096]):
        ends.copy_(ends.new_tensor(lengths))
        table.copy_(table.roll(1, 1))
        loc.add_(PAGE_SIZE)
        update.neg_()
        scores.fill_(torch.nan)
        indices.fill_(-2)
        graph.replay()
        if contract == B:
            ops.dsa_indexer_store_k_fp8(update, expected_cache, loc)
            assert torch.equal(cache, expected_cache)
        expected = ops.dsa_indexer_scores_decode(
            q, expected_cache, weights, table, ends, contract=contract, max_context_len=width
        )
        _bits(scores, expected)
        assert torch.equal(indices, ops.dsa_indexer_topk(expected, starts, ends, contract=contract))


@HOPPER
def test_score_output_buffer_safety_and_empty_width():
    q = torch.zeros((2, 32, 128), device="cuda", dtype=BF16)
    cache = torch.zeros((1, PAGE_SIZE, 128), device="cuda", dtype=BF16)
    weights = torch.ones((2, 32), device="cuda")
    table = torch.zeros((2, 1), dtype=torch.int32, device="cuda")
    starts, ends = _bounds(2, 32, device="cuda")
    args = q, cache, weights, table, ends
    with pytest.raises(RuntimeError, match="separate storage"):
        ops.dsa_indexer_scores_decode(*args, out=weights)
    with pytest.raises(ValueError, match="detached"):
        ops.dsa_indexer_scores_decode(*args, out=torch.empty_like(weights, requires_grad=True))
    zero = weights.new_empty((2, 0))
    result = ops.dsa_indexer_scores_decode(
        q,
        cache,
        weights,
        table,
        starts,
        check=False,
        zero_starts=starts,
        max_context_len=0,
        out=zero,
    )
    assert result is zero
