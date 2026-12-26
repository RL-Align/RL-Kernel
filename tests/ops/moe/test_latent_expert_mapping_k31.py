# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""CPU dispatch contracts and full-width Hopper WS1 forward/backward gates."""

from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch
from torch import Tensor

from rl_engine.backends.cuda.moe import latent_expert_mapping as cuda
from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.latent_moe import (
    DENSE_INTERMEDIATE_SIZE,
    EP_SIZES,
    HIDDEN_SIZE,
    LATENT_SIZE,
    MAX_GLOBAL_TOKEN_ID,
    NUM_EXPERTS,
    RMS_NORM_EPS,
    SHARED_INTERMEDIATE_SIZE,
    K31ExpertOwnershipMap,
    K31LatentMoEContract,
    LatentMoEContractError,
)
from rl_engine.ops.autograd.canonical_backward import CanonicalRowOrder, canonical_backward_session
from rl_engine.ops.moe.latent_expert_mapping import (
    K31ExpertDispatchMap,
    build_k31_expert_dispatch_map,
    k31_dense_mlp,
    k31_latent_down_proj,
    k31_latent_moe_add,
    k31_latent_moe_provenance,
    k31_latent_norm_up_proj,
    k31_layer_weight_map,
    k31_shared_experts_mlp,
    regroup_k31_ep_received_rows,
    validate_k31_ep_token_ranges,
)
from rl_engine.reference.moe.latent_expert_mapping import (
    reference_dense_mlp,
    reference_dispatch_map,
    reference_gather_latent,
    reference_latent_down_proj,
    reference_latent_norm_up_proj,
    reference_math,
    reference_rmsnorm,
    reference_scatter_to_slots,
    reference_shared_experts_mlp,
    reference_situ_glu,
)

_SM90 = (
    torch.version.hip is None
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (9, 0)
)
pytestmark = pytest.mark.ws1
hopper = pytest.mark.skipif(not _SM90, reason="requires NVIDIA Hopper SM90")
OPERATORS = {
    "dense": (k31_dense_mlp, reference_dense_mlp),
    "down": (k31_latent_down_proj, reference_latent_down_proj),
    "norm_up": (k31_latent_norm_up_proj, reference_latent_norm_up_proj),
    "shared": (k31_shared_experts_mlp, reference_shared_experts_mlp),
}


@pytest.fixture(params=["cpu", pytest.param("cuda", marks=[hopper, pytest.mark.cuda_only])])
def device(request):
    return request.param


def _bits(actual: Tensor, expected: Tensor) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    integer = {torch.bfloat16: torch.int16, torch.float32: torch.int32}.get(actual.dtype)
    if integer is not None:
        actual = actual.contiguous().view(integer)
        expected = expected.contiguous().view(integer)
    mismatch = (actual != expected).count_nonzero().item()
    assert mismatch == 0, f"{mismatch} raw values differ"


def _check_map(actual: K31ExpertDispatchMap, expected: dict[str, Tensor]) -> None:
    for field, expected_tensor in expected.items():
        _bits(getattr(actual, field), expected_tensor)


def test_config_and_all_layer_weight_keys():
    text = asdict(K31LatentMoEContract())
    raw_config = {"text_config": text}
    assert K31LatentMoEContract.from_config(raw_config) == K31LatentMoEContract()
    assert K31LatentMoEContract.from_text_config(SimpleNamespace(**text)) == K31LatentMoEContract()
    dense = k31_layer_weight_map(0, raw_config)
    prefix = "language_model.model.layers.0.mlp."
    assert dense.dense is not None
    assert asdict(dense.dense) == {
        f"{name}_proj": f"{prefix}{name}_proj.weight" for name in ("gate", "up", "down")
    }
    assert not dense.experts and dense.routed_expert_norm is None and dense.router_weight is None
    assert dense.shared_experts is None

    for layer in range(1, 93):
        moe = k31_layer_weight_map(layer, SimpleNamespace(**text))
        prefix = f"language_model.model.layers.{layer}.block_sparse_moe."
        assert moe.layer_idx == layer and moe.dense is None
        assert moe.router_weight == prefix + "gate.weight"
        assert moe.router_bias == prefix + "gate.e_score_correction_bias"
        assert moe.routed_expert_down_proj == prefix + "routed_expert_down_proj.weight"
        assert moe.routed_expert_norm == prefix + "routed_expert_norm.weight"
        assert moe.routed_expert_up_proj == prefix + "routed_expert_up_proj.weight"
        assert moe.shared_experts is not None
        assert asdict(moe.shared_experts) == {
            f"{p}_proj": f"{prefix}shared_experts.{p}_proj.weight" for p in ("gate", "up", "down")
        }
        assert len(moe.experts) == NUM_EXPERTS
        for expert, mapping in enumerate(moe.experts):
            for projection in ("w1", "w3", "w2"):
                entry = getattr(mapping, projection)
                base = f"{prefix}experts.{expert}.{projection}."
                assert entry.weight_packed == base + "weight_packed"
                assert entry.weight_scale == base + "weight_scale"

    with pytest.raises(LatentMoEContractError, match="latent_moe_use_norm"):
        k31_layer_weight_map(1, dict(text, latent_moe_use_norm=False))
    with pytest.raises(LatentMoEContractError, match="layer_idx"):
        k31_layer_weight_map(93, raw_config)
    with pytest.raises(LatentMoEContractError, match="first_k_dense_replace"):
        k31_layer_weight_map(0, dict(text, first_k_dense_replace=2))
    with pytest.raises(LatentMoEContractError, match="missing"):
        K31LatentMoEContract.from_text_config({})
    assert k31_layer_weight_map(3, dict(text, num_hidden_layers=4)).layer_idx == 3
    with pytest.raises(LatentMoEContractError, match="layer_idx"):
        k31_layer_weight_map(4, dict(text, num_hidden_layers=4))


@pytest.mark.parametrize("ep_size", EP_SIZES)
def test_expert_ownership(ep_size):
    maps = [K31ExpertOwnershipMap(ep_size, rank, 92) for rank in range(ep_size)]
    assert [expert for owner in maps for expert in owner.experts] == list(range(NUM_EXPERTS))
    for owner in maps:
        assert {owner.owner(expert) for expert in owner.experts} == {owner.ep_rank}
        with pytest.raises(LatentMoEContractError, match="routed expert"):
            owner.owner(NUM_EXPERTS)


def test_layer_and_shape_rejections():
    invalid = torch.empty(0)
    for op, args in (
        (k31_latent_down_proj, (invalid, invalid)),
        (k31_latent_norm_up_proj, (invalid, invalid, invalid)),
        (k31_shared_experts_mlp, (invalid,) * 4),
        (k31_latent_moe_add, (invalid, invalid)),
        (build_k31_expert_dispatch_map, (invalid, invalid)),
        (regroup_k31_ep_received_rows, (invalid, invalid)),
    ):
        with pytest.raises(LatentMoEContractError, match="Layer 0"):
            op(*args, layer_idx=0)
    with pytest.raises(LatentMoEContractError, match="Layer 0"):
        K31ExpertOwnershipMap(layer_idx=0)
    with pytest.raises(LatentMoEContractError, match="dense MLP"):
        k31_dense_mlp(*(invalid,) * 4, layer_idx=1)
    with pytest.raises(LatentMoEContractError, match="latent_moe_use_norm"):
        k31_latent_norm_up_proj(invalid, invalid, invalid, latent_moe_use_norm=False)
    with pytest.raises(LatentMoEContractError, match="BF16"):
        k31_latent_down_proj(torch.empty(1, HIDDEN_SIZE), invalid)
    with pytest.raises(LatentMoEContractError, match="w_routed_down"):
        k31_latent_down_proj(torch.empty(1, HIDDEN_SIZE, dtype=torch.bfloat16), invalid)
    with pytest.raises(LatentMoEContractError, match="shape"):
        k31_shared_experts_mlp(*(invalid,) * 4)


@pytest.mark.parametrize("ep_size", EP_SIZES)
def test_dispatch_all_experts_and_csr(ep_size, device):
    ids = torch.arange(NUM_EXPERTS, dtype=torch.int32, device=device).reshape(-1, 16)
    weights = ids.float() / NUM_EXPERTS
    for rank in range(ep_size):
        args = {"ep_size": ep_size, "ep_rank": rank}
        result = build_k31_expert_dispatch_map(ids, weights, **args)
        _check_map(result, reference_dispatch_map(ids, weights, **args))
        assert result.expert_offsets.numel() == NUM_EXPERTS // ep_size + 1


def test_dispatch_sparse_empty_and_nonmonotonic_ids(device):
    ids = torch.arange(15, -1, -1, device=device).repeat(2, 1)
    weights = torch.arange(32, dtype=torch.float32, device=device).reshape(2, 16) / 32
    weights[0, 0] = -0.0
    token_ids = torch.tensor([90, 10], device=device)
    latent = torch.arange(2 * LATENT_SIZE, device=device).reshape(2, LATENT_SIZE).bfloat16()
    for rank in (0, 1):
        args = {"ep_size": 2, "ep_rank": rank, "global_token_ids": token_ids}
        result = build_k31_expert_dispatch_map(ids, weights, **args)
        _check_map(result, reference_dispatch_map(ids, weights, **args))
        assert result.global_token_ids.tolist() == ([10, 90] * 16 if rank == 0 else [])
        gathered = result.gather_latent(latent)
        _bits(gathered, reference_gather_latent(latent, result.token_indices))
        _bits(
            result.scatter_to_slots(gathered, 2),
            reference_scatter_to_slots(gathered, result.output_slot, 2),
        )
    empty = build_k31_expert_dispatch_map(ids[:0], weights[:0], token_base=1 << 70)
    assert empty.expert_offsets.count_nonzero() == 0 and empty.output_slot.numel() == 0
    assert empty.gather_latent(latent[:0]).shape == (0, LATENT_SIZE)
    assert empty.scatter_to_slots(latent[:0], 0).shape == (0, 16, LATENT_SIZE)
    with pytest.raises(LatentMoEContractError, match="y_lat"):
        empty.gather_latent(latent)
    with pytest.raises(LatentMoEContractError, match="token count"):
        empty.scatter_to_slots(latent[:0], 1)


def test_dispatch_rejections(device):
    ids = torch.arange(16, device=device).repeat(2, 1)
    weights = torch.ones_like(ids, dtype=torch.float32)
    for kwargs, message in (
        ({"ep_size": 3}, "ep_size"),
        ({"ep_size": 64}, "ep_size"),
        ({"ep_rank": -1}, "ep_rank"),
        ({"ep_size": 2, "ep_rank": 2}, "ep_rank"),
        ({"token_base": -1}, "token_base"),
        ({"token_base": MAX_GLOBAL_TOKEN_ID}, "59-bit"),
        ({"token_base": 1 << 60}, "59-bit"),
        ({"global_token_ids": ids[:, :1]}, "int64"),
        ({"global_token_ids": ids[:, 0].int()}, "int64"),
        ({"global_token_ids": ids[:, 0], "token_base": 1}, "exclusive"),
        ({"global_token_ids": torch.tensor([-1, 0], device=device)}, "outside"),
        ({"global_token_ids": torch.tensor([0, 1 << 59], device=device)}, "outside"),
        ({"global_token_ids": torch.tensor([0, 1 << 60], device=device)}, "outside"),
        ({"global_token_ids": torch.tensor([2, 2], device=device)}, "duplicate global"),
        ({"ep_size": 2, "expected_local_rows": 0}, "unexpected EP owner"),
    ):
        with pytest.raises(LatentMoEContractError, match=message):
            build_k31_expert_dispatch_map(ids, weights, **kwargs)

    for bad_ids, bad_weights, message in (
        (ids[:, :-1], weights, "shape"),
        (ids.float(), weights, "int32 or int64"),
        (ids, weights.bfloat16(), "FP32"),
        (ids, weights[:1], "FP32"),
        (ids, weights.masked_fill(ids == 0, float("inf")), "non-finite"),
        (ids.masked_fill(ids == 0, -1), weights, "out of range"),
        (ids.masked_fill(ids == 0, NUM_EXPERTS), weights, "out of range"),
        (ids.masked_fill(ids == 0, 1), weights, "duplicate experts"),
    ):
        with pytest.raises(LatentMoEContractError, match=message):
            build_k31_expert_dispatch_map(bad_ids, bad_weights)

    with pytest.raises(LatentMoEContractError, match="nonnegative"):
        regroup_k31_ep_received_rows(ids[0], ids[0] - 1)
    with pytest.raises(LatentMoEContractError, match="local expert ID"):
        regroup_k31_ep_received_rows(ids[0] + NUM_EXPERTS // 2, ids[0], ep_size=2)
    with pytest.raises(LatentMoEContractError, match="int64"):
        regroup_k31_ep_received_rows(ids[0], ids[0].int())


@pytest.mark.parametrize(
    "ranges",
    [[(-1, 1)], [(0, -1)], [(1 << 59, 1)], [(MAX_GLOBAL_TOKEN_ID, 2)], [(0, 4), (3, 1)]],
)
def test_invalid_ep_token_ranges(ranges):
    with pytest.raises(LatentMoEContractError):
        validate_k31_ep_token_ranges(ranges)


def test_ep_source_global_uniqueness_and_int64_roundtrip(device):
    ids = torch.arange(16, device=device).reshape(1, 16).flip(1)
    weights = torch.arange(16, device=device, dtype=torch.float32).reshape_as(ids) / 16
    a = build_k31_expert_dispatch_map(ids, weights, ep_size=2)
    b = build_k31_expert_dispatch_map(ids + 16, weights, ep_size=2)
    assert torch.unique(torch.cat((a.global_slot_keys, b.global_slot_keys))).numel() == 16
    with pytest.raises(LatentMoEContractError, match="duplicate owner-local"):
        regroup_k31_ep_received_rows(
            torch.cat((a.local_expert_ids, b.local_expert_ids)),
            torch.cat((a.global_slot_keys, b.global_slot_keys)),
            ep_size=2,
        )

    other = build_k31_expert_dispatch_map(ids + NUM_EXPERTS // 2, weights, ep_size=2, ep_rank=1)
    for owner in (a, other):
        assert (
            regroup_k31_ep_received_rows(
                owner.local_expert_ids, owner.global_slot_keys, ep_size=2
            ).numel()
            == 16
        )
    with pytest.raises(LatentMoEContractError, match="overlapping"):
        validate_k31_ep_token_ranges([(0, 1), (0, 1)])

    validate_k31_ep_token_ranges([(MAX_GLOBAL_TOKEN_ID, 1), (0, 1), (0, 0), (1 << 59, 0)])
    last = build_k31_expert_dispatch_map(ids, weights, ep_size=2, token_base=MAX_GLOBAL_TOKEN_ID)
    reconstructed = build_k31_expert_dispatch_map(
        ids.repeat(2, 1),
        weights.repeat(2, 1),
        global_token_ids=torch.tensor([0, MAX_GLOBAL_TOKEN_ID], device=device),
        ep_size=2,
    )
    packed = torch.cat((last.global_slot_keys, a.global_slot_keys))
    assert packed.unique().numel() == 32 and int(packed.max()) == torch.iinfo(torch.int64).max
    order = regroup_k31_ep_received_rows(
        torch.cat((last.local_expert_ids, a.local_expert_ids)), packed, ep_size=2
    )
    _bits(packed[order], reconstructed.global_slot_keys)
    _bits(packed[order] // 16, reconstructed.global_token_ids)
    _bits((packed[order] % 16).int(), reconstructed.slot_indices)
    _bits(torch.cat((last.route_weights, a.route_weights))[order], reconstructed.route_weights)


def test_situ_uses_only_shared_cuda_profile(monkeypatch):
    packed = torch.tensor([[-32, -1, -0.0, 3, 40, -1, 0.5, 60]], dtype=torch.bfloat16)

    def unavailable(x, *, beta, linear_beta, impl):
        assert x is packed and x.is_contiguous()
        assert (beta, linear_beta, impl) == (4.0, 25.0, "cuda")
        raise RuntimeError("missing shared SiTU")

    monkeypatch.setattr(cuda, "_situ_glu", unavailable)
    with pytest.raises(RuntimeError, match="missing shared SiTU"):
        cuda.situ_glu(packed)
    assert k31_latent_moe_provenance()["situ_glu"] == "situ-glu-cuda-v1"


@pytest.mark.cuda_only
@hopper
def test_shared_situ_reference_and_grad():
    packed = torch.tensor(
        [[-32, -1, -0.0, 3, 40, -1, 0.5, 60]], dtype=torch.bfloat16, device="cuda"
    )
    expected = reference_situ_glu(packed, dtype=torch.float32).bfloat16()
    candidate = packed.detach().requires_grad_()
    golden = packed.double().requires_grad_()
    out = cuda.situ_glu(candidate)
    _bits(out, expected)
    (actual_grad,) = torch.autograd.grad(out.sum(), candidate)
    (golden_grad,) = torch.autograd.grad(reference_situ_glu(golden).sum(), golden)
    torch.testing.assert_close(actual_grad, golden_grad.bfloat16(), atol=0.0, rtol=0.009)


def test_final_add():
    up = torch.randn(3, HIDDEN_SIZE, dtype=torch.bfloat16, requires_grad=True)
    shared = torch.randn_like(up, requires_grad=True)
    dy = torch.randn_like(up)
    y = k31_latent_moe_add(up, shared, layer_idx=92)
    _bits(y, up + shared)
    dx, ds = torch.autograd.grad(y, (up, shared), dy)
    _bits(dx, dy)
    _bits(ds, dy)


def test_reference_disables_ambient_autocast(device):
    x = torch.tensor([[1.0, 1.0]], device=device, requires_grad=True)
    w = torch.tensor([[1.0, 1.0 / 256]], device=device, requires_grad=True)
    gamma = torch.ones_like(x[0])
    expected_norm = reference_latent_norm_up_proj(x, gamma, w)
    expected_mlp = reference_shared_experts_mlp(x, w, w, w.t())
    with torch.autocast(device, dtype=torch.bfloat16):
        out = reference_latent_down_proj(x, w)
        assert out.dtype == torch.float32 and out.item() == 1.00390625
        _bits(reference_latent_norm_up_proj(x, gamma, w), expected_norm)
        _bits(reference_shared_experts_mlp(x, w, w, w.t()), expected_mlp)
        with reference_math(device):
            dx, dw = torch.autograd.grad(out.sum(), (x, w))
        _bits(dx, w)
        _bits(dw, x)
        assert torch.is_autocast_enabled(device)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_fixed_size_order_checks_active_keys_and_masks_nonfinite_padding(dtype):
    keys = torch.tensor(
        [[-1, 0], [0, 1], [torch.iinfo(dtype).max, 0], [0, -2], [-1, 0]], dtype=dtype
    )
    values = torch.tensor([[float("nan")], [1.0], [2.0], [3.0], [float("inf")]])
    order = CanonicalRowOrder.from_keys(keys, fixed_size=True)
    _bits(order.select(values), torch.tensor([[3.0], [1.0], [2.0], [0.0], [0.0]]))
    with pytest.raises(RuntimeError, match="duplicate active logical keys"):
        CanonicalRowOrder.from_keys(keys[[0, 1, 1]], fixed_size=True)


def test_fixed_size_session_rejects_duplicate_keys_across_chunks():
    # Exercise the same assertion on CPU without invalidating a CUDA context.
    keys = torch.tensor([[1, 2], [-1, -1]])
    x = torch.ones(2, 1)
    with canonical_backward_session() as session:
        slots = [session.register("w", keys) for _ in range(2)]
        assert session.submit_linear("w", slots[0], x, x, torch.mul, fixed_size=True) is None
        with pytest.raises(RuntimeError, match="duplicate active logical keys"):
            session.submit_linear("w", slots[1], x, x, torch.mul, fixed_size=True)


def _random(shape: tuple[int, ...], generator: torch.Generator, scale: float = 1.0) -> Tensor:
    return (torch.randn(shape, device="cuda", generator=generator) * scale).bfloat16()


def _inputs(
    name: str, tokens: int, *, trainable: bool
) -> tuple[Tensor, tuple[Tensor, ...], Tensor]:
    gen = torch.Generator(device="cuda").manual_seed(92421)
    width = LATENT_SIZE if name == "norm_up" else HIDDEN_SIZE
    output = LATENT_SIZE if name == "down" else HIDDEN_SIZE

    def matrix(out_features: int, in_features: int) -> Tensor:
        return _random((out_features, in_features), gen, in_features**-0.5)

    weights: tuple[Tensor, ...]
    if name == "down":
        weights = (matrix(LATENT_SIZE, HIDDEN_SIZE),)
    elif name == "norm_up":
        gamma = (_random((LATENT_SIZE,), gen, 0.15).float() + 1).bfloat16()
        weights = (gamma, matrix(HIDDEN_SIZE, LATENT_SIZE))
    else:
        intermediate = DENSE_INTERMEDIATE_SIZE if name == "dense" else SHARED_INTERMEDIATE_SIZE
        weights = (
            matrix(intermediate, HIDDEN_SIZE),
            matrix(intermediate, HIDDEN_SIZE),
            matrix(HIDDEN_SIZE, intermediate),
        )
    x = _random((tokens, width), gen, 0.6)
    dy = _random((tokens, output), gen, 0.2)
    return x, tuple(weight.requires_grad_(trainable) for weight in weights), dy


def _accuracy(actual: Tensor, expected: Tensor, *, gradient: bool, kind: str = "reduction"):
    policy = resolve_tolerance(
        load_contract(),
        judgment="gradient_accuracy" if gradient else "forward_accuracy",
        op_class=kind,
        dtype=torch.bfloat16,
        arch_key="sm90",
        backend_profile="cuda_bf16",
    )
    compare_dtype = torch.float64 if expected.dtype == torch.float64 else torch.float32
    torch.testing.assert_close(
        actual.to(compare_dtype), expected.to(compare_dtype), atol=policy.atol, rtol=policy.rtol
    )


@pytest.mark.cuda_only
@hopper
@pytest.mark.parametrize("name", OPERATORS)
def test_full_width_forward_and_backward_accuracy(name):
    op, reference = OPERATORS[name]
    x, weights, dy = _inputs(name, 5, trainable=True)
    x.requires_grad_()
    result = op(x, *weights)
    actual_grads = torch.autograd.grad(result, (x, *weights), dy)
    assert result.dtype == torch.bfloat16
    assert all(grad.dtype == torch.bfloat16 for grad in actual_grads)
    for dtype, hf in [(torch.float32, False), (torch.float64, False)] + (
        [(torch.float32, True)] if name == "norm_up" else []
    ):
        leaves = tuple(t.detach().to(dtype).requires_grad_() for t in (x, *weights))
        with reference_math():
            target = reference(*leaves, dtype=dtype, **({"hf": True} if hf else {}))
            expected_grads = torch.autograd.grad(target, leaves, dy.to(dtype))
        _accuracy(result, target, gradient=False)
        for actual, expected in zip(actual_grads, expected_grads, strict=True):
            _accuracy(actual, expected, gradient=True)


@pytest.mark.cuda_only
@hopper
@pytest.mark.parametrize("transpose", ["weight", "input", "none"])
def test_full_tile_loads_match_masked_kernel(transpose):
    import triton

    m, n, k = 129, 3584, 7168
    a = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    b = torch.randn((k, n), device="cuda", dtype=torch.bfloat16)
    if transpose == "input":
        a = a.T.contiguous().T
    if transpose == "weight":
        b = b.T.contiguous().T
    reference = a.new_empty((m, n))
    cuda._gemm[(triton.cdiv(m, 64) * triton.cdiv(n, 128),)](
        a, b, reference, m, n, k, *a.stride(), *b.stride(), 64, 128, 64
    )
    _bits(cuda.matmul(a, b), reference)


@pytest.mark.cuda_only
@hopper
def test_rmsnorm_strict_and_hf_rounding():
    from rl_engine import _C

    x = torch.ones(2, LATENT_SIZE, dtype=torch.bfloat16, device="cuda")
    x[0, 0] = 0.6328125
    x[0, 1:257] = 1.0078125
    x[1].fill_(1024)
    x[1, 0] = 2**-126
    gamma = torch.full((LATENT_SIZE,), 1.015625, device=x.device, dtype=x.dtype)
    native, rstd = _C.rmsnorm_forward(x, gamma, RMS_NORM_EPS)
    result = cuda.rmsnorm(x, gamma, None)
    hf = reference_rmsnorm(x, gamma, hf=True)
    _bits(result, (x.float() * rstd[:, None]).bfloat16() * gamma)
    _bits(result, hf)
    assert native[0, 0].item() == 0.640625
    assert result[0, 0].item() == 0.64453125
    assert k31_latent_moe_provenance()["rmsnorm"] == "cuda_extension_bf16_cast_then_scale"

    gamma[0] = 32
    native, rstd = _C.rmsnorm_forward(x, gamma, RMS_NORM_EPS)
    result = cuda.rmsnorm(x, gamma, None)
    _bits(result, reference_rmsnorm(x, gamma, hf=True))
    assert native[1, 0].view(torch.int16).item() == 4
    assert result[1, 0].view(torch.int16).item() == 0


@pytest.mark.cuda_only
@hopper
def test_rmsnorm_bf16_product_vjp():
    from rl_engine import _C

    x, (gamma, _), _ = _inputs("norm_up", 7, trainable=True)
    x.requires_grad_()
    dy = torch.randn_like(x)
    unit = torch.ones_like(gamma)
    normalized, rstd = _C.rmsnorm_forward(x, unit, RMS_NORM_EPS)
    out = cuda.rmsnorm(x, gamma, None)
    dx, dg = torch.autograd.grad(out, (x, gamma), dy)
    _bits(out, normalized * gamma)
    _bits(dx, _C.rmsnorm_backward_dx(dy * gamma.detach(), x, unit, rstd))
    expected = torch.zeros_like(gamma, dtype=torch.float32)
    for row in (dy * normalized).float():
        expected = expected + row
    _bits(dg, expected.bfloat16())


@pytest.mark.cuda_only
@hopper
@pytest.mark.parametrize("name", OPERATORS)
def test_row_local_bits_across_batch_sizes_and_permutation(name):
    op, _ = OPERATORS[name]
    x, weights, dy = _inputs(name, 2048, trainable=False)

    def forward_backward(rows, grad):
        rows = rows.detach().requires_grad_()
        result = op(rows, *weights)
        (drows,) = torch.autograd.grad(result, rows, grad)
        return result, drows

    row = 9
    singleton_rows = slice(row, row + 1)
    singleton = forward_backward(x[singleton_rows], dy[singleton_rows])
    gen = torch.Generator(device="cuda").manual_seed(21)
    for tokens in (17, 64, 512, 2048):
        packed = forward_backward(x[:tokens], dy[:tokens])
        permutation = torch.randperm(tokens, device=x.device, generator=gen)
        reordered = forward_backward(x[permutation], dy[permutation])
        inverse = permutation.argsort()
        for one, original, permuted in zip(singleton, packed, reordered, strict=True):
            _bits(one, original[singleton_rows])
            _bits(original, permuted[inverse])


@pytest.mark.cuda_only
@hopper
@pytest.mark.parametrize("name", OPERATORS)
@pytest.mark.parametrize("key_width", (2, 3))
def test_reduced_parameter_bits_across_order_and_microbatches(name, key_width):
    op, _ = OPERATORS[name]
    x, weights, dy = _inputs(name, 5, trainable=True)
    keys = torch.tensor([[8, 2, 1], [0, 3, 1], [0, 0, 5], [8, 0, 1], [0, 2, 0]], device="cuda")
    keys = keys[:, :key_width]

    def reduce(chunk_indices):
        with canonical_backward_session() as session:
            outputs = [op(x[index], *weights, logical_keys=keys[index]) for index in chunk_indices]
            gradients = torch.autograd.grad(
                outputs, weights, [dy[index] for index in chunk_indices]
            )
            session.validate_complete()
        return gradients

    baseline = reduce([[0, 1, 2, 3, 4]])
    for chunks in ([[3, 1, 4, 0, 2]], [[2, 0], [3, 4, 1]], [[4], [3], [1], [2], [0]]):
        for original, variant in zip(baseline, reduce(chunks), strict=True):
            _bits(original, variant)


@pytest.mark.cuda_only
@hopper
def test_session_fresh_transposes_and_distinct_packed_slices():
    # BF16 would round (256 + 1) + 1 to 256 if each chunk reduced separately.
    kw = {"device": "cuda", "dtype": torch.bfloat16}
    packed = torch.zeros((2, HIDDEN_SIZE, LATENT_SIZE), requires_grad=True, **kw)
    x = torch.zeros((3, HIDDEN_SIZE), **kw)
    x[:, 0] = torch.tensor([256.0, 1.0, 1.0], **kw)
    dy = torch.zeros((3, LATENT_SIZE), **kw)
    dy[:, 0] = 1
    keys = torch.tensor([[0, 0], [0, 1], [0, 2]], device="cuda")
    with canonical_backward_session() as session:
        first = k31_latent_down_proj(x[:2], packed[0].t(), logical_keys=keys[:2])
        with pytest.raises(LatentMoEContractError, match="across chunks"):
            k31_latent_down_proj(x[:1], packed[0].t(), logical_keys=keys[:1])
        last = k31_latent_down_proj(x[2:], packed[0].t(), logical_keys=keys[2:])
        other = k31_latent_down_proj(x[1:], packed[1].t(), logical_keys=keys[1:])
        (dw,) = torch.autograd.grad((first, last, other), packed, (dy[:2], dy[2:], dy[1:]))
        session.validate_complete()
    assert dw[:, 0, 0].tolist() == [258.0, 2.0]
    assert dw.count_nonzero().item() == 2


@pytest.mark.cuda_only
@hopper
@pytest.mark.parametrize("name", ["down", "norm_up", "situ"])
def test_lazy_negative_views(name):
    if name == "situ":
        op = cuda.situ_glu
        x = torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16)
        weights = ()
        dy = torch.randn_like(x[:, :512])
    else:
        op, _ = OPERATORS[name]
        x, weights, dy = _inputs(name, 2, trainable=False)

    def run(inputs, grad):
        leaves = tuple(t.requires_grad_() for t in inputs)
        y = op(*leaves)
        return y, *torch.autograd.grad(y, leaves, grad)

    for pos in range(len(weights) + 2):
        args = tuple(
            torch._neg_view(t.detach()) if i == pos else t.detach()
            for i, t in enumerate((x, *weights, dy))
        )
        assert args[pos].is_neg()
        actual = run(args[:-1], args[-1])
        expected = run([t.detach().resolve_neg() for t in args[:-1]], args[-1].resolve_neg())
        for got, ref in zip(actual, expected, strict=True):
            _bits(got, ref)


@pytest.mark.cuda_only
@hopper
def test_rmsnorm_chunking_preserves_global_gamma_gradient(monkeypatch):
    from rl_engine import _C

    x, (gamma, _), _ = _inputs("norm_up", 5, trainable=True)
    x.requires_grad_()
    dy = torch.randn_like(x)

    def run():
        y = cuda.rmsnorm(x, gamma, None)
        return y, *torch.autograd.grad(y, (x, gamma), dy)

    baseline = run()
    launches = []

    def record(fn):
        def wrapper(rows, *args):
            launches.append(rows.shape[0])
            return fn(rows, *args)

        return wrapper

    monkeypatch.setattr(cuda, "_RMSNORM_MAX_ELEMENTS", 2 * LATENT_SIZE + 1)
    for symbol in ("rmsnorm_forward", "rmsnorm_backward_dx"):
        monkeypatch.setattr(_C, symbol, record(getattr(_C, symbol)))
    for got, ref in zip(run(), baseline, strict=True):
        _bits(got, ref)
    assert launches == [2, 2, 1, 2, 2, 1]


@pytest.mark.cuda_only
@hopper
def test_session_keys_fail_closed_and_padding():
    x, weights, dy = _inputs("down", 3, trainable=True)
    keys = torch.tensor([[0, 1], [-1, 0], [-1, 0]], device="cuda")
    with canonical_backward_session() as session:
        with pytest.raises(LatentMoEContractError, match="logical_keys are required"):
            k31_latent_down_proj(x, *weights)
        for invalid in (keys.float(), keys[:, :1], keys[:1]):
            with pytest.raises(LatentMoEContractError, match="logical_keys must be"):
                k31_latent_down_proj(x, *weights, logical_keys=invalid)
        with pytest.raises(LatentMoEContractError, match="within a chunk"):
            k31_latent_down_proj(x, *weights, logical_keys=keys[:1].expand(3, -1))
        y = k31_latent_down_proj(x, *weights, logical_keys=keys)
        with pytest.raises(LatentMoEContractError, match="across chunks"):
            k31_latent_down_proj(x[:1], *weights, logical_keys=keys[:1])
        (padded,) = torch.autograd.grad(y, weights, dy)
        session.validate_complete()
    y = k31_latent_down_proj(x[:1], *weights, logical_keys=keys[:1])
    (active,) = torch.autograd.grad(y, weights, dy[:1])
    _bits(padded, active)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=[pytest.mark.cuda_only, hopper])]
)
@pytest.mark.parametrize("first_term,expected", [(256.0, 2.0), (16777216.0, 1.0)])
@pytest.mark.parametrize("swap_slots", (False, True))
def test_gather_latent_backward_slot_order_fp32(device, first_term, expected, swap_slots):
    ids = torch.arange(16, device=device, dtype=torch.int32).view(1, 16)
    if swap_slots:
        ids = ids[:, [0, 2, 1, 3, *range(4, 16)]]
    weights = torch.ones((1, 16), device=device, dtype=torch.float32)
    dispatch = build_k31_expert_dispatch_map(ids, weights)
    y_lat = torch.zeros((1, LATENT_SIZE), device=device, dtype=torch.bfloat16, requires_grad=True)
    gathered = dispatch.gather_latent(y_lat)
    slot_vals = torch.tensor(
        [first_term, 1.0, -first_term, 1.0, *([0.0] * 12)], device=device, dtype=torch.bfloat16
    )
    dy_rows = slot_vals[dispatch.slot_indices.long()][:, None].expand(16, LATENT_SIZE).contiguous()
    (d_y_lat,) = torch.autograd.grad(gathered, y_lat, dy_rows)
    target = torch.full((1, LATENT_SIZE), expected, device=device, dtype=torch.bfloat16)
    _bits(d_y_lat, target)


@pytest.mark.cuda_only
@hopper
@pytest.mark.parametrize("name", ("down", "norm_up"))
def test_all_padding_and_mixed_empty_nonempty_session(name):
    op, _ = OPERATORS[name]
    x, weights, dy = _inputs(name, 3, trainable=True)
    pad_keys = torch.tensor([[-1, 0]], device="cuda")
    active_keys = torch.tensor([[7, 0], [7, 1]], device="cuda")

    # Standalone all-padding call must return exact zeros, never raise or include padded rows.
    y_pad = op(x[:1], *weights, logical_keys=pad_keys)
    pad_grads = torch.autograd.grad(y_pad, weights, dy[:1])
    for grad, weight in zip(pad_grads, weights, strict=True):
        _bits(grad, torch.zeros_like(weight))

    # Session containing only all-padding microbatches must return exact zeros and validate cleanly.
    with canonical_backward_session() as session:
        y0 = op(x[:1], *weights, logical_keys=pad_keys)
        y1 = op(x[1:2], *weights, logical_keys=pad_keys)
        only_pad_grads = torch.autograd.grad((y0, y1), weights, (dy[:1], dy[1:2]))
        session.validate_complete()
    for grad, weight in zip(only_pad_grads, weights, strict=True):
        _bits(grad, torch.zeros_like(weight))

    # Baseline non-empty gradient for active rows x[1:].
    y_ref = op(x[1:], *weights, logical_keys=active_keys)
    ref_grads = torch.autograd.grad(y_ref, weights, dy[1:])

    # Same parameter with one all-padding microbatch and one non-empty microbatch (both orders).
    for pad_first in (True, False):
        with canonical_backward_session() as session:
            if pad_first:
                outs = (
                    op(x[:1], *weights, logical_keys=pad_keys),
                    op(x[1:], *weights, logical_keys=active_keys),
                )
                douts = (dy[:1], dy[1:])
            else:
                outs = (
                    op(x[1:], *weights, logical_keys=active_keys),
                    op(x[:1], *weights, logical_keys=pad_keys),
                )
                douts = (dy[1:], dy[:1])
            mixed_grads = torch.autograd.grad(outs, weights, douts)
            session.validate_complete()
        for mixed, expected in zip(mixed_grads, ref_grads, strict=True):
            _bits(mixed, expected)


@pytest.mark.cuda_only
@hopper
@pytest.mark.parametrize("name", ("down", "norm_up"))
def test_logical_keys_without_session_retain_graph(name):
    op, _ = OPERATORS[name]
    x, weights, dy = _inputs(name, 3, trainable=True)
    keys = torch.tensor([[3, 2], [1, 0], [3, 1]], device="cuda")
    y = op(x, *weights, logical_keys=keys)
    first = torch.autograd.grad(y, weights, dy, retain_graph=True)
    second = torch.autograd.grad(y, weights, dy)
    for g1, g2 in zip(first, second, strict=True):
        assert g1 is not None and g2 is not None
        _bits(g1, g2)


@pytest.mark.cuda_only
@hopper
def test_shared_situ_pr931_witness_bits():
    # Exact witness points where PyTorch eager tanh/sigmoid/div or Triton FTZ diverges from PR #931.
    packed_fwd = torch.tensor([[10.4375, 15.0]], device="cuda", dtype=torch.bfloat16)
    out = cuda.situ_glu(packed_fwd)
    _bits(out, torch.tensor([[53.0]], device="cuda", dtype=torch.bfloat16))

    packed_bwd = torch.tensor(
        [[-9.9375, -27.125]], device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    dy = torch.tensor([[0.8515625]], device="cuda", dtype=torch.bfloat16)
    (dx,) = torch.autograd.grad(cuda.situ_glu(packed_bwd), packed_bwd, dy)
    _bits(
        dx[:, 1:],
        torch.tensor([[-5.9604644775390625e-05]], device="cuda", dtype=torch.bfloat16),
    )

    # Subnormal / non-FTZ witnesses matching PR #931 CUDA bit-for-bit.
    sub_fwd = torch.tensor([[2.0**-7, 2.0**-126]], device="cuda", dtype=torch.bfloat16)
    sub_out = cuda.situ_glu(sub_fwd)
    assert sub_out.view(torch.int16).item() == 0x0001

    gate_0002 = torch.tensor([0x0002], device="cuda", dtype=torch.int16).view(torch.bfloat16)
    one = torch.ones((1,), device="cuda", dtype=torch.bfloat16)
    sub_bwd = torch.stack((gate_0002, one), dim=-1).requires_grad_()
    (sub_dx,) = torch.autograd.grad(cuda.situ_glu(sub_bwd), sub_bwd, one.view(1, 1))
    assert sub_dx[0, 1].view(torch.int16).item() == 0x0001


@pytest.mark.cuda_only
@hopper
@pytest.mark.parametrize("layout", ["misaligned", "expanded", "negative"])
def test_gather_backward_irregular_layouts(layout):
    tokens = 3
    ids = torch.arange(16, device="cuda").flip(0).repeat(tokens, 1)
    plan = build_k31_expert_dispatch_map(ids, torch.ones_like(ids, dtype=torch.float32))
    x = torch.zeros((tokens, LATENT_SIZE), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    rows = plan.gather_latent(x)
    if layout == "misaligned":
        dy = torch.randn(rows.numel() + 1, device="cuda", dtype=x.dtype)[1:].view_as(rows)
    elif layout == "expanded":
        dy = x.new_full((), -0.0).expand_as(rows)
    else:
        dy = torch._neg_view(torch.randn_like(rows))
    (dx,) = torch.autograd.grad(rows, x, dy)
    ordered = dy[plan.output_slot.argsort()].view(tokens, 16, LATENT_SIZE)
    ref = ordered[:, 0].float()
    for slot in range(1, 16):
        ref = ref + ordered[:, slot].float()
    _bits(dx, ref.bfloat16())


@pytest.mark.cuda_only
@hopper
@pytest.mark.parametrize("broadcast", [False, True])
def test_gather_backward_memory(broadcast):
    tokens = 512
    ids = torch.arange(16, device="cuda").repeat(tokens, 1)
    plan = build_k31_expert_dispatch_map(ids, torch.ones_like(ids, dtype=torch.float32))
    x = torch.zeros((tokens, LATENT_SIZE), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    rows = plan.gather_latent(x)
    dy = x.new_ones(()).expand_as(rows) if broadcast else torch.randn_like(rows)
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    (dx,) = torch.autograd.grad(rows, x, dy)
    # Leave room for the inverse permutation and the allocator size classes.
    assert torch.cuda.max_memory_allocated() - baseline < 3 * dx.nbytes


def test_gather_latent_ep_backward_fail_closed_and_scatter_grad():
    ids = torch.arange(16, dtype=torch.int32).view(1, 16)
    weights = torch.ones((1, 16), dtype=torch.float32)
    ep2_map = build_k31_expert_dispatch_map(ids, weights, ep_size=2, ep_rank=0)
    y_lat = torch.ones((1, LATENT_SIZE), dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(LatentMoEContractError, match="requires ep_size=1"):
        ep2_map.gather_latent(y_lat)
    with torch.no_grad():
        assert ep2_map.gather_latent(y_lat).shape == (16, LATENT_SIZE)

    ep1_map = build_k31_expert_dispatch_map(ids, weights, ep_size=1, ep_rank=0)
    y_rows = torch.randn((16, LATENT_SIZE), dtype=torch.bfloat16, requires_grad=True)
    scattered = ep1_map.scatter_to_slots(y_rows, 1)
    dy = torch.randn_like(scattered)
    (d_y_rows,) = torch.autograd.grad(scattered, y_rows, dy)
    _bits(d_y_rows, dy.view(16, LATENT_SIZE).index_select(0, ep1_map.output_slot.long()))


@pytest.mark.cuda_only
@hopper
def test_session_duplicate_check_never_copies_keys_to_host(monkeypatch):
    x, weights, dy = _inputs("shared", 64, trainable=True)
    keys = torch.stack(
        (torch.zeros(64, device="cuda", dtype=torch.int64), torch.arange(64, device="cuda")),
        dim=-1,
    )
    orig_tolist = Tensor.tolist
    calls = 0

    def counting_tolist(self):
        nonlocal calls
        calls += 1
        return orig_tolist(self)

    monkeypatch.setattr(Tensor, "tolist", counting_tolist)
    with canonical_backward_session() as session:
        outputs = [
            k31_shared_experts_mlp(x[i : i + 1], *weights, logical_keys=keys[i : i + 1])
            for i in range(64)
        ]
        with pytest.raises(LatentMoEContractError, match="across chunks"):
            k31_shared_experts_mlp(x[:1], *weights, logical_keys=keys[:1])
        grads = torch.autograd.grad(outputs, weights, [dy[i : i + 1] for i in range(64)])
        session.validate_complete()
    assert all(grad is not None for grad in grads)
    assert calls == 0


@pytest.mark.cuda_only
@hopper
@pytest.mark.parametrize("ep_size", (1, 2))
def test_dispatch_cuda_graph(ep_size):
    rows = 2
    ids = torch.arange(16, device="cuda").repeat(rows, 1)
    if ep_size == 2:
        ids[1] += NUM_EXPERTS // 2
    weights = torch.ones_like(ids, dtype=torch.float32)
    token_ids = torch.tensor([90, 10], device="cuda")
    latent = torch.randn(rows, LATENT_SIZE, device="cuda", dtype=torch.bfloat16)
    kwargs = {"ep_size": ep_size, "expected_local_rows": rows * 16 // ep_size}

    def run():
        result = build_k31_expert_dispatch_map(ids, weights, global_token_ids=token_ids, **kwargs)
        order = regroup_k31_ep_received_rows(
            result.local_expert_ids.flip(0), result.global_slot_keys.flip(0), ep_size=ep_size
        )
        return (
            result,
            result.global_slot_keys.flip(0)[order],
            result.scatter_to_slots(result.gather_latent(latent), rows),
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result, keys, values = run()
    token_ids.copy_(torch.tensor([0, MAX_GLOBAL_TOKEN_ID], device="cuda"))
    if ep_size == 2:
        ids.copy_(ids.flip(0))
    weights.mul_(0.5)
    latent.mul_(2)
    graph.replay()
    expected, expected_keys, expected_values = run()
    _check_map(
        result, reference_dispatch_map(ids, weights, ep_size=ep_size, global_token_ids=token_ids)
    )
    _bits(keys, expected_keys)
    _bits(values, expected_values)
    _bits(result.global_slot_keys, expected.global_slot_keys)


@pytest.mark.cuda_only
@hopper
@pytest.mark.parametrize("name", OPERATORS)
def test_projection_cuda_graph_forward_and_backward(name):
    op, _ = OPERATORS[name]
    x, weights, dy = _inputs(name, 3, trainable=True)
    x.requires_grad_()

    def run():
        result = op(x, *weights)
        return result, *torch.autograd.grad(result, (x, *weights), dy)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        run()
        with torch.cuda.graph(graph, stream=stream):
            captured = run()
        with torch.no_grad():
            x.mul_(0.5)
            dy.mul_(2)
        graph.replay()
        for graph_value, eager_value in zip(captured, run(), strict=True):
            _bits(graph_value, eager_value)


@pytest.mark.cuda_only
@hopper
@pytest.mark.parametrize("name", OPERATORS)
@pytest.mark.parametrize("in_session", [False, True])
def test_keyed_cuda_graph_replays_different_active_rows(name, in_session):
    op, _ = OPERATORS[name]
    # Cross a GEMM K-tile boundary and change which chunks have active keys.
    tokens = 67
    x, weights, dy = _inputs(name, tokens, trainable=True)
    x.requires_grad_()
    ids = torch.arange(tokens, device=x.device)
    keys = torch.stack((ids % 3, -ids, ids % 2), dim=1)
    keys[:3] = -1

    def run():
        if not in_session:
            y = op(x, *weights, logical_keys=keys)
            return y, *torch.autograd.grad(y, (x, *weights), dy)
        with canonical_backward_session() as session:
            y = torch.cat(
                [op(x[s], *weights, logical_keys=keys[s]) for s in (slice(0, 3), slice(3, None))]
            )
            grads = torch.autograd.grad(y, (x, *weights), dy)
            session.validate_complete()
            return y, *grads

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        run()
        with torch.cuda.graph(graph, stream=stream):
            captured = run()
        rank = (ids * 17) % tokens
        for active in (tokens, 3, 0, 64):
            keys[:, 0].copy_(torch.where(rank < active, tokens - rank, -1))
            keys[rank >= active] = -1
            if active:
                keys[0, 0] = torch.iinfo(torch.int64).max
            graph.replay()
            for got, ref in zip(captured, run(), strict=True):
                _bits(got, ref)
    torch.cuda.current_stream().wait_stream(stream)
