# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for Hy4.1-flash Unmerged LoRA arithmetic & AdapterManifest (RFC #1408 item 19)."""

from __future__ import annotations

import math

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from rl_engine.backends.shared.triton.hy41_flash.unmerged_lora import (
    _TRITON_AVAILABLE,
    IEEE_MATMUL_KERNEL_ID,
)
from rl_engine.models.hy41_flash.lora import (
    CANONICAL_ORIENTATION,
    AdapterEntry,
    AdapterManifest,
    Hy41LoraAdapter,
    UnmergedLoraError,
    hy41_unmerged_lora_linear,
    hy41_unmerged_lora_packed_slices,
    hy41_unmerged_lora_reference_fp64,
    tensor_sha256,
    validate_hy41_target_name,
)
from rl_engine.ops.autograd.backward_runtime import (
    reset_backward_runtime,
    snapshot_backward_runtime,
)


def _requires_cuda_triton():
    return pytest.mark.skipif(
        not (torch.cuda.is_available() and _TRITON_AVAILABLE),
        reason="requires CUDA + Triton",
    )


def _bits(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.uint16)
    if t.dtype == torch.float32:
        return t.contiguous().view(torch.int32)
    return t.contiguous()


def _assert_bytes(a: torch.Tensor, b: torch.Tensor) -> None:
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(_bits(a), _bits(b))


def test_adapter_manifest_schema_and_fail_closed_cpu():
    # Supported release targets across attention, dense, shared, latent, and routed experts.
    valid_targets = [
        ("model.layers.0.self_attn.q_a_proj", 0, 3072, 1024),
        ("model.layers.0.self_attn.kv_a_proj_with_mqa", 0, 3072, 576),
        ("model.layers.0.self_attn.linear_gate", 0, 3072, 8192),
        ("model.layers.0.mlp.gate_proj", 0, 3072, 13824),
        ("model.layers.1.mlp.shared_experts.down_proj", 1, 1536, 3072),
        ("model.layers.1.mlp.routed_expert_down_proj", 1, 3072, 1536),
        ("model.layers.1.mlp.routed_expert_up_proj", 1, 1536, 3072),
        ("model.layers.1.mlp.experts.7.gate_proj", 1, 1536, 1536),
    ]
    base_digest = "a" * 64
    adapters = {}
    entries = []
    for idx, (target, layer, n_in, n_out) in enumerate(valid_targets):
        validate_hy41_target_name(target)
        ad = Hy41LoraAdapter(n_in, n_out, rank=16, alpha=32.0, seed=100 + idx, zero_b=False)
        adapters[target] = ad
        entries.append(
            ad.to_manifest_entry(
                target=target, layer=layer, frozen_base_digest=base_digest, version=1
            )
        )

    manifest = AdapterManifest(frozen_base_digest=base_digest, version=1, entries=tuple(entries))
    assert len(manifest.digest()) == 64
    manifest.verify_adapters(adapters)

    # Negative controls: forbidden/frozen targets & Transformers aliases.
    for bad_target in (
        "model.lm_head",
        "model.embed_tokens",
        "model.layers.1.mlp.gate",
        "model.layers.1.engram_layer.value_proj",
        "model.layers.1.attn_hc.fn",
        "model.layers.0.self_attn.compressed_indexer.wq",
        "model.layers.0.self_attn.gate_proj",
        "model.layers.1.mlp.pre_expert_proj",
        "model.layers.1.unknown_proj",
    ):
        with pytest.raises(UnmergedLoraError):
            validate_hy41_target_name(bad_target)

    # Negative control: silent merge forbidden in manifest.
    with pytest.raises(UnmergedLoraError, match="unmerged must be True"):
        AdapterEntry(
            frozen_base_digest=base_digest,
            target="model.layers.0.self_attn.q_a_proj",
            layer=0,
            shard="tp0/1",
            shape=(1024, 3072),
            dtype="bf16",
            rank=16,
            alpha=32.0,
            orientation=CANONICAL_ORIENTATION,
            unmerged=False,
            checksum=entries[0].checksum,
            version=1,
        )

    # Negative control: checksum mismatch caught after mutating adapter tensor.
    with torch.no_grad():
        adapters["model.layers.0.self_attn.q_a_proj"].lora_b[0, 0] += 1.0
    with pytest.raises(UnmergedLoraError, match="checksum mismatch"):
        manifest.verify_adapters(adapters)

    # Negative control: missing target caught.
    del adapters["model.layers.0.self_attn.q_a_proj"]
    with pytest.raises(UnmergedLoraError, match="missing target"):
        manifest.verify_adapters(adapters)

    # Negative control: transposed LoRA factors rejected.
    a_t = torch.zeros(3072, 16, dtype=torch.bfloat16)
    b_ok = torch.zeros(1024, 16, dtype=torch.bfloat16)
    with pytest.raises(UnmergedLoraError, match="transposed"):
        Hy41LoraAdapter(3072, 1024, rank=16, alpha=32.0, lora_a=a_t, lora_b=b_ok)


@_requires_cuda_triton()
@pytest.mark.parametrize(
    "shape_name,n_in,n_out,rank",
    [
        ("attn_q_a", 3072, 1024, 16),
        ("latent_down", 3072, 1536, 16),
        ("latent_up", 1536, 3072, 16),
        ("shared_down", 1536, 3072, 32),
    ],
)
def test_hy41_unmerged_lora_fwd_bwd_vs_fp64_and_frozen_base(shape_name, n_in, n_out, rank):
    torch.manual_seed(1901)
    t_size = 64
    x = torch.randn(t_size, n_in, device="cuda", dtype=torch.bfloat16)
    w_base = (torch.randn(n_out, n_in, device="cuda", dtype=torch.float32) / math.sqrt(n_in)).to(
        torch.bfloat16
    )
    base_digest_before = tensor_sha256(w_base)

    # 1. Zero-B identity: zero lora_b MUST preserve base output bit-for-bit.
    ad_zero = Hy41LoraAdapter(n_in, n_out, rank, alpha=32.0, device="cuda", seed=7, zero_b=True)
    y_zero_bf = hy41_unmerged_lora_linear(
        x, ad_zero.lora_a, ad_zero.lora_b, alpha=ad_zero.alpha, base_weight=w_base
    )
    # Compare with deterministic base output (zero A also gives 0 delta).
    y_base_only = hy41_unmerged_lora_linear(
        x, torch.zeros_like(ad_zero.lora_a), ad_zero.lora_b, alpha=ad_zero.alpha, base_weight=w_base
    )
    _assert_bytes(y_zero_bf, y_base_only)

    # 2. Nonzero A/B forward + backward vs FP64 golden, with O(1) grad RMS & negative controls.
    ad = Hy41LoraAdapter(n_in, n_out, rank, alpha=32.0, device="cuda", seed=19, zero_b=False)
    x_req = x.detach().clone().requires_grad_(True)
    a_req = ad.lora_a.detach().clone().requires_grad_(True)
    b_req = ad.lora_b.detach().clone().requires_grad_(True)

    reset_backward_runtime()
    y_bf = hy41_unmerged_lora_linear(
        x_req, a_req, b_req, alpha=ad.alpha, base_weight=w_base, out_dtype=torch.bfloat16
    )
    # Nonzero A/B must strictly change output vs zero-B baseline.
    assert not torch.equal(_bits(y_bf), _bits(y_zero_bf))

    # Scale upstream grad so dX, dA, dB all have O(1) RMS.
    g_out = torch.randn(t_size, n_out, device="cuda", dtype=torch.bfloat16) * 0.5
    (y_bf * g_out).sum().backward()
    events = snapshot_backward_runtime()
    assert "hy41_unmerged_lora" in events
    assert IEEE_MATMUL_KERNEL_ID in events["hy41_unmerged_lora"]["kernel_id"]

    # Frozen base weight bytes MUST be completely untouched.
    assert tensor_sha256(w_base) == base_digest_before

    # Independent FP64 golden forward + backward.
    x_ref = x.detach().double().requires_grad_(True)
    a_ref = ad.lora_a.detach().double().requires_grad_(True)
    b_ref = ad.lora_b.detach().double().requires_grad_(True)
    y_ref = hy41_unmerged_lora_reference_fp64(
        x_ref, a_ref, b_ref, alpha=ad.alpha, base_weight=w_base.detach()
    )
    (y_ref * g_out.double()).sum().backward()

    torch.testing.assert_close(y_bf.double(), y_ref, atol=4e-2, rtol=2e-2)
    for name, got, ref in (
        ("dx", x_req.grad.double(), x_ref.grad),
        ("da", a_req.grad.double(), a_ref.grad),
        ("db", b_req.grad.double(), b_ref.grad),
    ):
        rms = float(ref.pow(2).mean().sqrt().item())
        assert rms >= 0.25, f"{shape_name} {name} RMS too small: {rms:.4f}"
        torch.testing.assert_close(got, ref, atol=6e-2, rtol=3e-2)
        for bad in (torch.zeros_like(got), -got):
            with pytest.raises(AssertionError):
                torch.testing.assert_close(bad, ref, atol=6e-2, rtol=3e-2)


@_requires_cuda_triton()
def test_hy41_unmerged_lora_packed_slices_and_residual_single_round():
    """Packed qkv_a / gate_up execution matches split execution bit-for-bit; residual folds once."""
    torch.manual_seed(1902)
    t_size, n_in = 48, 3072
    # 1. Fused qkv_a_proj = [q_a_proj (1024) | kv_a_proj_with_mqa (576)]
    widths = (1024, 576)
    x = torch.randn(t_size, n_in, device="cuda", dtype=torch.bfloat16)
    w_packed = (
        torch.randn(sum(widths), n_in, device="cuda", dtype=torch.float32) / math.sqrt(n_in)
    ).to(torch.bfloat16)
    ad0 = Hy41LoraAdapter(n_in, widths[0], 16, 32.0, device="cuda", seed=21, zero_b=False)
    ad1 = Hy41LoraAdapter(n_in, widths[1], 16, 32.0, device="cuda", seed=22, zero_b=False)

    y_packed = hy41_unmerged_lora_packed_slices(x, w_packed, widths, (ad0, ad1))
    y_split0 = hy41_unmerged_lora_linear(
        x, ad0.lora_a, ad0.lora_b, alpha=ad0.alpha, base_weight=w_packed[: widths[0]].contiguous()
    )
    y_split1 = hy41_unmerged_lora_linear(
        x, ad1.lora_a, ad1.lora_b, alpha=ad1.alpha, base_weight=w_packed[widths[0] :].contiguous()
    )
    _assert_bytes(y_packed, torch.cat([y_split0, y_split1], dim=-1))

    # Partial adapted packed projection (slice 0 adapted, slice 1 unadapted):
    y_partial = hy41_unmerged_lora_packed_slices(x, w_packed, widths, (ad0, None))
    _assert_bytes(y_partial[:, : widths[0]], y_split0)

    # 2. Latent up-projection with shared-expert residual folded into single BF16 round:
    x_lat = torch.randn(t_size, 1536, device="cuda", dtype=torch.bfloat16)
    w_up = (torch.randn(3072, 1536, device="cuda", dtype=torch.float32) / math.sqrt(1536)).to(
        torch.bfloat16
    )
    shared_out = torch.randn(t_size, 3072, device="cuda", dtype=torch.bfloat16) * 0.5
    ad_up = Hy41LoraAdapter(1536, 3072, 16, 32.0, device="cuda", seed=23, zero_b=False)
    y_bf = hy41_unmerged_lora_linear(
        x_lat,
        ad_up.lora_a,
        ad_up.lora_b,
        alpha=ad_up.alpha,
        base_weight=w_up,
        residual=shared_out,
        out_dtype=torch.bfloat16,
    )
    y_f32 = hy41_unmerged_lora_linear(
        x_lat,
        ad_up.lora_a,
        ad_up.lora_b,
        alpha=ad_up.alpha,
        base_weight=w_up,
        residual=shared_out,
        out_dtype=torch.float32,
    )
    _assert_bytes(y_bf, y_f32.to(torch.bfloat16))


@_requires_cuda_triton()
def test_hy41_unmerged_lora_batch_invariance_checkpointing_and_negative_controls():
    """Verify 0-bit batch/permutation/checkpointing invariance and fail-closed merge refusal."""
    torch.manual_seed(1903)
    t_size, n_in, n_out, rank = 73, 1536, 1536, 16
    x = torch.randn(t_size, n_in, device="cuda", dtype=torch.bfloat16)
    w_base = (torch.randn(n_out, n_in, device="cuda", dtype=torch.float32) / math.sqrt(n_in)).to(
        torch.bfloat16
    )
    ad = Hy41LoraAdapter(n_in, n_out, rank, alpha=32.0, device="cuda", seed=31, zero_b=False)
    g_out = torch.randn(t_size, n_out, device="cuda", dtype=torch.bfloat16)

    # Batch & permutation invariance (forward + dX).
    x_full = x.detach().clone().requires_grad_(True)
    y_full = hy41_unmerged_lora_linear(
        x_full, ad.lora_a, ad.lora_b, alpha=ad.alpha, base_weight=w_base
    )
    (y_full * g_out).sum().backward()

    for idx in (0, 31, 32, 72):
        x_one = x[idx : idx + 1].detach().clone().requires_grad_(True)
        y_one = hy41_unmerged_lora_linear(
            x_one, ad.lora_a, ad.lora_b, alpha=ad.alpha, base_weight=w_base
        )
        (y_one * g_out[idx : idx + 1]).sum().backward()
        _assert_bytes(y_full[idx : idx + 1], y_one)
        _assert_bytes(x_full.grad[idx : idx + 1], x_one.grad)

    perm = torch.randperm(t_size, device="cuda")
    x_perm = x[perm].detach().clone().requires_grad_(True)
    y_perm = hy41_unmerged_lora_linear(
        x_perm, ad.lora_a, ad.lora_b, alpha=ad.alpha, base_weight=w_base
    )
    (y_perm * g_out[perm]).sum().backward()
    _assert_bytes(y_full[perm], y_perm)
    _assert_bytes(x_full.grad[perm], x_perm.grad)

    # Gradient checkpointing ON vs OFF: bitwise identical forward and all 3 gradients (dX, dA, dB).
    x_no = x.detach().clone().requires_grad_(True)
    a_no = ad.lora_a.detach().clone().requires_grad_(True)
    b_no = ad.lora_b.detach().clone().requires_grad_(True)
    y_no = hy41_unmerged_lora_linear(x_no, a_no, b_no, alpha=ad.alpha, base_weight=w_base)
    (y_no * g_out).sum().backward()

    x_ck = x.detach().clone().requires_grad_(True)
    a_ck = ad.lora_a.detach().clone().requires_grad_(True)
    b_ck = ad.lora_b.detach().clone().requires_grad_(True)

    def _ckpt_block(inp, la, lb):
        return hy41_unmerged_lora_linear(inp, la, lb, alpha=ad.alpha, base_weight=w_base)

    y_ck = checkpoint(_ckpt_block, x_ck, a_ck, b_ck, use_reentrant=False)
    (y_ck * g_out).sum().backward()

    _assert_bytes(y_no, y_ck)
    _assert_bytes(x_no.grad, x_ck.grad)
    _assert_bytes(a_no.grad, a_ck.grad)
    _assert_bytes(b_no.grad, b_ck.grad)

    # Negative controls: silent merge refused, trainable base_weight refused, transposed refused.
    with pytest.raises(UnmergedLoraError, match="merge=True"):
        hy41_unmerged_lora_linear(
            x, ad.lora_a, ad.lora_b, alpha=ad.alpha, base_weight=w_base, merge=True
        )
    with pytest.raises(UnmergedLoraError, match="must not require grad"):
        hy41_unmerged_lora_linear(
            x,
            ad.lora_a,
            ad.lora_b,
            alpha=ad.alpha,
            base_weight=w_base.detach().clone().requires_grad_(True),
        )
    with pytest.raises(UnmergedLoraError, match="transposed"):
        hy41_unmerged_lora_linear(
            x, ad.lora_a.t().contiguous(), ad.lora_b, alpha=ad.alpha, base_weight=w_base
        )

    # Empty batch T=0 succeeds cleanly and emits zero backward telemetry.
    reset_backward_runtime()
    x_empty = torch.empty(0, n_in, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y_empty = hy41_unmerged_lora_linear(
        x_empty, ad.lora_a, ad.lora_b, alpha=ad.alpha, base_weight=w_base
    )
    assert y_empty.shape == (0, n_out)
    y_empty.sum().backward()
    assert x_empty.grad.shape == (0, n_in)
    assert snapshot_backward_runtime() == {}

    # Host gridDim.y guard in lora_ieee_matmul fails closed before launch.
    from rl_engine.backends.shared.triton.hy41_flash.unmerged_lora import lora_ieee_matmul

    a_ov = torch.empty((0, 0), device="cuda", dtype=torch.float32)
    b_ov = torch.empty((0, 65536 * 64), device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="gridDim.y"):
        lora_ieee_matmul(a_ov, b_ov)


@_requires_cuda_triton()
def test_hy41_lora_epilogue_add_int64_offset_beyond_int32_max():
    """Verify LoRA epilogue add beyond 2^31 elements (skipped on <24 GiB free VRAM)."""
    free_bytes, _ = torch.cuda.mem_get_info()
    if free_bytes < 24 * 1024**3:
        pytest.skip("requires >= 24 GiB free VRAM for >2^31-element regression test")
    from rl_engine.backends.shared.triton.hy41_flash.unmerged_lora import lora_epilogue_add

    n_big = (1 << 31) + 4096
    base = torch.full((n_big,), 1.0, device="cuda", dtype=torch.bfloat16)
    delta = torch.full((n_big,), 0.25, device="cuda", dtype=torch.float32)
    out = lora_epilogue_add(base, delta, scale=2.0, out_dtype=torch.bfloat16)
    assert float(out[0].item()) == 1.5 and float(out[1 << 31].item()) == 1.5
    assert float(out[-1].item()) == 1.5
    del base, delta, out
    torch.cuda.empty_cache()
