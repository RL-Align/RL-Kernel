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

    # Multi-shard manifest verification by (target, shard) catches earlier-shard tampering
    # and rejects ambiguous flat target-only verification.
    t_name = "model.layers.0.self_attn.q_a_proj"
    ad_s0 = Hy41LoraAdapter(3072, 512, rank=16, alpha=32.0, seed=201, zero_b=False)
    ad_s1 = Hy41LoraAdapter(3072, 512, rank=16, alpha=32.0, seed=202, zero_b=False)
    ms_manifest = AdapterManifest(
        frozen_base_digest=base_digest,
        version=1,
        entries=(
            ad_s0.to_manifest_entry(
                target=t_name, layer=0, frozen_base_digest=base_digest, shard="tp0/2", version=1
            ),
            ad_s1.to_manifest_entry(
                target=t_name, layer=0, frozen_base_digest=base_digest, shard="tp1/2", version=1
            ),
        ),
    )
    ms_manifest.verify_adapters({(t_name, "tp0/2"): ad_s0, (t_name, "tp1/2"): ad_s1})
    with pytest.raises(UnmergedLoraError, match="multiple shards"):
        ms_manifest.verify_adapters({t_name: ad_s1})
    with pytest.raises(UnmergedLoraError, match="missing target adapters"):
        ms_manifest.verify_adapters({(t_name, "tp1/2"): ad_s1})
    with torch.no_grad():
        ad_s0.lora_b[0, 0] += 1.0
    with pytest.raises(UnmergedLoraError, match="checksum mismatch"):
        ms_manifest.verify_adapters({(t_name, "tp0/2"): ad_s0, (t_name, "tp1/2"): ad_s1})

    # Live dtype cast (e.g. ad.float()) or NaN weights MUST fail closed in both
    # to_manifest_entry() and verify_adapters() (never silently stamp dtype='bf16')!
    ad_fp32 = Hy41LoraAdapter(64, 32, rank=4, alpha=8.0, seed=301, zero_b=False)
    ad_fp32.float()
    with pytest.raises(TypeError, match="must be bfloat16"):
        ad_fp32.to_manifest_entry(target=t_name, layer=0, frozen_base_digest=base_digest, version=1)
    ad_valid = Hy41LoraAdapter(64, 32, rank=4, alpha=8.0, seed=302, zero_b=False)
    m_single = AdapterManifest(
        frozen_base_digest=base_digest,
        version=1,
        entries=(
            ad_valid.to_manifest_entry(
                target=t_name, layer=0, frozen_base_digest=base_digest, version=1
            ),
        ),
    )
    ad_valid.float()
    with pytest.raises(TypeError, match="must be bfloat16"):
        m_single.verify_adapters({t_name: ad_valid})
    ad_nan = Hy41LoraAdapter(64, 32, rank=4, alpha=8.0, seed=303, zero_b=False)
    with torch.no_grad():
        ad_nan.lora_b[0, 0] = float("nan")
    with pytest.raises(UnmergedLoraError, match="non-finite"):
        ad_nan.to_manifest_entry(target=t_name, layer=0, frozen_base_digest=base_digest, version=1)
    with pytest.raises(UnmergedLoraError, match="non-finite"):
        m_single.verify_adapters({t_name: ad_nan})


def test_hy41_unmerged_lora_sm90_helpers_do_not_touch_c_ext_cpu(monkeypatch):
    """_det_base_fwd / _det_base_dinput must not eagerly dereference _C under cublaslt_nosplitk."""
    from rl_engine.models.hy41_flash import lora as lora_mod

    monkeypatch.setattr(lora_mod, "_C", None)
    monkeypatch.setattr(
        lora_mod, "det_gemm_linear", lambda x, w: (x.float() @ w.float().t()).bfloat16()
    )
    monkeypatch.setattr(
        lora_mod,
        "det_gemm_linear_input_gradient",
        lambda dy, w: (dy.float() @ w.float()).bfloat16(),
    )
    x = torch.randn(4, 16, dtype=torch.bfloat16)
    w = torch.randn(8, 16, dtype=torch.bfloat16)
    y = lora_mod._det_base_fwd(x, w, use_sm90=True)
    dx = lora_mod._det_base_dinput(y, w, use_sm90=True)
    assert y.shape == (4, 8) and dx.shape == (4, 16)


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

    # 1. Zero-B identity: zero lora_b MUST preserve base output bit-for-bit against
    #    the independent unadapted base linear computation (not a self-comparison).
    from rl_engine.models.hy41_flash.lora import _det_base_fwd, _sm90_det_gemm_ready

    ad_zero = Hy41LoraAdapter(n_in, n_out, rank, alpha=32.0, device="cuda", seed=7, zero_b=True)
    y_zero_bf = hy41_unmerged_lora_linear(
        x, ad_zero.lora_a, ad_zero.lora_b, alpha=ad_zero.alpha, base_weight=w_base
    )
    y_base_independent = _det_base_fwd(x, w_base, _sm90_det_gemm_ready(x.device))
    _assert_bytes(y_zero_bf, y_base_independent)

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
    # verify BOTH forward AND backward x.grad preserve the unadapted slice's contribution!
    x_part = x.detach().clone().requires_grad_(True)
    y_partial = hy41_unmerged_lora_packed_slices(x_part, w_packed, widths, (ad0, None))
    _assert_bytes(y_partial[:, : widths[0]], y_split0)
    g_part = torch.randn_like(y_partial) * 0.5
    (y_partial * g_part).sum().backward()
    assert x_part.grad is not None
    x_part_ref = x.detach().double().requires_grad_(True)
    y_p0_ref = hy41_unmerged_lora_reference_fp64(
        x_part_ref,
        ad0.lora_a.detach(),
        ad0.lora_b.detach(),
        alpha=ad0.alpha,
        base_weight=w_packed[: widths[0]].detach(),
    )
    y_p1_ref = torch.nn.functional.linear(x_part_ref, w_packed[widths[0] :].detach().double())
    y_part_ref = torch.cat([y_p0_ref, y_p1_ref], dim=-1)
    (y_part_ref * g_part.double()).sum().backward()
    torch.testing.assert_close(x_part.grad.double(), x_part_ref.grad, atol=6e-2, rtol=3e-2)
    # Negative control: dropping slice 1's x.grad contribution must fail decisively.
    x_only0 = x.detach().double().requires_grad_(True)
    y_only0 = hy41_unmerged_lora_reference_fp64(
        x_only0,
        ad0.lora_a.detach(),
        ad0.lora_b.detach(),
        alpha=ad0.alpha,
        base_weight=w_packed[: widths[0]].detach(),
    )
    (y_only0 * g_part[:, : widths[0]].double()).sum().backward()
    with pytest.raises(AssertionError):
        torch.testing.assert_close(x_part.grad.double(), x_only0.grad, atol=6e-2, rtol=3e-2)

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

    # Zero-B + residual single-round verification against FP64 (no double BF16 base rounding!).
    ad_zero_up = Hy41LoraAdapter(1536, 3072, 16, 32.0, device="cuda", seed=24, zero_b=True)
    y_zero_res = hy41_unmerged_lora_linear(
        x_lat,
        ad_zero_up.lora_a,
        ad_zero_up.lora_b,
        alpha=ad_zero_up.alpha,
        base_weight=w_up,
        residual=shared_out,
        out_dtype=torch.bfloat16,
    )
    y_zero_res_ref = (
        torch.nn.functional.linear(x_lat.double(), w_up.double()) + shared_out.double()
    ).to(torch.bfloat16)
    exact_match_rate = float((_bits(y_zero_res) == _bits(y_zero_res_ref)).float().mean().item())
    assert exact_match_rate > 0.995, f"expected single-round parity >99.5%, got {exact_match_rate}"

    # 3. Precomputed FP32 base_out + residual forward & backward (d_base_out, d_res, dX, dA, dB).
    # Construct base_f32 in FP64 so the fixture is completely independent of host TF32 flags.
    base_f32 = (
        torch.nn.functional.linear(x_lat.double(), w_up.double())
        .float()
        .detach()
        .requires_grad_(True)
    )
    res_req = shared_out.detach().clone().requires_grad_(True)
    x_bo = x_lat.detach().clone().requires_grad_(True)
    a_bo = ad_up.lora_a.detach().clone().requires_grad_(True)
    b_bo = ad_up.lora_b.detach().clone().requires_grad_(True)
    y_bo = hy41_unmerged_lora_linear(
        x_bo,
        a_bo,
        b_bo,
        alpha=ad_up.alpha,
        base_out=base_f32,
        residual=res_req,
        out_dtype=torch.bfloat16,
    )
    g_bo = torch.randn_like(y_bo) * 0.5
    (y_bo * g_bo).sum().backward()
    assert base_f32.grad.dtype == torch.float32
    assert res_req.grad.dtype == shared_out.dtype

    base_ref = base_f32.detach().double().requires_grad_(True)
    res_ref = shared_out.detach().double().requires_grad_(True)
    x_bor = x_lat.detach().double().requires_grad_(True)
    a_bor = ad_up.lora_a.detach().double().requires_grad_(True)
    b_bor = ad_up.lora_b.detach().double().requires_grad_(True)
    y_bor = hy41_unmerged_lora_reference_fp64(
        x_bor, a_bor, b_bor, alpha=ad_up.alpha, base_out=base_ref, residual=res_ref
    )
    (y_bor * g_bo.double()).sum().backward()
    torch.testing.assert_close(y_bo.double(), y_bor, atol=4e-2, rtol=2e-2)
    torch.testing.assert_close(base_f32.grad.double(), base_ref.grad, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(res_req.grad.double(), res_ref.grad, atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(x_bo.grad.double(), x_bor.grad, atol=6e-2, rtol=3e-2)
    torch.testing.assert_close(a_bo.grad.double(), a_bor.grad, atol=6e-2, rtol=3e-2)
    torch.testing.assert_close(b_bo.grad.double(), b_bor.grad, atol=6e-2, rtol=3e-2)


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


@_requires_cuda_triton()
def test_hy41_unmerged_lora_launcher_and_unadapted_packed_slice_guards():
    """Verify Triton launchers and unadapted packed slices validate device/dtype/shape."""
    from rl_engine.backends.shared.triton.hy41_flash.unmerged_lora import (
        lora_epilogue_add,
        lora_ieee_matmul,
    )

    x_cpu = torch.randn(4, 32, dtype=torch.bfloat16)
    w_cpu = torch.randn(16, 32, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="CUDA"):
        lora_ieee_matmul(x_cpu, w_cpu, b_t=True)
    with pytest.raises(ValueError, match="2-D"):
        lora_ieee_matmul(x_cpu.cuda().unsqueeze(0), w_cpu.cuda(), b_t=True)
    with pytest.raises(ValueError, match="CUDA"):
        lora_epilogue_add(x_cpu, x_cpu.float(), scale=1.0)
    with pytest.raises(ValueError, match="shape"):
        lora_epilogue_add(x_cpu.cuda(), torch.zeros(2, 32, device="cuda"), scale=1.0)

    # All-None unadapted packed slices MUST still enforce CUDA, dtype, and shape checks.
    with pytest.raises(ValueError, match="CUDA"):
        hy41_unmerged_lora_packed_slices(x_cpu, w_cpu, (8, 8), (None, None))
    x_gpu = x_cpu.cuda()
    w_gpu = w_cpu.cuda()
    with pytest.raises(TypeError, match="bfloat16"):
        hy41_unmerged_lora_packed_slices(x_gpu.float(), w_gpu, (8, 8), (None, None))
    with pytest.raises(UnmergedLoraError, match="packed_base_weight must have shape"):
        hy41_unmerged_lora_packed_slices(x_gpu, w_gpu[:, :16].contiguous(), (8, 8), (None, None))
    with pytest.raises(ValueError, match="expected"):
        hy41_unmerged_lora_packed_slices(x_gpu, w_cpu, (8, 8), (None, None))

    if torch.cuda.device_count() >= 2:
        with pytest.raises(ValueError, match="same CUDA device"):
            lora_ieee_matmul(x_gpu, w_cpu.to("cuda:1"), b_t=True)
        with pytest.raises(ValueError, match="must be on"):
            lora_epilogue_add(x_gpu, x_cpu.float().to("cuda:1"), scale=1.0)
        with pytest.raises(ValueError, match="expected"):
            hy41_unmerged_lora_packed_slices(x_gpu, w_cpu.to("cuda:1"), (8, 8), (None, None))


@_requires_cuda_triton()
def test_hy41_unmerged_lora_fp32_output_non_bf16_grad_out_parity():
    """FP32-output bwd preserves non-BF16-representable FP32 grad_out on adapted & base paths."""
    torch.manual_seed(1910)
    t_size, n_in, rank = 32, 512, 16
    w0_out, w1_out = 256, 256
    widths = (w0_out, w1_out)
    x = torch.randn(t_size, n_in, device="cuda", dtype=torch.bfloat16)
    w_packed = (
        torch.randn(sum(widths), n_in, device="cuda", dtype=torch.float32) / math.sqrt(n_in)
    ).to(torch.bfloat16)
    ad0 = Hy41LoraAdapter(n_in, w0_out, rank, alpha=32.0, device="cuda", seed=41, zero_b=False)

    # Non-BF16-representable FP32 upstream gradients (1.0009765625 truncates to 1.0 in BF16!).
    g_const = torch.full((t_size, w0_out), 1.0009765625, device="cuda", dtype=torch.float32)
    assert float(g_const.bfloat16().float()[0, 0].item()) == 1.0

    # 1. Adapted standalone path under out_dtype=torch.float32 vs FP64 reference.
    w0 = w_packed[:w0_out].contiguous()
    x1 = x.detach().clone().requires_grad_(True)
    a1 = ad0.lora_a.detach().clone().requires_grad_(True)
    b1 = ad0.lora_b.detach().clone().requires_grad_(True)
    y1 = hy41_unmerged_lora_linear(
        x1, a1, b1, alpha=ad0.alpha, base_weight=w0, out_dtype=torch.float32
    )
    assert y1.dtype == torch.float32
    (y1 * g_const).sum().backward()

    x_ref = x.detach().double().requires_grad_(True)
    a_ref = ad0.lora_a.detach().double().requires_grad_(True)
    b_ref = ad0.lora_b.detach().double().requires_grad_(True)
    y_ref = hy41_unmerged_lora_reference_fp64(
        x_ref, a_ref, b_ref, alpha=ad0.alpha, base_weight=w0.detach()
    )
    (y_ref * g_const.double()).sum().backward()

    # Exact FP32 accumulation before single BF16 cast matches FP64 cast to BF16 closely!
    dx_ref_bf16 = x_ref.grad.to(torch.bfloat16).double()
    dx_rel_l2 = float(
        (x1.grad.double() - x_ref.grad).norm().item() / max(x_ref.grad.norm().item(), 1e-12)
    )
    assert dx_rel_l2 < 2.5e-3, f"adapted FP32 grad_out dx rel_l2={dx_rel_l2:.3e}"
    torch.testing.assert_close(x1.grad.double(), dx_ref_bf16, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(a1.grad.double(), a_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(b1.grad.double(), b_ref.grad, atol=2e-2, rtol=2e-2)

    # 2. Packed slices (slice 0 adapted, slice 1 unadapted frozen base) under out_dtype=float32
    #    with fine non-BF16-representable FP32 upstream grad (base=0.0, fine=1.0009765625 - 1.0).
    #    Using a purely sub-BF16 perturbation on top of 1.0 magnifies any BF16 grad truncation!
    g_packed = torch.full((t_size, sum(widths)), 1.0009765625, device="cuda", dtype=torch.float32)
    # Subtract exact 1.0 on half the columns with opposite sign so BF16 truncation (1.0 - 1.0 = 0)
    # would wipe out the true signal while FP32 accumulation preserves it!
    g_packed[:, 1::2] = -1.0
    x_p = x.detach().clone().requires_grad_(True)
    y_p = hy41_unmerged_lora_packed_slices(
        x_p, w_packed, widths, (ad0, None), out_dtype=torch.float32
    )
    assert y_p.dtype == torch.float32
    (y_p * g_packed).sum().backward()

    x_pr = x.detach().double().requires_grad_(True)
    y_p0r = hy41_unmerged_lora_reference_fp64(
        x_pr,
        ad0.lora_a.detach(),
        ad0.lora_b.detach(),
        alpha=ad0.alpha,
        base_weight=w_packed[:w0_out].detach(),
    )
    y_p1r = torch.nn.functional.linear(x_pr, w_packed[w0_out:].detach().double())
    (torch.cat([y_p0r, y_p1r], dim=-1) * g_packed.double()).sum().backward()

    dx_p_rel = float(
        (x_p.grad.double() - x_pr.grad).norm().item() / max(x_pr.grad.norm().item(), 1e-12)
    )
    assert dx_p_rel < 2.5e-3, f"packed FP32 grad_out dx rel_l2={dx_p_rel:.3e}"
    # Verify specifically the unadapted-only slice with non-BF16 FP32 grad_out preserves precision!
    x_u = x.detach().clone().requires_grad_(True)
    y_u = hy41_unmerged_lora_packed_slices(
        x_u, w_packed, widths, (None, None), out_dtype=torch.float32
    )
    (y_u * g_packed).sum().backward()
    x_ur = x.detach().double().requires_grad_(True)
    (
        torch.nn.functional.linear(x_ur, w_packed.detach().double()) * g_packed.double()
    ).sum().backward()
    dx_u_rel = float(
        (x_u.grad.double() - x_ur.grad).norm().item() / max(x_ur.grad.norm().item(), 1e-12)
    )
    assert dx_u_rel < 2.5e-3, f"unadapted FP32 grad_out dx rel_l2={dx_u_rel:.3e}"

    # Cancellation probe: duplicate weight rows inside one projection with +1.0009765625 and -1.0
    # upstream grads. Truncating grad_out to BF16 turns +1.0009765625 into +1.0 and cancels the
    # entire frozen-base gradient to 0.0, whereas FP32 accumulation preserves the sub-BF16 residual!
    w_pair = torch.cat([w0, w0], dim=0).contiguous()
    g_cancel = torch.cat(
        [
            torch.full((t_size, w0_out), 1.0009765625, device="cuda", dtype=torch.float32),
            torch.full((t_size, w0_out), -1.0, device="cuda", dtype=torch.float32),
        ],
        dim=-1,
    )
    # (a) Unadapted slice path (_Hy41FrozenBaseLinearFn)
    x_c = x.detach().clone().requires_grad_(True)
    y_c = hy41_unmerged_lora_packed_slices(
        x_c, w_pair, (2 * w0_out,), (None,), out_dtype=torch.float32
    )
    (y_c * g_cancel).sum().backward()
    x_cr = x.detach().double().requires_grad_(True)
    (torch.nn.functional.linear(x_cr, w_pair.double()) * g_cancel.double()).sum().backward()
    assert float(x_cr.grad.abs().max().item()) > 1e-3
    assert float(x_c.grad.abs().max().item()) > 1e-3  # would be 0.0 if grad_out truncated to BF16!
    torch.testing.assert_close(x_c.grad.double(), x_cr.grad, atol=2e-4, rtol=2e-2)

    # (b) Adapted path (_Hy41UnmergedLoraLinearFn) with zero-B adapter isolates dx_base in FP32!
    ad_pair_zero = Hy41LoraAdapter(
        n_in, 2 * w0_out, rank, alpha=32.0, device="cuda", seed=42, zero_b=True
    )
    x_ca = x.detach().clone().requires_grad_(True)
    y_ca = hy41_unmerged_lora_linear(
        x_ca,
        ad_pair_zero.lora_a,
        ad_pair_zero.lora_b,
        alpha=ad_pair_zero.alpha,
        base_weight=w_pair,
        out_dtype=torch.float32,
    )
    (y_ca * g_cancel).sum().backward()
    assert float(x_ca.grad.abs().max().item()) > 1e-3
    torch.testing.assert_close(x_ca.grad.double(), x_cr.grad, atol=2e-4, rtol=2e-2)
