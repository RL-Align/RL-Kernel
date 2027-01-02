# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Tests for MAGI-2 attention IO transforms (RFC #1114 row 12)."""

from __future__ import annotations

import pytest
import torch

from rl_engine.models.magi2.modality_positions_rope import (
    BranchPositionSpec,
    build_modality_positions_and_rope,
)
from rl_engine.reference.model_specific.magi2 import attention_io_transforms as ref

WS1_EW_BF16 = dict(atol=2.0e-2, rtol=1.6e-2)
WS1_EW_FP32 = dict(atol=1.0e-5, rtol=1.0e-5)
WS1_RED_BF16 = dict(atol=5.0e-2, rtol=2.0e-2)
WS1_RED_FP32 = dict(atol=1.0e-4, rtol=1.0e-4)


def _rms(t: torch.Tensor) -> float:
    return float(t.float().pow(2).mean().sqrt().item())


def _bits(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.bfloat16:
        return t.contiguous().view(torch.int16)
    if t.dtype == torch.float32:
        return t.contiguous().view(torch.int32)
    raise TypeError(t.dtype)


def _position_inputs(tokens: int, head_dim: int, *, seed: int = 7):
    specs = (
        BranchPositionSpec((1, 2, 2), 3, 2),
        BranchPositionSpec((1, 2, 2), 3, 2),
    )
    positions, rope = build_modality_positions_and_rope(specs, head_dim=head_dim)
    assert positions.total_tokens >= tokens
    return (
        positions.modality_mapping[:tokens].contiguous(),
        rope[:tokens].contiguous(),
    )


def _make_case(
    *,
    tokens: int = 13,
    hidden_size: int = 32,
    num_heads_q: int = 2,
    num_heads_kv: int = 2,
    head_dim: int = 16,
    seed: int = 123,
):
    gen = torch.Generator().manual_seed(seed)
    mapped, rope = _position_inputs(tokens, head_dim)
    q_size = num_heads_q * head_dim
    kv_size = num_heads_kv * head_dim
    hidden = torch.randn((tokens, hidden_size), generator=gen).to(torch.bfloat16)
    attn_out = torch.randn((tokens, num_heads_q, head_dim), generator=gen).to(torch.bfloat16)
    pre_norm = torch.randn((3, hidden_size), generator=gen) * 0.1
    linear_g = (
        torch.randn((3, num_heads_q, hidden_size), generator=gen) * (hidden_size**-0.5)
    ).to(torch.bfloat16)
    linear_qkv = (
        torch.randn((3, q_size + 2 * kv_size, hidden_size), generator=gen) * (hidden_size**-0.5)
    ).to(torch.bfloat16)
    q_norm = torch.randn((3, head_dim), generator=gen) * 0.1
    k_norm = torch.randn((3, head_dim), generator=gen) * 0.1
    linear_proj = (torch.randn((3, hidden_size, q_size), generator=gen) * (q_size**-0.5)).to(
        torch.bfloat16
    )
    return {
        "mapped": mapped,
        "rope": rope,
        "hidden": hidden,
        "attn_out": attn_out,
        "pre_norm": pre_norm,
        "linear_g": linear_g,
        "linear_qkv": linear_qkv,
        "q_norm": q_norm,
        "k_norm": k_norm,
        "linear_proj": linear_proj,
        "num_heads_q": num_heads_q,
        "num_heads_kv": num_heads_kv,
        "head_dim": head_dim,
    }


def _call(func, case):
    return func(
        case["hidden"],
        case["mapped"],
        case["rope"],
        case["attn_out"],
        case["pre_norm"],
        case["linear_g"],
        case["linear_qkv"],
        case["q_norm"],
        case["k_norm"],
        case["linear_proj"],
        num_heads_q=case["num_heads_q"],
        num_heads_kv=case["num_heads_kv"],
        head_dim=case["head_dim"],
    )


def test_forward_matches_fp32_reference_and_dtypes() -> None:
    case = _make_case()
    reference = _call(ref.attention_io_transforms_reference_fp32, case)
    candidate = _call(ref.attention_io_transforms_torch, case)
    assert reference.q.dtype == torch.float32
    assert candidate.q.dtype == torch.bfloat16
    assert candidate.k.dtype == torch.bfloat16
    assert candidate.v.dtype == torch.bfloat16
    assert candidate.g_logits.dtype == torch.bfloat16
    assert candidate.output.dtype == torch.bfloat16
    assert candidate.q.shape == (13, 2, 16)
    assert candidate.v.shape == (13, 2, 16)
    assert candidate.output.shape == (13, 32)
    for name in ("q", "k", "v", "g_logits", "output"):
        got = getattr(candidate, name).float()
        want = getattr(reference, name).float()
        torch.testing.assert_close(got, want, **WS1_RED_BF16)
    # Flat and 3-D attn_out inputs produce the same result bitwise.
    flat = ref.attention_io_transforms_torch(
        case["hidden"],
        case["mapped"],
        case["rope"],
        case["attn_out"].reshape(13, -1),
        case["pre_norm"],
        case["linear_g"],
        case["linear_qkv"],
        case["q_norm"],
        case["k_norm"],
        case["linear_proj"],
        num_heads_q=2,
        num_heads_kv=2,
        head_dim=16,
    )
    assert torch.equal(_bits(flat.output), _bits(candidate.output))


def test_combined_matches_separate_input_and_output_transforms() -> None:
    case = _make_case(seed=19)
    combined = _call(ref.attention_io_transforms_torch, case)
    inputs = ref.attention_input_transforms_torch(
        case["hidden"],
        case["mapped"],
        case["rope"],
        case["pre_norm"],
        case["linear_g"],
        case["linear_qkv"],
        case["q_norm"],
        case["k_norm"],
        num_heads_q=2,
        num_heads_kv=2,
        head_dim=16,
    )
    output = ref.attention_output_transform_torch(
        case["attn_out"],
        inputs.g_logits,
        case["mapped"],
        case["linear_proj"],
        num_heads_q=2,
        head_dim=16,
    )
    for got, want in (
        (combined.q, inputs.q),
        (combined.k, inputs.k),
        (combined.v, inputs.v),
        (combined.g_logits, inputs.g_logits),
        (combined.output, output),
    ):
        assert torch.equal(_bits(got), _bits(want))


def test_time_tag_maps_to_text_modality() -> None:
    case = _make_case(seed=23)
    time_mapped = case["mapped"].clone()
    time_mapped[time_mapped == 2] = 3
    case_time = dict(case, mapped=time_mapped)
    base = _call(ref.attention_io_transforms_torch, case)
    remapped = _call(ref.attention_io_transforms_torch, case_time)
    for name in ("q", "k", "v", "g_logits", "output"):
        assert torch.equal(_bits(getattr(base, name)), _bits(getattr(remapped, name)))


def test_backward_matches_fp32_reference() -> None:
    case = _make_case(seed=31)
    gen_t = torch.Generator().manual_seed(32)
    grads = {
        "output": torch.randn((13, 32), generator=gen_t).to(torch.bfloat16),
        "q": torch.randn((13, 2, 16), generator=gen_t).to(torch.bfloat16),
        "k": torch.randn((13, 2, 16), generator=gen_t).to(torch.bfloat16),
        "v": torch.randn((13, 2, 16), generator=gen_t).to(torch.bfloat16),
        "g_logits": torch.randn((13, 2), generator=gen_t).to(torch.bfloat16),
    }
    # Candidate leaves.
    cand = {}
    for name in (
        "hidden",
        "pre_norm",
        "linear_g",
        "linear_qkv",
        "q_norm",
        "k_norm",
        "linear_proj",
        "attn_out",
        "rope",
    ):
        cand[name] = case[name].detach().clone().requires_grad_(True)
    out = _call(ref.attention_io_transforms_torch, {**case, **cand})
    loss = (
        (out.output.float() * grads["output"].float()).sum()
        + (out.q.float() * grads["q"].float()).sum()
        + (out.k.float() * grads["k"].float()).sum()
        + (out.v.float() * grads["v"].float()).sum()
        + (out.g_logits.float() * grads["g_logits"].float()).sum()
    )
    loss.backward()

    # FP32 reference leaves from the same quantized values and upstream grads.
    ref_case = {}
    for name in (
        "hidden",
        "pre_norm",
        "linear_g",
        "linear_qkv",
        "q_norm",
        "k_norm",
        "linear_proj",
        "attn_out",
        "rope",
    ):
        ref_case[name] = case[name].detach().float().requires_grad_(True)
    ref_out = _call(ref.attention_io_transforms_reference_fp32, {**case, **ref_case})
    ref_loss = (
        (ref_out.output * grads["output"].float()).sum()
        + (ref_out.q * grads["q"].float()).sum()
        + (ref_out.k * grads["k"].float()).sum()
        + (ref_out.v * grads["v"].float()).sum()
        + (ref_out.g_logits * grads["g_logits"].float()).sum()
    )
    ref_loss.backward()

    # Inputs whose upstream stream is BF16.
    for name in ("hidden", "attn_out"):
        got = cand[name].grad.float()
        want = ref_case[name].grad.float()
        torch.testing.assert_close(got, want, **WS1_RED_BF16)
    # Rope is FP32 inside the graph; gradient sums over Q/K heads.
    torch.testing.assert_close(cand["rope"].grad, ref_case["rope"].grad, **WS1_RED_BF16)
    # Parameter gradients: compare after normalizing by the reference RMS.
    for name in (
        "pre_norm",
        "linear_g",
        "linear_qkv",
        "q_norm",
        "k_norm",
        "linear_proj",
    ):
        got = cand[name].grad.float()
        want = ref_case[name].grad
        scale = _rms(want)
        assert scale > 0.0
        torch.testing.assert_close(got / scale, want / scale, **WS1_RED_BF16)


def test_packed_row_permutation_restores_canonical_outputs_and_grads() -> None:
    case = _make_case(seed=41)
    mapped = case["mapped"]
    permute_mapping = torch.argsort(mapped, stable=True)
    inverse = torch.empty_like(permute_mapping)
    inverse.scatter_(0, permute_mapping, torch.arange(permute_mapping.numel()))
    # Permute token-aligned inputs into modality-grouped order.
    permuted_case = dict(case)
    for name in ("hidden", "attn_out", "rope"):
        permuted_case[name] = case[name].index_select(0, permute_mapping)
    permuted_case["mapped"] = mapped.index_select(0, permute_mapping)
    gen_t = torch.Generator().manual_seed(42)
    grads = {
        "output": torch.randn((13, 32), generator=gen_t).to(torch.bfloat16),
        "q": torch.randn((13, 2, 16), generator=gen_t).to(torch.bfloat16),
        "k": torch.randn((13, 2, 16), generator=gen_t).to(torch.bfloat16),
        "v": torch.randn((13, 2, 16), generator=gen_t).to(torch.bfloat16),
        "g_logits": torch.randn((13, 2), generator=gen_t).to(torch.bfloat16),
    }

    def run(c, upstream):
        leaves = {}
        for name in (
            "hidden",
            "pre_norm",
            "linear_g",
            "linear_qkv",
            "q_norm",
            "k_norm",
            "linear_proj",
            "attn_out",
            "rope",
        ):
            leaves[name] = c[name].detach().clone().requires_grad_(True)
        out = _call(ref.attention_io_transforms_torch, {**c, **leaves})
        loss = (
            (out.output.float() * upstream["output"].float()).sum()
            + (out.q.float() * upstream["q"].float()).sum()
            + (out.k.float() * upstream["k"].float()).sum()
            + (out.v.float() * upstream["v"].float()).sum()
            + (out.g_logits.float() * upstream["g_logits"].float()).sum()
        )
        loss.backward()
        return out, leaves

    permuted_grads = {name: grad.index_select(0, permute_mapping) for name, grad in grads.items()}
    canonical_out, canonical_leaves = run(case, grads)
    permuted_out, permuted_leaves = run(permuted_case, permuted_grads)
    # Per-row outputs and input gradients restore bit-for-bit.
    for name in ("output", "q", "k", "v", "g_logits"):
        got = getattr(permuted_out, name).index_select(0, inverse)
        want = getattr(canonical_out, name)
        assert torch.equal(_bits(got), _bits(want)), name
    for name in ("hidden", "attn_out", "rope"):
        got = permuted_leaves[name].grad.index_select(0, inverse)
        want = canonical_leaves[name].grad
        assert torch.equal(_bits(got), _bits(want)), name
    # Modality weight gradients reduce in the same within-modality row order.
    for name in (
        "pre_norm",
        "linear_g",
        "linear_qkv",
        "q_norm",
        "k_norm",
        "linear_proj",
    ):
        assert torch.equal(
            _bits(permuted_leaves[name].grad), _bits(canonical_leaves[name].grad)
        ), name


def test_negative_controls_for_rope_and_modality_mapping() -> None:
    case = _make_case(seed=51)
    reference = _call(ref.attention_io_transforms_torch, case)
    # Swapping the sin/cos halves of the row-07 rope input must change Q/K.
    half = case["rope"].shape[1] // 2
    swapped_rope = torch.cat([case["rope"][:, half:], case["rope"][:, :half]], dim=1)
    bad_rope = _call(ref.attention_io_transforms_torch, {**case, "rope": swapped_rope})
    with pytest.raises(AssertionError):
        torch.testing.assert_close(bad_rope.q.float(), reference.q.float(), **WS1_RED_BF16)
    assert torch.equal(_bits(bad_rope.v), _bits(reference.v))
    # Ignoring modality tags (all video weights) must change per-token output.
    all_video = torch.zeros_like(case["mapped"])
    bad_mod = _call(ref.attention_io_transforms_torch, {**case, "mapped": all_video})
    with pytest.raises(AssertionError):
        torch.testing.assert_close(bad_mod.output.float(), reference.output.float(), **WS1_RED_BF16)
    # A missing weight+1 norm bias changes the output.
    bad_norm = _call(
        ref.attention_io_transforms_torch,
        {**case, "pre_norm": case["pre_norm"] - 1.0},
    )
    with pytest.raises(AssertionError):
        torch.testing.assert_close(
            bad_norm.output.float(), reference.output.float(), **WS1_RED_BF16
        )


def test_validation_rejects_bad_shapes_dtypes_and_tags() -> None:
    case = _make_case(seed=61)
    with pytest.raises(ref.AttentionIOTransformsError):
        ref.attention_io_transforms_torch(
            case["hidden"].float(),
            case["mapped"],
            case["rope"],
            case["attn_out"],
            case["pre_norm"],
            case["linear_g"],
            case["linear_qkv"],
            case["q_norm"],
            case["k_norm"],
            case["linear_proj"],
            num_heads_q=2,
            num_heads_kv=2,
            head_dim=16,
        )
    bad_tags = case["mapped"].clone()
    bad_tags[0] = 5
    with pytest.raises(ref.AttentionIOTransformsError, match="modality tags"):
        ref.attention_io_transforms_torch(
            case["hidden"],
            bad_tags,
            case["rope"],
            case["attn_out"],
            case["pre_norm"],
            case["linear_g"],
            case["linear_qkv"],
            case["q_norm"],
            case["k_norm"],
            case["linear_proj"],
            num_heads_q=2,
            num_heads_kv=2,
            head_dim=16,
        )
    with pytest.raises(ref.AttentionIOTransformsError, match="rope"):
        ref.attention_io_transforms_torch(
            case["hidden"],
            case["mapped"],
            case["rope"].to(torch.bfloat16),
            case["attn_out"],
            case["pre_norm"],
            case["linear_g"],
            case["linear_qkv"],
            case["q_norm"],
            case["k_norm"],
            case["linear_proj"],
            num_heads_q=2,
            num_heads_kv=2,
            head_dim=16,
        )
    with pytest.raises(ref.AttentionIOTransformsError, match="output dim"):
        ref.attention_input_transforms_torch(
            case["hidden"],
            case["mapped"],
            case["rope"],
            case["pre_norm"],
            case["linear_g"][:, :1].contiguous(),
            case["linear_qkv"],
            case["q_norm"],
            case["k_norm"],
            num_heads_q=2,
            num_heads_kv=2,
            head_dim=16,
        )


def test_strict_profile_declares_attention_io_transforms_operator() -> None:
    from rl_engine.models.magi2.strict_backend_profile import (
        MAGI2_CUDA_STRICT_PROFILE,
        MAGI2_ROCM_STRICT_PROFILE,
    )

    for profile, expected_backend in (
        (MAGI2_CUDA_STRICT_PROFILE, "cuda.magi2.attention_io_transforms"),
        (MAGI2_ROCM_STRICT_PROFILE, "rocm.magi2.attention_io_transforms"),
    ):
        assert profile.approved_backends["attention_io_transforms"] == (expected_backend,)
        assert profile.approved_dtypes_for("attention_io_transforms") == (
            "bfloat16",
            "float32",
        )


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")


def test_cuda_backend_forward_backward_and_readback(monkeypatch: pytest.MonkeyPatch) -> None:
    _require_cuda()
    from rl_engine.backends.cuda.model_specific.magi2 import attention_io_transforms as cuda_mod
    from rl_engine.ops.autograd.backward_runtime import (
        reset_backward_runtime,
        snapshot_backward_runtime,
    )

    reset_backward_runtime()
    gen = torch.Generator(device="cuda").manual_seed(71)
    tokens = 17
    hidden_size = 3072
    num_heads_q = 24
    num_heads_kv = 24
    head_dim = 128
    q_size = num_heads_q * head_dim
    kv_size = num_heads_kv * head_dim
    mapped, rope = _position_inputs(tokens, head_dim)
    mapped = mapped.cuda()
    rope = rope.cuda()
    hidden = torch.randn((tokens, hidden_size), generator=gen, device="cuda", dtype=torch.bfloat16)
    attn_out = torch.randn(
        (tokens, num_heads_q, head_dim), generator=gen, device="cuda", dtype=torch.bfloat16
    )
    pre_norm = (
        torch.randn((3, hidden_size), generator=gen, device="cuda", dtype=torch.float32) * 0.1
    )
    linear_g = (
        torch.randn(
            (3, num_heads_q, hidden_size), generator=gen, device="cuda", dtype=torch.float32
        )
        * (hidden_size**-0.5)
    ).to(torch.bfloat16)
    linear_qkv = (
        torch.randn(
            (3, q_size + 2 * kv_size, hidden_size),
            generator=gen,
            device="cuda",
            dtype=torch.float32,
        )
        * (hidden_size**-0.5)
    ).to(torch.bfloat16)
    q_norm = torch.randn((3, head_dim), generator=gen, device="cuda") * 0.1
    k_norm = torch.randn((3, head_dim), generator=gen, device="cuda") * 0.1
    linear_proj = (
        torch.randn((3, hidden_size, q_size), generator=gen, device="cuda", dtype=torch.float32)
        * (q_size**-0.5)
    ).to(torch.bfloat16)

    leaves = {
        k: v.detach().clone().requires_grad_(True)
        for k, v in dict(
            hidden=hidden,
            attn_out=attn_out,
            pre_norm=pre_norm,
            linear_g=linear_g,
            linear_qkv=linear_qkv,
            q_norm=q_norm,
            k_norm=k_norm,
            linear_proj=linear_proj,
        ).items()
    }
    out = cuda_mod.magi2_attention_io_transforms(
        leaves["hidden"],
        mapped,
        rope,
        leaves["attn_out"],
        leaves["pre_norm"],
        leaves["linear_g"],
        leaves["linear_qkv"],
        leaves["q_norm"],
        leaves["k_norm"],
        leaves["linear_proj"],
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_dim=head_dim,
    )
    ref_out = ref.attention_io_transforms_reference_fp32(
        hidden,
        mapped,
        rope,
        attn_out,
        pre_norm,
        linear_g,
        linear_qkv,
        q_norm,
        k_norm,
        linear_proj,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        head_dim=head_dim,
    )
    for name in ("q", "k", "v", "g_logits", "output"):
        torch.testing.assert_close(
            getattr(out, name).float(), getattr(ref_out, name).float(), **WS1_RED_BF16
        )
    upstream = {
        "output": torch.randn((tokens, hidden_size), generator=gen, device="cuda").to(
            torch.bfloat16
        ),
        "q": torch.randn((tokens, num_heads_q, head_dim), generator=gen, device="cuda").to(
            torch.bfloat16
        ),
        "k": torch.randn((tokens, num_heads_kv, head_dim), generator=gen, device="cuda").to(
            torch.bfloat16
        ),
        "v": torch.randn((tokens, num_heads_kv, head_dim), generator=gen, device="cuda").to(
            torch.bfloat16
        ),
        "g_logits": torch.randn((tokens, num_heads_q), generator=gen, device="cuda").to(
            torch.bfloat16
        ),
    }
    loss = (
        (out.output.float() * upstream["output"].float()).sum()
        + (out.q.float() * upstream["q"].float()).sum()
        + (out.k.float() * upstream["k"].float()).sum()
        + (out.v.float() * upstream["v"].float()).sum()
        + (out.g_logits.float() * upstream["g_logits"].float()).sum()
    )
    loss.backward()
    for name in ("hidden", "attn_out"):
        assert leaves[name].grad is not None
        assert torch.isfinite(leaves[name].grad.float()).all()
    events = snapshot_backward_runtime()
    assert "attention_io_transforms" in events
    assert events["attention_io_transforms"]["execution_count"] > 0


def test_cuda_backend_backward_matches_fp32_reference() -> None:
    _require_cuda()
    from rl_engine.backends.cuda.model_specific.magi2 import (
        attention_io_transforms as cuda_mod,
    )

    case = _make_case(seed=81)
    names = (
        "hidden",
        "pre_norm",
        "linear_g",
        "linear_qkv",
        "q_norm",
        "k_norm",
        "linear_proj",
        "attn_out",
        "rope",
    )
    case_cuda = dict(case)
    for name in ("hidden", "attn_out", "rope", "mapped"):
        case_cuda[name] = case[name].cuda()
    for name in (
        "pre_norm",
        "linear_g",
        "linear_qkv",
        "q_norm",
        "k_norm",
        "linear_proj",
    ):
        case_cuda[name] = case[name].cuda()
    gen_t = torch.Generator(device="cuda").manual_seed(82)
    grads = {
        "output": torch.randn((13, 32), generator=gen_t, device="cuda", dtype=torch.bfloat16),
        "q": torch.randn((13, 2, 16), generator=gen_t, device="cuda", dtype=torch.bfloat16),
        "k": torch.randn((13, 2, 16), generator=gen_t, device="cuda", dtype=torch.bfloat16),
        "v": torch.randn((13, 2, 16), generator=gen_t, device="cuda", dtype=torch.bfloat16),
        "g_logits": torch.randn((13, 2), generator=gen_t, device="cuda", dtype=torch.bfloat16),
    }
    cand = {name: case_cuda[name].detach().clone().requires_grad_(True) for name in names}
    out = cuda_mod.magi2_attention_io_transforms(
        cand["hidden"],
        case_cuda["mapped"],
        cand["rope"],
        cand["attn_out"],
        cand["pre_norm"],
        cand["linear_g"],
        cand["linear_qkv"],
        cand["q_norm"],
        cand["k_norm"],
        cand["linear_proj"],
        num_heads_q=2,
        num_heads_kv=2,
        head_dim=16,
    )
    loss = sum((getattr(out, name).float() * grads[name].float()).sum() for name in grads)
    loss.backward()

    ref_leaf = {name: case_cuda[name].detach().float().requires_grad_(True) for name in names}
    ref_out = ref.attention_io_transforms_reference_fp32(
        ref_leaf["hidden"],
        case_cuda["mapped"],
        ref_leaf["rope"],
        ref_leaf["attn_out"],
        ref_leaf["pre_norm"],
        ref_leaf["linear_g"],
        ref_leaf["linear_qkv"],
        ref_leaf["q_norm"],
        ref_leaf["k_norm"],
        ref_leaf["linear_proj"],
        num_heads_q=2,
        num_heads_kv=2,
        head_dim=16,
    )
    ref_loss = sum((getattr(ref_out, name).float() * grads[name].float()).sum() for name in grads)
    ref_loss.backward()
    for name in ("hidden", "attn_out", "rope"):
        torch.testing.assert_close(
            cand[name].grad.float(), ref_leaf[name].grad.float(), **WS1_RED_BF16
        )
    for name in (
        "pre_norm",
        "linear_g",
        "linear_qkv",
        "q_norm",
        "k_norm",
        "linear_proj",
    ):
        got = cand[name].grad.float()
        want = ref_leaf[name].grad.float()
        scale = _rms(want)
        assert scale > 0.0
        torch.testing.assert_close(got / scale, want / scale, **WS1_RED_BF16)
