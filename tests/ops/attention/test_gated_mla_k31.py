# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.gated_mla import GatedMLAProjectionContract
from rl_engine.ops.attention.gated_mla import (
    gated_mla_output_gate_proj,
    gated_mla_provenance,
    gated_mla_qkv_proj,
)
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.reference.attention.gated_mla import (
    fp32_reference_mode,
    gated_mla_output_gate_proj_fp32,
    gated_mla_output_gate_proj_fp64,
    gated_mla_qkv_proj_fp32,
    gated_mla_qkv_proj_fp64,
)

FULL = GatedMLAProjectionContract.kimi_k31()
REDUCED = GatedMLAProjectionContract(
    hidden_size=96,
    num_attention_heads=3,
    q_lora_rank=64,
    kv_lora_rank=48,
    qk_nope_head_dim=24,
    qk_rope_head_dim=16,
    v_head_dim=32,
)
_PROFILE = load_contract()
_NO_HOPPER = (
    torch.version.hip is not None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (9, 0)
)
hopper = pytest.mark.skipif(_NO_HOPPER, reason="requires NVIDIA Hopper SM90")


def _inputs(c, tokens, device, *, train_weights=False, seed=92414):
    rng = torch.Generator(device=device).manual_seed(seed)

    def rand(shape, fan_in=1):
        return (torch.randn(shape, generator=rng, device=device) / fan_in**0.5).bfloat16()

    x = rand((tokens, c.hidden_size)).requires_grad_()
    latent = rand((tokens, c.num_attention_heads, c.kv_lora_rank)).requires_grad_()
    weights = [
        (rand(shape, shape[1]) if len(shape) == 2 else 1 + rand(shape) / 16).requires_grad_(
            train_weights
        )
        for shape in c.weight_shapes().values()
    ]
    upstream = (
        rand((tokens, c.q_lora_rank)),
        rand((tokens, c.num_attention_heads, c.compressed_dim)),
        rand((tokens, c.compressed_dim)),
        rand((tokens, c.hidden_size)),
    )
    return x, latent, weights, upstream


def _evaluate(qkv_op, output_op, x, latent, weights, c, **kwargs):
    qkv = qkv_op(x, *weights[:6], contract=c, **kwargs)
    y = output_op(x, latent, *weights[5:], contract=c, **kwargs)
    return (*qkv, y)


def _raw_equal(actual, expected):
    assert actual.dtype == expected.dtype
    bits = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[actual.dtype]
    actual_bits = actual.contiguous().view(bits)
    expected_bits = expected.contiguous().view(bits)
    assert actual_bits.shape == expected_bits.shape
    differences = (actual_bits != expected_bits).count_nonzero().item()
    assert differences == 0, f"{differences} raw-bit differences"


def _reference_run(qkv_op, output_op, dtype, x, latent, weights, upstream, c):
    inputs = tuple(tensor.detach().to(dtype).requires_grad_() for tensor in (x, latent, *weights))
    x_ref, latent_ref, *weights_ref = inputs
    outputs = _evaluate(qkv_op, output_op, x_ref, latent_ref, weights_ref, c)
    grads = torch.autograd.grad(outputs, inputs, tuple(grad.to(dtype) for grad in upstream))
    return tuple(tensor.detach() for tensor in (*outputs, *grads))


@hopper
@pytest.mark.parametrize("c, tokens", [(REDUCED, 17), (FULL, 1), (FULL, 64)])
@pytest.mark.parametrize("latent_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("train_weights", [False, True])
def test_grad_enabled_vs_no_grad_forward_bits(c, tokens, latent_dtype, train_weights):
    x, latent, weights, _ = _inputs(c, tokens, "cuda", train_weights=train_weights)
    if latent_dtype == torch.float32:
        latent = (latent.detach().float() + 2**-9).requires_grad_()
    args = (gated_mla_qkv_proj, gated_mla_output_gate_proj, x, latent, weights, c)
    with torch.enable_grad():
        train = _evaluate(*args)
    with torch.no_grad():
        rollout = _evaluate(*args)
    for a, b in zip(train, rollout, strict=True):
        assert a.requires_grad and not b.requires_grad
        _raw_equal(a, b)


@hopper
def test_fp32_latent_rounds_before_value_projection():
    x, latent, weights, upstream = _inputs(REDUCED, 17, "cuda", train_weights=True)
    source = latent.detach().float() + 2**-9
    # Midpoints that round to the even neighbor in opposite directions.
    source[0, 0, :2] = source.new_tensor([1 + 2**-8, 1 + 3 * 2**-8])
    original = source.clone()
    rounded = source.bfloat16()
    _raw_equal(rounded[0, 0, :2], rounded.new_tensor([1, 1 + 2**-6]))

    def run(rows):
        rows.requires_grad_()
        y = gated_mla_output_gate_proj(x, rows, *weights[5:], contract=REDUCED)
        grads = torch.autograd.grad(y, (rows, x, *weights[5:]), upstream[-1])
        return y, *grads

    actual = run(source)
    expected = run(rounded)
    _raw_equal(source, original)
    for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
        # Only the cotangent of the FP32 input is widened.
        _raw_equal(a, b.float() if i == 1 else b)


def test_pinned_contract_and_duck_typed_config():
    cfg = asdict(FULL)
    del cfg["cast_profile"]
    assert GatedMLAProjectionContract.from_text_config(cfg) == FULL
    assert GatedMLAProjectionContract.from_text_config(SimpleNamespace(**cfg)) == FULL
    assert GatedMLAProjectionContract.from_config({"text_config": cfg}) == FULL
    assert GatedMLAProjectionContract.from_config(SimpleNamespace(text_config=cfg)) == FULL
    assert GatedMLAProjectionContract.from_config(SimpleNamespace(**cfg)) == FULL
    assert GatedMLAProjectionContract.from_config(cfg) == FULL
    assert FULL.attention_scale == 192**-0.5
    assert FULL.weight_shapes() == {
        "q_a_proj": (1536, 7168),
        "q_a_layernorm": (1536,),
        "q_b_proj": (18432, 1536),
        "kv_a_proj_with_mqa": (576, 7168),
        "kv_a_layernorm": (512,),
        "kv_b_proj": (24576, 512),
        "g_proj": (12288, 7168),
        "o_proj": (7168, 12288),
    }
    assert gated_mla_provenance()["split_k"] is False


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"mla_use_nope": False}, "mla_use_nope"),
        ({"mla_use_output_gate": False}, "mla_use_output_gate"),
        ({"cast_profile": "unknown"}, "cast profile"),
        ({"q_lora_rank": 0}, "q_lora_rank"),
        ({"num_attention_heads": True}, "num_attention_heads"),
        ({"rms_norm_eps": float("nan")}, "rms_norm_eps"),
    ],
)
def test_contract_rejects_invalid_config(kwargs, match):
    with pytest.raises(ValueError, match=match):
        GatedMLAProjectionContract.from_config({"text_config": {**asdict(FULL), **kwargs}})


def test_strict_input_guards_on_cpu():
    x, latent, weights, _ = _inputs(REDUCED, 3, "cpu")
    with pytest.raises(ValueError, match="q_b_proj"):
        gated_mla_qkv_proj(x, *weights[:2], weights[2][:-1], *weights[3:6], contract=REDUCED)
    with pytest.raises(ValueError, match="latent_out"):
        gated_mla_output_gate_proj(x, latent[:, :, :-1], *weights[5:], contract=REDUCED)
    for dtype in (torch.float16, torch.float64):
        with pytest.raises(TypeError, match="latent_out"):
            gated_mla_output_gate_proj(x, latent.to(dtype), *weights[5:], contract=REDUCED)
    with pytest.raises(RuntimeError, match="Hopper SM90"):
        gated_mla_output_gate_proj(x, latent.float(), *weights[5:], contract=REDUCED)
    with pytest.raises(TypeError, match="x must be BF16"):
        gated_mla_qkv_proj(x.float(), *weights[:6], contract=REDUCED)
    with pytest.raises(TypeError, match="g_proj must be BF16"):
        gated_mla_output_gate_proj(
            x, latent, weights[5], weights[6].float(), weights[7], contract=REDUCED
        )
    with pytest.raises(ValueError, match="position_ids"):
        gated_mla_qkv_proj(x, *weights[:6], position_ids=torch.zeros(3, 1), contract=REDUCED)
    with pytest.raises(ValueError, match="logical_keys"):
        gated_mla_output_gate_proj(
            x, latent, *weights[5:], logical_keys=torch.zeros(3, 2), contract=REDUCED
        )
    with pytest.raises(RuntimeError, match="Hopper SM90"):
        gated_mla_qkv_proj(x, *weights[:6], contract=REDUCED)
    with pytest.raises(RuntimeError, match="Hopper SM90"):
        gated_mla_output_gate_proj(x, latent, *weights[5:], contract=REDUCED)


def test_non_hopper_fails_closed(monkeypatch):
    x, latent, weights, _ = _inputs(REDUCED, 1, "cpu")
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 0))
    with pytest.raises(RuntimeError, match="Hopper SM90"):
        gated_mla_qkv_proj(x, *weights[:6], contract=REDUCED)
    with pytest.raises(RuntimeError, match="Hopper SM90"):
        gated_mla_output_gate_proj(x, latent, *weights[5:], contract=REDUCED)


def test_fp64_small_closed_form():
    c = replace(
        REDUCED,
        hidden_size=1,
        num_attention_heads=1,
        q_lora_rank=1,
        kv_lora_rank=1,
        qk_nope_head_dim=1,
        qk_rope_head_dim=1,
        v_head_dim=1,
    )
    x = torch.tensor([[2.0]], dtype=torch.float64, requires_grad=True)
    latent = torch.tensor([[[5.0]]], dtype=torch.float64, requires_grad=True)
    qa, gq, qb, kva, gkv, kvb, g, o = [
        torch.tensor(value, dtype=torch.float64)
        for value in ([[3]], [2], [[4], [7]], [[2], [3]], [5], [[9], [11]], [[0]], [[13]])
    ]
    q_lora, q, kv = gated_mla_qkv_proj_fp64(x, qa, gq, qb, kva, gkv, kvb, contract=c)
    q_expected = 12 / (36 + c.rms_norm_eps) ** 0.5
    assert q_lora.item() == pytest.approx(q_expected, abs=1e-14)
    assert q.flatten().tolist() == pytest.approx([36 * q_expected, 7 * q_expected], rel=1e-15)
    assert kv.flatten().tolist() == pytest.approx([20 / (16 + c.rms_norm_eps) ** 0.5, 6])
    y = gated_mla_output_gate_proj_fp64(x, latent, kvb, g, o, contract=c)
    assert y.item() == 357.5
    dlatent, dx = torch.autograd.grad(y, (latent, x))
    assert dlatent.item() == 71.5
    assert dx.item() == 0


def test_fp32_reference_and_fp64_agree_on_cpu():
    x, latent, weights, upstream = _inputs(REDUCED, 5, "cpu")
    with fp32_reference_mode():
        fp32 = _reference_run(
            gated_mla_qkv_proj_fp32,
            gated_mla_output_gate_proj_fp32,
            torch.float32,
            x,
            latent,
            weights,
            upstream,
            REDUCED,
        )
    fp64 = _reference_run(
        gated_mla_qkv_proj_fp64,
        gated_mla_output_gate_proj_fp64,
        torch.float64,
        x,
        latent,
        weights,
        upstream,
        REDUCED,
    )
    for actual, expected in zip(fp32, fp64, strict=True):
        torch.testing.assert_close(actual.double(), expected, atol=3e-5, rtol=3e-5)


@hopper
@pytest.mark.parametrize("dout_value", (0.75, 1.0, 1.25))
def test_output_gate_aten_bitwise(dout_value):
    from rl_engine.backends.cuda.attention.gated_mla import output_gate

    logits = torch.arange(-256, 257, device="cuda").div(32).bfloat16().requires_grad_()
    # Non-unit values test both multiply roundings, including signed zero.
    values = torch.stack((torch.ones_like(logits), -(logits.abs() + 0.6875))).requires_grad_()
    logits = logits.detach().expand_as(values).contiguous().requires_grad_()
    dout = torch.full_like(values, dout_value)
    strict = output_gate(values, logits)
    native = values * logits.sigmoid()
    strict_dv, strict_dg = torch.autograd.grad(strict, (values, logits), dout)
    native_dv, native_dg = torch.autograd.grad(native, (values, logits), dout)
    _raw_equal(strict, native)
    _raw_equal(strict_dv, native_dv)
    _raw_equal(strict_dg, native_dg)
    _raw_equal(strict_dg, torch.ops.aten.sigmoid_backward(dout * values, logits.sigmoid()))
    if dout_value == 1:
        assert strict_dg[0, -1].view(torch.int16).item() == 0x0000
        assert strict_dg[0, 244].item() == 0.2421875
        single_rounding = (values.float() * logits.float().sigmoid()).bfloat16()
        assert (strict.view(torch.int16) != single_rounding.view(torch.int16)).any().item()


@hopper
def test_nope_and_q_lora_handoff():
    x, _, weights, _ = _inputs(FULL, 3, "cuda")
    first = gated_mla_qkv_proj(x, *weights[:6], position_ids=torch.arange(3, device="cuda"))
    second = gated_mla_qkv_proj(x, *weights[:6], position_ids=torch.tensor([999, 0, 130000]))
    _raw_equal(first.q_absorbed[..., -64:], second.q_absorbed[..., -64:])
    _raw_equal(first.kv_compressed[..., -64:], second.kv_compressed[..., -64:])
    assert first.q_lora.shape == (3, 1536) and first.q_lora.is_contiguous()
    assert first.q_lora.dtype == torch.bfloat16
    q_full = gated_mla_qkv_proj_fp32(x, *weights[:6]).q_absorbed
    torch.testing.assert_close(
        first.q_absorbed[..., -64:].float(), q_full[..., -64:], atol=0.05, rtol=0.02
    )
    assert first.q_absorbed[..., -64:].count_nonzero().item() > 0
    assert first.kv_compressed[..., -64:].count_nonzero().item() > 0


@hopper
def test_public_qkv_preserves_cancellation_across_k_tiles():
    from rl_engine.backends.cuda.attention.gated_mla import matmul

    x = torch.zeros((1, FULL.hidden_size), device="cuda", dtype=torch.bfloat16)
    weights = [
        torch.zeros(shape, device=x.device, dtype=x.dtype)
        for shape in list(FULL.weight_shapes().values())[:6]
    ]
    qa, gamma_q = weights[:2]
    # The first K tile contributes 1 + 2**-10, and the second contributes -1.
    # Casting the first partial sum to BF16 would discard the residual.
    x[0, [0, 1, 32]] = 1
    qa[0, 0], qa[0, 1], qa[0, 32] = 1, 2**-10, -1
    gamma_q.fill_(1)

    _raw_equal(matmul(x, qa.t())[0, :1], x.new_tensor([2**-10]))
    q_lora = gated_mla_qkv_proj(x, *weights).q_lora
    _raw_equal(q_lora[0, :1], x.new_tensor([0.30859375]))


@hopper
def test_head_matmul_offsets_beyond_int32():
    from rl_engine.backends.shared.triton.attention.gated_mla import head_matmul

    # Individually INT32 strides produce an out-of-range element offset at index 2.
    wide_stride = (1 << 30) + 32
    storage_size = 2 * wide_stride + 33
    if torch.cuda.mem_get_info()[0] < (5 << 30):
        pytest.skip("large-offset GPU probe requires a 4 GiB BF16 allocation")
    storage = torch.empty(storage_size, device="cuda", dtype=torch.bfloat16)
    rows = storage.as_strided((3, 33), (wide_stride, 1))
    values = (torch.arange(99, device="cuda").reshape(3, 33) % 7 - 3).bfloat16()
    rows.copy_(values)
    ones = storage.new_ones((3, 33, 1))
    sums = values.float().sum(dim=1).bfloat16()

    _raw_equal(head_matmul(rows.unsqueeze(0), ones[:1])[0, :, 0], sums)
    _raw_equal(head_matmul(rows.unsqueeze(1), ones)[:, 0, 0], sums)
    _raw_equal(head_matmul(ones[:1].transpose(1, 2), rows.t().unsqueeze(0))[0, 0], sums)

    # One BLOCK_K advance now overflows int32 in both input pointers.
    inner = storage.as_strided((33,), (wide_stride // 16,))
    inner.copy_(values[0])
    result = head_matmul(inner[None, None, :], inner[None, :, None])
    _raw_equal(result.reshape(1), values[:1].float().square().sum(dim=1).bfloat16())


@hopper
@pytest.mark.parametrize(
    "c,tokens,seed,cotangent_scale",
    [pytest.param(REDUCED, 17, 92414, 1.0, id="reduced")]
    + [
        pytest.param(FULL, tokens, seed, 1.0, id=f"full-t{tokens}-seed{seed}")
        for tokens in (5, 17, 64)
        for seed in (92414, 92415, 2026)
    ]
    + [
        pytest.param(FULL, tokens, 92414, tokens**-0.5, id=f"full-t{tokens}-variance-normalized")
        for tokens in (128, 512)
    ],
)
def test_forward_and_all_vjps_ws1_and_fp64(c, tokens, seed, cotangent_scale):
    x, latent, weights, upstream = _inputs(c, tokens, "cuda", train_weights=True, seed=seed)
    if cotangent_scale != 1.0:
        upstream = tuple((grad.float() * cotangent_scale).bfloat16() for grad in upstream)
    if c == FULL:
        for grad in upstream:
            rms = grad.float().square().mean().sqrt()
            torch.testing.assert_close(
                rms, torch.full_like(rms, cotangent_scale), atol=0, rtol=0.05
            )
    strict = _evaluate(gated_mla_qkv_proj, gated_mla_output_gate_proj, x, latent, weights, c)
    assert all(output.dtype == torch.bfloat16 for output in strict)
    grads = torch.autograd.grad(strict, (x, latent, *weights), upstream)
    actual = tuple(tensor.detach() for tensor in (*strict, *grads))
    with fp32_reference_mode():
        fp32 = _reference_run(
            gated_mla_qkv_proj_fp32,
            gated_mla_output_gate_proj_fp32,
            torch.float32,
            x,
            latent,
            weights,
            upstream,
            c,
        )
    fp64 = _reference_run(
        gated_mla_qkv_proj_fp64,
        gated_mla_output_gate_proj_fp64,
        torch.float64,
        x,
        latent,
        weights,
        upstream,
        c,
    )
    names = ("q_lora", "q_absorbed", "kv_compressed", "y", "dX", "d_latent_out", *c.weight_shapes())
    for index, (name, candidate, ref32, ref64) in enumerate(
        zip(names, actual, fp32, fp64, strict=True)
    ):
        judgment = "forward_accuracy" if index < 4 else "gradient_accuracy"
        cell = resolve_tolerance(
            _PROFILE,
            judgment=judgment,
            op_class="reduction",
            dtype=torch.bfloat16,
            arch_key="sm90",
            backend_profile="cuda_bf16",
        )
        torch.testing.assert_close(
            candidate.float(),
            ref32,
            rtol=cell.rtol,
            atol=cell.atol,
            msg=lambda message, name=name: f"{name} WS1 FP32: {message}",
        )
        torch.testing.assert_close(
            candidate.double(),
            ref64,
            rtol=cell.rtol,
            atol=cell.atol,
            msg=lambda message, name=name: f"{name} independent FP64: {message}",
        )
        reconstruction_error = torch.linalg.vector_norm(candidate.float() - ref64.float())
        assert reconstruction_error / torch.linalg.vector_norm(ref64.float()) < 0.012, name
        torch.testing.assert_close(ref32.double(), ref64, atol=1e-4, rtol=1e-4)


@hopper
@pytest.mark.parametrize("tokens", (17, 64, 512, 2048))
def test_hopper_full_raw_bits_singleton_vs_packed(tokens):
    from rl_engine.backends.cuda.attention.gated_mla import project_heads

    c = FULL
    x, latent, weights, upstream = _inputs(c, tokens, "cuda")
    row = tokens // 2
    order = torch.arange(tokens, device="cuda").roll(3).flip(0)
    packed_row = (order == row).nonzero().item()
    sl = slice(row, row + 1)
    solo_x = x.detach()[sl].requires_grad_()
    solo_latent = latent.detach()[sl].requires_grad_()
    packed = _evaluate(
        gated_mla_qkv_proj, gated_mla_output_gate_proj, x[order], latent[order], weights, c
    )
    solo = _evaluate(
        gated_mla_qkv_proj, gated_mla_output_gate_proj, solo_x, solo_latent, weights, c
    )
    for single, many in zip(solo, packed, strict=True):
        _raw_equal(single[0], many[packed_row])
    packed_vjp = torch.autograd.grad(packed, (x, latent), tuple(d[order] for d in upstream))
    solo_vjp = torch.autograd.grad(solo, (solo_x, solo_latent), tuple(d[sl] for d in upstream))
    for single, many in zip(solo_vjp, packed_vjp, strict=True):
        _raw_equal(single[0], many[row])

    # Inspect the intermediate value projection and absorbed-Q input VJP directly.
    per_head = weights[5].reshape(c.num_attention_heads, -1, c.kv_lora_rank)
    w_kc, w_vc = per_head.split((c.qk_nope_head_dim, c.v_head_dim), dim=1)
    dq_latent = upstream[1][..., : c.kv_lora_rank]
    for data, weight, dtype in (
        (latent.detach(), w_vc, torch.bfloat16),
        (dq_latent, w_kc, torch.float32),
    ):
        _raw_equal(
            project_heads(data[sl], weight, output_dtype=dtype)[0],
            project_heads(data[order], weight, output_dtype=dtype)[packed_row],
        )


@hopper
@pytest.mark.parametrize("c", (REDUCED, FULL), ids=("reduced", "full"))
@pytest.mark.parametrize("key_width", (2, 3))
def test_canonical_all_8_gradients_raw_bits_under_permutation_and_chunking(c, key_width):
    x, latent, weights, upstream = _inputs(c, 13, "cuda", train_weights=True)
    positions = torch.arange(13, device="cuda")
    keys = torch.stack((positions.remainder(3), positions // 3, positions.flip(0)), dim=1)
    if key_width == 3:
        # Rows can share the first two columns and remain distinct in column 2.
        keys[:, 1] = positions // 6
    keys = keys[:, :key_width].to(torch.int32 if key_width == 2 else torch.int64)
    keys[-2:] = -1
    active, padded = positions[:-2], positions[-2:]
    permutation = torch.tensor([5, 11, 3, 8, 2, 6, 7, 9, 4, 0, 12, 1, 10], device="cuda")

    def backward(chunks):
        with canonical_backward_session() as session:
            outputs = [
                _evaluate(
                    gated_mla_qkv_proj,
                    gated_mla_output_gate_proj,
                    x[chunk],
                    latent[chunk],
                    weights,
                    c,
                    logical_keys=keys[chunk],
                )
                for chunk in chunks
            ]
            # Submit chunk VJPs in reverse order after every forward has registered.
            for chunk, out in reversed(list(zip(chunks, outputs, strict=True))):
                torch.autograd.backward(out, tuple(grad[chunk] for grad in upstream))
            session.validate_complete()
        grads = tuple(weight.grad for weight in weights)
        for weight in weights:
            weight.grad = None
        x.grad = latent.grad = None
        return grads

    canonical = backward([active])
    permuted = backward([permutation])
    split = backward([permutation[:1], padded, permutation[2:10], permutation[11:]])
    for expected, reordered, chunked in zip(canonical, permuted, split, strict=True):
        _raw_equal(reordered, expected)
        _raw_equal(chunked, expected)


@pytest.mark.parametrize("which", ("qkv", "out"))
def test_missing_keys_fail_closed_in_active_session(which):
    x, latent, weights, _ = _inputs(REDUCED, 1, "cpu")
    with canonical_backward_session(), pytest.raises(ValueError, match="logical_keys are required"):
        if which == "qkv":
            gated_mla_qkv_proj(x, *weights[:6], contract=REDUCED)
        else:
            gated_mla_output_gate_proj(x, latent, *weights[5:], contract=REDUCED)


@hopper
@pytest.mark.parametrize("which", ("qkv", "out"))
def test_session_rejects_duplicate_active_keys_and_late_forward(which):
    x, latent, weights, _ = _inputs(REDUCED, 3, "cuda", train_weights=True)
    keys = torch.tensor([[1, 3], [1, 3], [-1, 3]], device="cuda")
    distinct = torch.tensor([[2, 3], [3, 3], [-1, 3]], device="cuda")

    def forward(logical_keys):
        if which == "qkv":
            return gated_mla_qkv_proj(x, *weights[:6], contract=REDUCED, logical_keys=logical_keys)
        return (
            gated_mla_output_gate_proj(
                x, latent, *weights[5:], contract=REDUCED, logical_keys=logical_keys
            ),
        )

    with canonical_backward_session() as session:
        with pytest.raises(ValueError, match="duplicate.*within chunk"):
            forward(keys)
        assert not session.uses
        first = forward(torch.stack((keys[0], keys[2], keys[2])))
        with pytest.raises(ValueError, match="duplicate.*across chunks"):
            forward(torch.stack((keys[1], distinct[0], keys[2])))
        second = forward(distinct)
        torch.autograd.backward(
            (*first, *second), tuple(torch.ones_like(o) for o in (*first, *second))
        )
        with pytest.raises(
            RuntimeError, match="cannot register canonical rows after backward started"
        ):
            forward(distinct)
        session.validate_complete()


@hopper
def test_canonical_unused_qkv_outputs_submit_zero_cotangents():
    x, _, weights, _ = _inputs(REDUCED, 3, "cuda", train_weights=True)
    keys = torch.tensor([[1, 3], [2, 3], [3, 3]], device="cuda")
    with canonical_backward_session() as session:
        q_lora = gated_mla_qkv_proj(x, *weights[:6], contract=REDUCED, logical_keys=keys).q_lora
        q_lora.backward(torch.ones_like(q_lora))
        session.validate_complete()
    assert weights[0].grad.count_nonzero().item() > 0
    for weight in weights[2:6]:
        assert weight.grad.count_nonzero().item() == 0


@hopper
@pytest.mark.parametrize("tokens", (0, 3), ids=("empty", "all-padding"))
def test_empty_canonical_reductions_return_zero_grads(tokens):
    x, latent, weights, upstream = _inputs(REDUCED, tokens, "cuda", train_weights=True)
    with canonical_backward_session() as session:
        outputs = _evaluate(
            gated_mla_qkv_proj,
            gated_mla_output_gate_proj,
            x,
            latent,
            weights,
            REDUCED,
            logical_keys=torch.full((tokens, 2), -1, dtype=torch.int64),
        )
        torch.autograd.backward(outputs, upstream)
        session.validate_complete()
    for weight in weights:
        _raw_equal(weight.grad, torch.zeros_like(weight))


@hopper
def test_prevalidated_keys_graph_replay_matches_checked_gradients():
    x, latent, weights, upstream = _inputs(REDUCED, 17, "cuda", train_weights=True)
    positions = torch.arange(17, device="cuda")
    keys = torch.stack((positions % 3, positions), dim=1)
    keys[-2:] = -1

    def run(check):
        with canonical_backward_session() as session:
            outputs = _evaluate(
                gated_mla_qkv_proj,
                gated_mla_output_gate_proj,
                x,
                latent,
                weights,
                REDUCED,
                logical_keys=keys,
                check_logical_keys=check,
            )
            grads = torch.autograd.grad(outputs, weights, upstream)
            session.validate_complete()
        return grads

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            run(False)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run(False)
    for _ in range(2):
        keys.copy_(keys.roll(1, 0))
        expected = run(True)
        graph.replay()
        for actual, reference in zip(captured, expected, strict=True):
            _raw_equal(actual, reference)
