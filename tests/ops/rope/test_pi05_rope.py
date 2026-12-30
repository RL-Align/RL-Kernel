# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""RoPE contract for pi0.5 (RFC #1538 row 10).

Forward follows RLinf ``926e01da`` ``_apply_rope_eager``: FP32 divided angles,
FP32 sine/cosine, one rounding of the BF16 result. The backward contract
computes the inverse rotation in FP32 and rounds once (RFC Section 3), matching
compiled RLinf rather than eager autograd's per-contribution BF16 rounding.
Positions come from the input mask, so padding does not consume a position.
"""

from __future__ import annotations

import ast
import hashlib
import os
from pathlib import Path

import pytest
import torch
import triton
import triton.language as tl

from rl_engine.reference.rope.rope import NativeRoPEOp

HEAD_DIM = 256
THETA = 10_000.0
Q_HEADS = 8
KV_HEADS = 1
PREFIX_LEN = 968
SUFFIX_LEN = 10

RLINF_FILE = "rlinf/models/embodiment/openpi/modules/gemma.py"
RLINF_SHA256 = "5f6d28764aefffa313b86546af17f660f55b1c90e132a79c1026b24f4d9580a8"


def rlinf_rope_eager(x: torch.Tensor, positions: torch.Tensor, max_wavelength: float = 10_000.0):
    """Exact copy of RLinf ``926e01da`` ``_apply_rope_eager`` (Apache-2.0)."""
    head_dim = x.shape[-1]
    freq_exponents = (2.0 / head_dim) * torch.arange(
        head_dim // 2, dtype=torch.float32, device=x.device
    )
    timescale = max_wavelength**freq_exponents
    radians = positions[..., None].float() / timescale[None, None, :]
    radians = radians[..., None, :]
    sin, cos = torch.sin(radians), torch.cos(radians)
    x1, x2 = torch.chunk(x, 2, dim=-1)
    res = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return res.to(x.dtype)


@pytest.fixture(scope="module", params=["copy", "RLINF"])
def rlinf_function(request):
    if request.param == "copy":
        return rlinf_rope_eager
    if "RLINF" not in os.environ:
        pytest.skip("RLINF is not set")
    source = Path(os.environ["RLINF"], RLINF_FILE).read_bytes()
    assert hashlib.sha256(source).hexdigest() == RLINF_SHA256, "RLINF is another commit"
    tree = ast.parse(source)
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_apply_rope_eager"
    ]
    namespace = {"torch": torch}
    exec(compile(tree, RLINF_FILE, "exec"), namespace)
    extracted = namespace["_apply_rope_eager"]

    def wrapped(x: torch.Tensor, positions: torch.Tensor, max_wavelength: float = 10_000.0):
        return extracted(x, positions=positions, max_wavelength=max_wavelength)

    return wrapped


def _positions_with_masked_slot(
    batch: int, seq: int = PREFIX_LEN
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prefix positions that skip a 256-token masked camera slot."""
    positions = []
    masks = []
    for row in range(batch):
        mask = torch.ones(seq, dtype=torch.bool)
        if seq >= 256:
            mask[:256] = False
        if row and seq >= 32:
            mask[-32:] = False
        positions.append(torch.cumsum(mask.int(), dim=0) - 1)
        masks.append(mask)
    return torch.stack(positions), torch.stack(masks)


def _rope_inputs(
    batch: int,
    seq: int,
    heads: int,
    *,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 1538,
    device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(batch, seq, heads, HEAD_DIM, generator=generator).to(dtype=dtype, device=device)
    positions, _ = _positions_with_masked_slot(batch, seq)
    return x, positions.to(device=device)


def _assert_same_bytes(actual: torch.Tensor, expected: torch.Tensor, name: str) -> None:
    assert actual.shape == expected.shape and actual.dtype == expected.dtype, name
    if not torch.equal(actual, expected):
        diff = (actual.float() - expected.float()).abs()
        raise AssertionError(
            f"{name}: not bitwise equal; max abs diff {diff.max().item():.6g}, "
            f"different elements {(actual != expected).sum().item()}/{actual.numel()}"
        )


@triton.jit
def _old_inverse_rope_kernel(
    x_ptr,
    cos_ptr,
    sin_ptr,
    out_ptr,
    n_rows,
    S,
    SIN_SIGN: tl.constexpr,
    HALF: tl.constexpr,
    stride_row,
    stride_d,
):
    """Pre-row-10 kernel, used to pin the inverse path bit-for-bit."""
    row = tl.program_id(0)
    if row >= n_rows:
        return

    seq_idx = row % S
    d = tl.arange(0, HALF)
    cos = tl.load(cos_ptr + seq_idx * HALF + d)
    sin = tl.load(sin_ptr + seq_idx * HALF + d) * SIN_SIGN

    base = row * stride_row
    x1 = tl.load(x_ptr + base + d * stride_d).to(tl.float32)
    x2 = tl.load(x_ptr + base + (d + HALF) * stride_d).to(tl.float32)

    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin

    out_dtype = out_ptr.dtype.element_ty
    tl.store(out_ptr + base + d * stride_d, out1.to(out_dtype))
    tl.store(out_ptr + base + (d + HALF) * stride_d, out2.to(out_dtype))


def _old_inverse_rope(
    x: torch.Tensor, positions: torch.Tensor, theta: float, sin_sign: float
) -> torch.Tensor:
    D = x.shape[-1]
    half = D // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=x.device) / half))
    pos = positions.to(device=x.device, dtype=torch.float32).reshape(-1, 1)
    freqs = pos * inv_freq
    cos = freqs.cos().contiguous()
    sin = freqs.sin().contiguous()
    x_2d = x.contiguous().reshape(-1, D)
    out = torch.empty_like(x_2d)
    _old_inverse_rope_kernel[(x_2d.shape[0],)](
        x_2d,
        cos,
        sin,
        out,
        x_2d.shape[0],
        int(positions.shape[0]),
        SIN_SIGN=float(sin_sign),
        HALF=half,
        stride_row=x_2d.stride(0),
        stride_d=x_2d.stride(1),
    )
    return out.reshape(x.shape)


def _divided_cos_sin(
    positions: torch.Tensor, head_dim: int, theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    freq_exponents = (2.0 / head_dim) * torch.arange(
        0, half, dtype=torch.float32, device=positions.device
    )
    timescale = theta**freq_exponents
    radians = positions[..., None].float() / timescale[None, None, :]
    radians = radians[..., None, :]
    return torch.sin(radians), torch.cos(radians)


def _single_round_grad_reference(
    grad_out: torch.Tensor, positions: torch.Tensor, theta: float = THETA
) -> torch.Tensor:
    sin, cos = _divided_cos_sin(positions, grad_out.shape[-1], theta)
    g1, g2 = grad_out.float().chunk(2, dim=-1)
    return torch.cat([g1 * cos + g2 * sin, g2 * cos - g1 * sin], dim=-1).to(grad_out.dtype)


def _double_round_grad_reference(
    grad_out: torch.Tensor, positions: torch.Tensor, theta: float = THETA
) -> torch.Tensor:
    sin, cos = _divided_cos_sin(positions, grad_out.shape[-1], theta)
    g1, g2 = grad_out.float().chunk(2, dim=-1)
    dtype = grad_out.dtype
    out1 = (g1 * cos).to(dtype).float() + (g2 * sin).to(dtype).float()
    out2 = (g2 * cos).to(dtype).float() - (g1 * sin).to(dtype).float()
    return torch.cat([out1, out2], dim=-1).to(dtype)


def _wrong_rounding_reference(
    x: torch.Tensor,
    positions: torch.Tensor,
    *,
    round_timescale: bool = False,
    round_sin_cos: bool = False,
) -> torch.Tensor:
    head_dim = x.shape[-1]
    freq_exponents = (2.0 / head_dim) * torch.arange(
        head_dim // 2, dtype=torch.float32, device=x.device
    )
    timescale = THETA**freq_exponents
    if round_timescale:
        timescale = timescale.to(torch.bfloat16).float()
    radians = positions[..., None].float() / timescale[None, None, :]
    radians = radians[..., None, :]
    sin, cos = torch.sin(radians), torch.cos(radians)
    if round_sin_cos:
        sin = sin.to(torch.bfloat16).float()
        cos = cos.to(torch.bfloat16).float()
    x1, x2 = torch.chunk(x, 2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


class TestNativePi05RoPE:
    def test_actual_query_key_shapes_match_rlinf_bytes(self, rlinf_function):
        x, positions = _rope_inputs(2, PREFIX_LEN, Q_HEADS)
        expected = rlinf_function(x, positions)
        actual = NativeRoPEOp(angle_form="divide", layout="bshd").forward(x, positions, theta=THETA)
        _assert_same_bytes(actual, expected, "native query")

        k, k_positions = _rope_inputs(2, PREFIX_LEN, KV_HEADS, seed=1539)
        expected_k = rlinf_function(k, k_positions)
        actual_k = NativeRoPEOp(angle_form="divide", layout="bshd").forward(
            k, k_positions, theta=THETA
        )
        _assert_same_bytes(actual_k, expected_k, "native key")

    def test_input_gradient_matches_single_rounding_reference(self):
        x, positions = _rope_inputs(2, SUFFIX_LEN, Q_HEADS, seed=1540)
        grad_out = torch.randn_like(x)
        expected_grad = _single_round_grad_reference(grad_out, positions)
        double_grad = _double_round_grad_reference(grad_out, positions)
        actual_x = x.clone().requires_grad_(True)
        NativeRoPEOp(angle_form="divide", layout="bshd").forward(
            actual_x, positions, theta=THETA
        ).backward(grad_out)
        assert actual_x.grad is not None
        _assert_same_bytes(actual_x.grad, expected_grad, "native gradient")
        assert not torch.equal(actual_x.grad, double_grad)

    def test_divide_requires_explicit_layout(self):
        with pytest.raises(ValueError, match="explicit layout"):
            NativeRoPEOp(angle_form="divide")

    @pytest.mark.parametrize(
        "options",
        [{"round_timescale": True}, {"round_sin_cos": True}],
    )
    def test_bf16_rounded_frequencies_or_sin_cos_are_detected(self, options):
        x, positions = _rope_inputs(1, PREFIX_LEN, Q_HEADS)
        op = NativeRoPEOp(angle_form="divide", layout="bshd")
        correct = op.forward(x, positions, theta=THETA)
        wrong = _wrong_rounding_reference(x, positions, **options)
        assert not torch.equal(correct, wrong)

    def test_inverse_multiply_is_detected(self):
        x, positions = _rope_inputs(1, PREFIX_LEN, Q_HEADS)
        divided = NativeRoPEOp(angle_form="divide", layout="bshd").forward(
            x, positions, theta=THETA
        )
        inverse = NativeRoPEOp(angle_form="inverse", layout="bshd").forward(
            x, positions, theta=THETA
        )
        assert not torch.equal(divided, inverse)

    def test_positions_that_count_padding_are_detected(self):
        x, positions = _rope_inputs(1, PREFIX_LEN, Q_HEADS)
        valid = positions[0] >= 0
        op = NativeRoPEOp(angle_form="divide", layout="bshd")
        correct = op.forward(x, positions, theta=THETA)
        arange_positions = torch.arange(PREFIX_LEN, dtype=torch.long).unsqueeze(0)
        wrong = op.forward(x, arange_positions, theta=THETA)
        assert not torch.equal(correct[:, valid], wrong[:, valid])

    def test_batch_invariance_is_bitwise(self):
        x, positions = _rope_inputs(3, 64, Q_HEADS, seed=1541)
        op = NativeRoPEOp(angle_form="divide", layout="bshd")
        full = op.forward(x, positions, theta=THETA)
        for row in range(x.shape[0]):
            single = op.forward(x[row : row + 1], positions[row : row + 1], theta=THETA)
            _assert_same_bytes(full[row], single[0], f"row {row}")

    def test_selected_angles_differ_from_rounded_inverse(self):
        positions = torch.arange(PREFIX_LEN, dtype=torch.float32)
        half = HEAD_DIM // 2
        exponents = (2.0 / HEAD_DIM) * torch.arange(half, dtype=torch.float32)
        timescale = THETA**exponents
        divided = positions[:, None] / timescale[None, :]
        inverse = positions[:, None] * (1.0 / timescale)[None, :]
        fraction = (divided != inverse).float().mean().item()
        assert fraction > 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="candidate RoPE requires CUDA")
class TestGpuPi05RoPE:
    def _ops(self):
        from rl_engine.backends.shared.triton.rope.rope import TritonRoPEOp

        return [("triton", TritonRoPEOp(angle_form="divide", layout="bshd"))]

    def test_actual_shape_matches_rlinf_forward_and_single_round_grad(self, rlinf_function):
        device = torch.device("cuda")
        x, positions = _rope_inputs(2, PREFIX_LEN, Q_HEADS, device=device)
        k, k_positions = _rope_inputs(2, PREFIX_LEN, KV_HEADS, seed=1539, device=device)
        grad_out = torch.randn_like(x)
        grad_k = torch.randn_like(k)

        expected_out = rlinf_function(x, positions)
        expected_k_out = rlinf_function(k, k_positions)
        expected_grad = _single_round_grad_reference(grad_out, positions)
        expected_k_grad = _single_round_grad_reference(grad_k, k_positions)
        double_grad = _double_round_grad_reference(grad_out, positions)

        for name, op in self._ops():
            actual_x = x.clone().requires_grad_(True)
            actual_k = k.clone().requires_grad_(True)
            actual_out = op.forward(actual_x, positions, theta=THETA)
            actual_k_out = op.forward(actual_k, k_positions, theta=THETA)
            _assert_same_bytes(actual_out, expected_out, f"{name} q forward")
            _assert_same_bytes(actual_k_out, expected_k_out, f"{name} k forward")
            (actual_out * grad_out).sum().backward()
            (actual_k_out * grad_k).sum().backward()
            assert actual_x.grad is not None and actual_k.grad is not None
            _assert_same_bytes(actual_x.grad, expected_grad, f"{name} q grad")
            _assert_same_bytes(actual_k.grad, expected_k_grad, f"{name} k grad")
            assert not torch.equal(actual_x.grad, double_grad), f"{name} q grad double-rounds"

    def test_one_sample_and_batch_are_bitwise_equal_forward_and_grad(self):
        device = torch.device("cuda")
        x, positions = _rope_inputs(3, PREFIX_LEN, Q_HEADS, seed=1542, device=device)
        grad_out = torch.randn_like(x)
        for name, op in self._ops():
            full_x = x.clone().requires_grad_(True)
            full_out = op.forward(full_x, positions, theta=THETA)
            full_out.backward(grad_out)
            assert full_x.grad is not None
            for row in range(x.shape[0]):
                single_x = x[row : row + 1].clone().requires_grad_(True)
                single_out = op.forward(single_x, positions[row : row + 1], theta=THETA)
                single_out.backward(grad_out[row : row + 1])
                assert single_x.grad is not None
                _assert_same_bytes(full_out[row], single_out[0], f"{name} row {row} forward")
                _assert_same_bytes(full_x.grad[row], single_x.grad[0], f"{name} row {row} grad")

    def test_suffix_positions_after_prefix_match_rlinf_bytes(self, rlinf_function):
        device = torch.device("cuda")
        prefix_positions, prefix_mask = _positions_with_masked_slot(2, PREFIX_LEN)
        valid_counts = prefix_mask.sum(dim=1)
        x, _ = _rope_inputs(2, SUFFIX_LEN, Q_HEADS, seed=1543, device=device)
        suffix_mask = torch.ones(2, SUFFIX_LEN, dtype=torch.bool)
        suffix_positions = (valid_counts[:, None] + torch.cumsum(suffix_mask.int(), dim=-1) - 1).to(
            device=device
        )
        expected = rlinf_function(x, suffix_positions)
        for name, op in self._ops():
            actual = op.forward(x, suffix_positions, theta=THETA)
            _assert_same_bytes(actual, expected, f"{name} suffix")

    def test_inverse_backward_keeps_single_rounding(self):
        from rl_engine.backends.shared.triton.rope.rope import TritonRoPEOp

        torch.manual_seed(0)
        shape = (2, 4, 16, 128)
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        positions = torch.arange(shape[-2], device="cuda") + 3
        grad_out = torch.randn_like(x)
        candidates = [TritonRoPEOp()]

        half = shape[-1] // 2
        inv_freq = 1.0 / (
            1_000_000.0 ** (torch.arange(half, dtype=torch.float32, device="cuda") / half)
        )
        angles = positions.to(torch.float32)[:, None] * inv_freq[None, :]
        cos = torch.cos(angles)[None, None, :, :]
        sin = torch.sin(angles)[None, None, :, :]
        g1, g2 = grad_out.chunk(2, dim=-1)
        single = torch.cat(
            [
                (g1.float() * cos + g2.float() * sin).to(torch.bfloat16),
                (g2.float() * cos - g1.float() * sin).to(torch.bfloat16),
            ],
            dim=-1,
        )
        double = torch.cat(
            [
                ((g1.float() * cos).to(torch.bfloat16) + (g2.float() * sin).to(torch.bfloat16)).to(
                    torch.bfloat16
                ),
                ((g2.float() * cos).to(torch.bfloat16) - (g1.float() * sin).to(torch.bfloat16)).to(
                    torch.bfloat16
                ),
            ],
            dim=-1,
        )
        for index, op in enumerate(candidates):
            actual_x = x.clone().requires_grad_(True)
            op.forward(actual_x, positions, theta=1_000_000.0).backward(grad_out)
            assert actual_x.grad is not None
            single_diff = (actual_x.grad.float() - single.float()).abs().max().item()
            double_diff = (actual_x.grad.float() - double.float()).abs().max().item()
            assert single_diff <= 1e-4, f"inverse grad left single-rounding: {single_diff}"
            assert double_diff > 1e-3, f"inverse grad matches double-rounding: {double_diff}"
            assert double_diff > single_diff * 10
            double_mismatches = (actual_x.grad != double).sum().item()
            assert double_mismatches > actual_x.grad.numel() // 100

    def test_inverse_backward_matches_old_formula_bitwise(self):
        from rl_engine.backends.shared.triton.rope.rope import TritonRoPEOp

        torch.manual_seed(0)
        positions = torch.arange(16, device="cuda")
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            x = torch.randn(2, 3, 16, 128, device="cuda", dtype=dtype)
            grad_out = torch.randn_like(x)
            old_out = _old_inverse_rope(x, positions, 1_000_000.0, 1.0)
            old_grad = _old_inverse_rope(grad_out, positions, 1_000_000.0, -1.0)
            actual_x = x.clone().requires_grad_(True)
            actual_out = TritonRoPEOp().forward(actual_x, positions, theta=1_000_000.0)
            _assert_same_bytes(actual_out, old_out, f"{dtype} inverse forward")
            actual_out.backward(grad_out)
            assert actual_x.grad is not None
            _assert_same_bytes(actual_x.grad, old_grad, f"{dtype} inverse grad")

    def test_inference_mode_table_cache_does_not_break_training(self):
        from rl_engine.backends.shared.triton.rope import rope as triton_rope
        from rl_engine.backends.shared.triton.rope.rope import TritonRoPEOp

        device = torch.device("cuda")
        x, positions = _rope_inputs(2, SUFFIX_LEN, Q_HEADS, device=device)
        grad_out = torch.randn_like(x)

        cache_cases = [
            (TritonRoPEOp(angle_form="divide", layout="bshd"), triton_rope._freq_table),
            (TritonRoPEOp(), triton_rope._freq_table),
        ]
        for index, (op, cache) in enumerate(cache_cases):
            cache.cache_clear()
            with torch.inference_mode():
                op.forward(x, positions, theta=THETA)
            train_x = x.clone().requires_grad_(True)
            out = op.forward(train_x, positions, theta=THETA)
            out.backward(grad_out)
            assert train_x.grad is not None, f"training failed after inference cache {index}"

    @pytest.mark.parametrize(
        "angle_form,layout",
        [("inverse", "auto"), ("inverse", "bhsd"), ("divide", "bhsd")],
    )
    def test_flattened_rows_with_1d_positions_match_4d(self, angle_form, layout):
        from rl_engine.backends.shared.triton.rope.rope import TritonRoPEOp

        device = torch.device("cuda")
        positions = torch.arange(16, device=device)
        x_4d = torch.randn(3, 2, 16, 128, device=device, dtype=torch.bfloat16)
        x_flat = x_4d.reshape(3 * 2 * 16, 128)
        grad_out = torch.randn_like(x_4d)
        op = TritonRoPEOp(angle_form=angle_form, layout=layout)
        out_4d = op.forward(x_4d, positions, theta=THETA)
        out_flat = op.forward(x_flat, positions, theta=THETA)
        _assert_same_bytes(out_flat.reshape(x_4d.shape), out_4d, "flat forward")

        x_4d_grad = x_4d.clone().requires_grad_(True)
        out_4d_grad = op.forward(x_4d_grad, positions, theta=THETA)
        out_4d_grad.backward(grad_out)
        assert x_4d_grad.grad is not None
        x_flat_grad = x_flat.clone().requires_grad_(True)
        out_flat_grad = op.forward(x_flat_grad, positions, theta=THETA)
        out_flat_grad.backward(grad_out.reshape_as(x_flat))
        assert x_flat_grad.grad is not None
        _assert_same_bytes(x_flat_grad.grad.reshape(x_4d.shape), x_4d_grad.grad, "flat grad")

    def test_invalid_options_and_shapes_raise(self):
        from rl_engine.backends.shared.triton.rope.rope import TritonRoPEOp

        with pytest.raises(ValueError, match="angle_form"):
            TritonRoPEOp(angle_form="bad")
        with pytest.raises(ValueError, match="layout"):
            TritonRoPEOp(layout="bad")
        with pytest.raises(ValueError, match="explicit layout"):
            TritonRoPEOp(angle_form="divide")
        x = torch.randn(1, 4, 2, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        wrong_positions = torch.arange(5, device="cuda").unsqueeze(0)
        with pytest.raises(ValueError, match="incompatible"):
            TritonRoPEOp(angle_form="divide", layout="bshd").forward(
                x, wrong_positions, theta=THETA
            )
        with pytest.raises(ValueError, match="angle_form"):
            TritonRoPEOp().forward(x, wrong_positions, angle_form="bad")
