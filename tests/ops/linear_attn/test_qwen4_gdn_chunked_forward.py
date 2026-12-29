# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""QW4-16: compare both token outputs and complete recurrent banks."""

from dataclasses import replace
from importlib import import_module
from unittest.mock import patch

import pytest
import torch

from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn import qwen4_gdn_chunked_forward
from rl_engine.reference.linear_attn import gated_delta_rule_sequence

op = import_module("rl_engine.ops.linear_attn.qwen4_gdn_chunked_forward")


def _bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    if actual.numel():
        assert torch.equal(
            actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
        )


def _case(contract, dtype, state_dtype, tokens=18):
    rng = torch.Generator().manual_seed(923)
    h, hv = contract.num_k_heads, contract.num_v_heads
    k, v = contract.key_dim, contract.value_dim

    def rand(*shape):
        return torch.randn(*shape, generator=rng) * 0.2

    return [
        rand(2 * h * k + hv * v, tokens).T.to(dtype),
        rand(tokens, hv).to(dtype),
        rand(tokens, hv).to(dtype),
        rand(hv),
        rand(hv),
        rand(6, hv, k, v).transpose(-1, -2).to(state_dtype),
        torch.tensor([4, 1, 0, 5, 2], dtype=torch.int32),
        torch.tensor([0, 6, 6, 10, 13, tokens], dtype=torch.int32),
    ]


def _padded(contract, dtype, state_dtype):
    args = _case(contract, dtype, state_dtype)
    # Left, interior and right padding, an empty sequence and an all-padding one.
    mask = torch.ones(18, dtype=torch.bool)
    mask[[0, 3, 9, 10, 11, 12]] = False
    for x in args[:3]:
        x[~mask] = float("nan")
    compact = [x[mask] for x in args[:3]] + args[3:7] + [torch.tensor([0, 4, 4, 7, 7, 12])]
    return args, mask, compact


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("size", [1, 2, 3, 5, 64])
def test_padded_training_and_prefill(dtype, state_dtype, size):
    c = GDNContract(2, 4, 33, 5, scale=33**-0.5)
    args, mask, compact = _padded(c, dtype, state_dtype)
    before = [x.clone() for x in args]
    expected, final = gated_delta_rule_sequence(*compact, contract=c)
    out, bank = qwen4_gdn_chunked_forward(*args, contract=c, chunk_size=size, valid_mask=mask)
    _bits(out[mask], expected)
    _bits(out[~mask], torch.zeros_like(out[~mask]))
    _bits(bank, final)
    assert bank.data_ptr() != args[5].data_ptr()
    for x, old in zip(args, before, strict=True):
        _bits(x, old)


def test_chunk_size_limits_each_live_sequence():
    # Equality alone would also pass if an implementation ignored chunk_size.

    c = GDNContract(2, 4, 7, 5, scale=7**-0.5)
    args, mask, _ = _padded(c, torch.float32, torch.float32)
    with patch.object(op, "_certify", wraps=op._certify) as launch:
        qwen4_gdn_chunked_forward(*args, contract=c, valid_mask=mask, chunk_size=2)
    # Valid lengths 5, 4, 3. Only the first sequence needs a third chunk.
    assert [call.args[6] for call in launch.call_args_list] == [
        [0, 2, 4, 6],
        [0, 2, 4, 5],
        [0, 1],
    ]


@pytest.mark.parametrize("size", [63, 64, 65, 128])
def test_masked_tile_boundaries_and_strided_metadata(size):
    c = GDNContract(2, 4, 7, 3, scale=7**-0.5)
    args = _case(c, torch.bfloat16, torch.float32, tokens=259)
    args[-1] = torch.tensor([0, 68, 68, 99, 131, 259], dtype=torch.int32)
    args[6:] = [x.repeat_interleave(2)[::2] for x in args[6:]]
    mask = torch.ones(259, dtype=torch.bool)
    mask[[0, 63, 65, 98, 131, 195, 258]] = False
    for x in args[:3]:
        x[~mask] = float("nan")
    compact = [x[mask] for x in args[:3]] + args[3:7] + [torch.tensor([0, 65, 65, 95, 127, 252])]
    expected, final = gated_delta_rule_sequence(*compact, contract=c)
    out, bank = qwen4_gdn_chunked_forward(*args, contract=c, chunk_size=size, valid_mask=mask)
    _bits(out[mask], expected)
    _bits(out[~mask], torch.zeros_like(out[~mask]))
    _bits(bank, final)


@pytest.fixture(params=["cpu", "cuda", "triton"])
def provider(request):
    if request.param == "cpu":
        return "cpu", "torch"
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA")
    if request.param == "triton":
        return "cuda", "triton"
    return "cuda", "torch"


def _affected_triton(backend, dtype, state_dtype):
    if backend != "triton" or dtype == torch.float32 or state_dtype != torch.float32:
        return False
    import triton

    return triton.__version__.split("+")[0] == "3.3.1"


@pytest.mark.ws1
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qwen4_prefill_continuation_matches_full_training_forward(provider, dtype):
    device, backend = provider
    if device == "cuda" and dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires native BF16")
    c = GDNContract(16, 32, 128, 128, scale=128**-0.5)
    args = _case(c, dtype, torch.float32, tokens=34)
    # One-hot Q and K, unit V, empty bank and beta=1/2 give a known first
    # output. Chunk equivalence alone cannot detect a shared recurrence error.
    args[0][0, :4096] = 0
    args[0][0, :4096:128] = 1
    args[0][0, 4096:] = 1
    args[2][0].zero_()
    args[5][0].zero_()
    args[6:] = [torch.tensor([0]), torch.tensor([0, 34])]
    args[:-1] = [x.to(device) for x in args[:-1]]
    if _affected_triton(backend, dtype, torch.float32):
        with pytest.raises(ValueError, match="Triton 3.3.1"):
            qwen4_gdn_chunked_forward(*args, contract=c, chunk_size=32, backend=backend)
        return
    full, bank = qwen4_gdn_chunked_forward(*args, contract=c, chunk_size=32, backend=backend)
    first = torch.full_like(full[0], 0.5 * c.scale / (1 + 1e-6))
    torch.testing.assert_close(full[0], first, rtol=1e-5, atol=0)
    if device == "cpu":
        expected, final = gated_delta_rule_sequence(*args, contract=c)
        _bits(full, expected)
        _bits(bank, final)

    def prefill(start, end, state, size):
        return qwen4_gdn_chunked_forward(
            *(x[start:end] for x in args[:3]),
            *args[3:5],
            state,
            args[6],
            torch.tensor([0, end - start]),
            contract=c,
            chunk_size=size,
            backend=backend,
        )

    prefix, carry = prefill(0, 9, args[5], 4)
    suffix, last = prefill(9, 34, carry, 7)
    _bits(torch.cat((prefix, suffix)), full)
    _bits(last, bank)


def test_packed_sample_is_identical_in_isolation():
    c = GDNContract(1, 2, 7, 3, scale=0.25, use_qk_l2norm=False)
    args = _case(c, torch.float32, torch.bfloat16)
    packed, bank = qwen4_gdn_chunked_forward(*args, contract=c, chunk_size=3)
    for seq, (start, end) in enumerate([(0, 6), (6, 6), (6, 10), (10, 13), (13, 18)]):
        slot = args[6][seq].item()
        alone, single = qwen4_gdn_chunked_forward(
            *(x[start:end] for x in args[:3]),
            *args[3:5],
            args[5][slot : slot + 1],
            torch.tensor([0]),
            torch.tensor([0, end - start]),
            contract=c,
            chunk_size=2,
        )
        _bits(packed[start:end], alone)
        _bits(bank[slot], single[0])


@pytest.mark.parametrize("bounds", [[0], [0, 0, 0], [0, 3, 5]])
def test_no_valid_tokens(bounds):
    c = GDNContract(1, 2, 7, 3, scale=0.25)
    args = _case(c, torch.float32, torch.bfloat16, tokens=bounds[-1])
    args[6:] = [torch.arange(len(bounds) - 1), torch.tensor(bounds)]
    mask = torch.zeros(bounds[-1], dtype=torch.bool)
    out, bank = qwen4_gdn_chunked_forward(*args, contract=c, valid_mask=mask, chunk_size=1)
    _bits(out, torch.zeros(bounds[-1], 2, 3))
    _bits(bank, args[5])
    assert bank.data_ptr() != args[5].data_ptr()


@pytest.mark.parametrize("size", [0, -1, True, 1.5])
def test_bad_chunk_size(size):
    c = GDNContract(1, 2, 7, 3, scale=0.25)
    with pytest.raises(ValueError, match="chunk_size"):
        qwen4_gdn_chunked_forward(
            *_case(c, torch.float32, torch.float32), contract=c, chunk_size=size
        )


def test_invalid_calls_fail_before_skipping_padding():
    c = GDNContract(1, 2, 7, 3, scale=0.25)
    args = _case(c, torch.float32, torch.float32)

    def call(**kwargs):
        return qwen4_gdn_chunked_forward(*args, contract=c, chunk_size=3, **kwargs)

    for mask in (torch.zeros(18), torch.ones(17, dtype=torch.bool)):
        with pytest.raises(ValueError, match="valid_mask"):
            call(valid_mask=mask)
    with pytest.raises(ValueError, match="CUDA"):
        call(backend="triton")
    for name in ("unknown", "triton_training", "wy_fp32"):
        with pytest.raises(ValueError, match="backend"):
            call(backend=name)
    args[0].requires_grad_()
    with pytest.raises(NotImplementedError, match="forward only"):
        call()
    with torch.no_grad():
        call()
    args[6][1] = 0
    with pytest.raises(ValueError, match="indices"):
        call(valid_mask=torch.zeros(18, dtype=torch.bool))


@pytest.mark.ws1
@pytest.mark.parametrize(
    "dtype,state_dtype",
    [
        (torch.float32, torch.float32),
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.bfloat16, torch.bfloat16),
    ],
)
def test_chunk_and_padding_invariance(provider, dtype, state_dtype):
    device, backend = provider
    if device == "cuda" and dtype == torch.bfloat16 and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires native BF16")
    c = GDNContract(16, 32, 128, 128, scale=128**-0.5)
    args, mask, compact = _padded(c, dtype, state_dtype)
    golden, final = gated_delta_rule_sequence(*compact, contract=c)

    def on_device(xs):
        return [x.to(device) for x in xs[:-1]] + [xs[-1]]

    if backend == "triton":
        from rl_engine.ops.linear_attn import gated_delta_rule_recurrent

        if _affected_triton(backend, dtype, state_dtype):
            with pytest.raises(ValueError, match="Triton 3.3.1"):
                qwen4_gdn_chunked_forward(
                    *on_device(args), contract=c, chunk_size=2, valid_mask=mask, backend=backend
                )
            return
        expected, bank = gated_delta_rule_recurrent(*on_device(compact), contract=c)
    elif device == "cpu":
        expected, bank = golden, final
    else:
        expected, bank = qwen4_gdn_chunked_forward(*on_device(compact), contract=c, chunk_size=64)

    # Cross-device accuracy follows #919. Regrouping on one device must be bitwise.
    bf16 = state_dtype == torch.bfloat16
    rtol, atol = {
        torch.float32: (1e-5, 1e-6),
        torch.float16: (1e-3, 1e-5),
        torch.bfloat16: (2**-6, 1e-3) if bf16 else (2**-7, 1e-4),
    }[dtype]
    torch.testing.assert_close(
        expected.cpu().float(),
        golden.float(),
        rtol=rtol,
        atol=atol,
    )
    torch.testing.assert_close(
        bank.cpu().float(),
        final.float(),
        rtol=2**-7 if bf16 else 1e-5,
        atol=1e-3 if bf16 else 1e-6,
    )
    device_args = on_device(args)
    for size in (1, 2, 3, 64):
        y, result = qwen4_gdn_chunked_forward(
            *device_args, contract=c, chunk_size=size, valid_mask=mask, backend=backend
        )
        _bits(y[mask], expected)
        _bits(y[~mask], torch.zeros_like(y[~mask]))
        _bits(result, bank)
        _bits(device_args[5].cpu(), args[5])


@pytest.mark.parametrize("normalize", [True, False])
def test_wy_solves_all_temporal_blocks_together(normalize):
    c = GDNContract(2, 4, 7, 3, scale=0.5, use_qk_l2norm=normalize)
    args = _case(c, torch.float32, torch.float32)
    args[1][2] = 1000  # A zero decay must not poison later interval products.
    args[6:] = [torch.tensor([3, 0, 4]), torch.tensor([0, 7, 9, 18])]
    expected, final = gated_delta_rule_sequence(*args, contract=c)
    with patch.object(
        torch.linalg, "solve_triangular", wraps=torch.linalg.solve_triangular
    ) as solve:
        y, bank = qwen4_gdn_chunked_forward(*args, contract=c, chunk_size=4)
    # 2 + 1 + 3 independent blocks. W and U share one factorization.
    assert solve.call_count == 1
    assert solve.call_args.args[0].shape == (6, 4, 4, 4)
    assert solve.call_args.args[1].shape == (6, 4, 4, 10)
    _bits(y, expected)
    _bits(bank, final)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_wy_exact_block_checks_all_tokens_in_one_sweep(state_dtype):

    c = GDNContract(1, 1, 8, 1, scale=1.0, use_qk_l2norm=False)
    x = torch.cat((torch.eye(8), torch.eye(8), torch.ones(8, 1)), 1)
    args = [
        x,
        torch.zeros(8, 1),
        torch.zeros(8, 1),
        torch.zeros(1),
        torch.zeros(1),
        torch.zeros(1, 1, 1, 8, dtype=state_dtype),
        torch.tensor([0]),
        torch.tensor([0, 8]),
    ]
    expected, final = gated_delta_rule_sequence(*args, contract=c)
    with (
        patch.object(
            torch.linalg, "solve_triangular", wraps=torch.linalg.solve_triangular
        ) as solve,
        patch.object(op, "_local_equations", wraps=op._local_equations) as launch,
    ):
        y, bank = qwen4_gdn_chunked_forward(*args, contract=c, chunk_size=8)
    assert solve.call_count == 1
    assert solve.call_args.args[0].shape == (2, 1, 4, 4)
    assert launch.call_count == 2
    for call in launch.call_args_list:
        _bits(call.args[-1], torch.arange(5))
    _bits(y, expected)
    _bits(bank, final)


def test_two_tokens_expose_hidden_fp32_rounding():
    c = GDNContract(1, 1, 1, 1, scale=1.0, use_qk_l2norm=False)
    args = [
        torch.tensor([[1.0, 1.0, 2**-24], [1.0, 1.0, 0.0]]),
        torch.zeros(2, 1),
        torch.zeros(2, 1),
        torch.zeros(1),
        torch.zeros(1),
        torch.ones(1, 1, 1, 1),
        torch.tensor([0]),
        torch.tensor([0, 2]),
    ]
    expected, final = gated_delta_rule_sequence(*args, contract=c)
    assert final.item() == 2**-4 + 2**-27
    y, bank = qwen4_gdn_chunked_forward(*args, contract=c, chunk_size=2)
    _bits(y, expected)
    _bits(bank, final)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
def test_wy_corrupted_interior_state_requires_parallel_correction(state_dtype):

    c = GDNContract(1, 1, 8, 1, scale=1.0, use_qk_l2norm=False)
    x = torch.cat((torch.eye(8), torch.eye(8), torch.ones(8, 1)), 1).repeat(2, 1)
    args = [
        x,
        torch.zeros(16, 1),
        torch.zeros(16, 1),
        torch.zeros(1),
        torch.zeros(1),
        torch.zeros(2, 1, 1, 8, dtype=state_dtype),
        torch.tensor([1, 0]),
        torch.tensor([0, 8, 16]),
    ]
    expected, final = gated_delta_rule_sequence(*args, contract=c)
    predict = op._wy_inputs

    def perturb(*inputs):
        prev = predict(*inputs)
        prev[2, 0, 0, 2] = 1
        return prev

    with (
        patch.object(op, "_wy_inputs", side_effect=perturb),
        patch.object(op, "_local_equations", wraps=op._local_equations) as launch,
    ):
        y, bank = qwen4_gdn_chunked_forward(*args, contract=c, chunk_size=8)
    assert launch.call_count > 2
    assert len(launch.call_args_list[0].args[0]) == 8
    for call in launch.call_args_list:
        _bits(call.args[-1], torch.arange(len(call.args[0]) + 1))
    _bits(y, expected)
    _bits(bank, final)


@pytest.mark.parametrize("size", [1, 7, 64, 65])
def test_wy_carry_across_windows(size):
    c = GDNContract(2, 4, 7, 3, scale=7**-0.5)
    args = _case(c, torch.float32, torch.float32, tokens=259)
    args[-1] = torch.tensor([0, 65, 65, 99, 131, 259])
    expected, final = gated_delta_rule_sequence(*args, contract=c)
    y, bank = qwen4_gdn_chunked_forward(*args, contract=c, chunk_size=size)
    _bits(y, expected)
    _bits(bank, final)


@pytest.mark.ws1
@pytest.mark.parametrize(
    "profile,state_dtype",
    [
        ("vllm_decode_v1", torch.float32),
        ("vllm_decode_v1", torch.bfloat16),
        ("train_fp32_v1", torch.float32),
    ],
)
def test_qw4_17_real_decode_handoff_and_isolation(profile, state_dtype):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA")
    from rl_engine.ops import linear_attn as ops

    if _affected_triton("triton", torch.bfloat16, state_dtype):
        pytest.skip("Triton 3.3.1 mixed-precision recurrence is unqualified")
    c = GDNContract(16, 32, 128, 128, scale=128**-0.5, profile=profile)
    args, mask, compact = _padded(c, torch.bfloat16, state_dtype)
    gpu = [x.cuda() for x in args[:-1]] + args[-1:]
    packed, bank = qwen4_gdn_chunked_forward(
        *gpu, contract=c, chunk_size=3, valid_mask=mask, backend="triton"
    )
    _bits(packed[~mask], torch.zeros_like(packed[~mask]))
    real = packed[mask]
    local = torch.zeros(1, device="cuda", dtype=torch.long)

    def decode(inputs, t, carry):
        return ops.gated_delta_rule_decode_(
            *(x[t : t + 1] for x in inputs), *gpu[3:5], carry, local, contract=c
        )

    # Compare each request in a different slot with independent, in-place decode.
    for i, (start, end) in enumerate([(0, 4), (4, 4), (4, 7), (7, 7), (7, 12)]):
        slot = int(args[6][i])
        seed = gpu[5][slot : slot + 1].contiguous()
        initial = seed.clone()
        inputs = [x[start:end].cuda().contiguous() for x in compact[:3]]

        for t in range(end - start):
            _bits(decode(inputs, t, initial), real[start + t : start + t + 1])
        _bits(initial[0], bank[slot])
        if start < end:
            prefix, carry = qwen4_gdn_chunked_forward(
                *(x[:-1] for x in inputs),
                *gpu[3:5],
                seed,
                local,
                torch.tensor([0, end - start - 1]),
                contract=c,
                chunk_size=2,
                backend="triton",
            )
            _bits(prefix, real[start : end - 1])
            _bits(decode(inputs, end - start - 1, carry), real[end - 1 : end])
            _bits(carry, initial)


@pytest.mark.ws1
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qw4_18_public_training_forward(dtype):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA")
    from rl_engine.ops.linear_attn import qwen4_gdn_backward as train

    c = GDNContract(16, 32, 128, 128, scale=128**-0.5, profile="train_fp32_v1")
    args, mask, compact = _padded(c, dtype, torch.float32)
    args[1][1, 0], compact[1][0, 0] = -18, -18
    args[3][0] = 18
    args[4][0] = 0
    expected, final = train.qwen4_gdn(
        *(x.cuda() for x in compact[:-1]), compact[-1], contract=c, gradient_policy=train.POLICY
    )
    gpu = [x.cuda() for x in args[:-1]] + args[-1:]
    for size in (1, 3, 64):
        y, bank = qwen4_gdn_chunked_forward(
            *gpu, contract=c, chunk_size=size, valid_mask=mask, backend="triton"
        )
        _bits(y[mask], expected)
        _bits(y[~mask], torch.zeros_like(y[~mask]))
        _bits(bank, final)
    gpu[5] = gpu[5].bfloat16()
    with pytest.raises(ValueError, match="FP32 recurrent state"):
        qwen4_gdn_chunked_forward(*gpu, contract=c, chunk_size=3, backend="triton")


@pytest.mark.ws1
def test_training_packed_requests_fit_grid_y():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA")
    from rl_engine.ops.linear_attn import qwen4_gdn_backward as train

    # Exercise multiple compact batches with nontrivial head count.
    c = GDNContract(1, 512, 8, 4, scale=8**-0.5, profile="train_fp32_v1")
    args = _case(c, torch.float32, torch.float32, tokens=128)
    args[5:] = [torch.zeros(32, 512, 4, 8), torch.arange(32), torch.arange(0, 129, 4)]
    gpu = [x.cuda().contiguous() for x in args[:-1]] + args[-1:]
    expected, final = train.qwen4_gdn(*gpu, contract=c, gradient_policy=train.POLICY)
    y, bank = qwen4_gdn_chunked_forward(*gpu, contract=c, chunk_size=4, backend="triton")
    _bits(y, expected)
    _bits(bank, final)


@pytest.mark.ws1
@pytest.mark.parametrize(
    "profile,state_dtype",
    [
        ("vllm_decode_v1", torch.float32),
        ("vllm_decode_v1", torch.bfloat16),
        ("train_fp32_v1", torch.float32),
    ],
)
def test_packed_multitile_matches_provider(profile, state_dtype):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("requires native BF16")
    c = GDNContract(16, 32, 128, 128, scale=128**-0.5, profile=profile)
    args = _case(c, torch.bfloat16, state_dtype, tokens=259)
    bounds = [0, 65, 65, 99, 131, 259]
    gpu = [x.cuda().contiguous() for x in args[:-1]] + [torch.tensor(bounds)]
    if profile == "train_fp32_v1":
        from rl_engine.ops.linear_attn import qwen4_gdn_backward as train

        expected, final = train.qwen4_gdn(*gpu, contract=c, gradient_policy=train.POLICY)
    else:
        from rl_engine.ops import linear_attn as ops

        if _affected_triton("triton", torch.bfloat16, state_dtype):
            pytest.skip("Triton 3.3.1 mixed-precision recurrence is unqualified")
        final = gpu[5].clone()
        outputs = []
        for i, (start, end) in enumerate(zip(bounds[:-1], bounds[1:], strict=True)):
            for t in range(start, end):
                outputs.append(
                    ops.gated_delta_rule_decode_(
                        *(x[t : t + 1] for x in gpu[:3]),
                        *gpu[3:5],
                        final,
                        gpu[6][i : i + 1],
                        contract=c,
                    )
                )
        expected = torch.cat(outputs)
    for size in (1, 4, 7, 17, 32, 64, 65, 128):
        y, bank = qwen4_gdn_chunked_forward(*gpu, contract=c, chunk_size=size, backend="triton")
        _bits(y, expected)
        _bits(bank, final)


@pytest.mark.ws1
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "profile,state_dtype",
    [
        ("vllm_decode_v1", torch.float32),
        ("vllm_decode_v1", torch.bfloat16),
        ("train_fp32_v1", torch.float32),
    ],
)
def test_fused_wy_matches_provider(profile, state_dtype, dtype):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA")
    import triton

    if torch.cuda.get_device_capability() != (9, 0) or triton.__version__ not in ("3.4.0", "3.8.0"):
        pytest.skip("requires qualified SM90 Triton build")
    from rl_engine.ops.linear_attn import gated_delta_rule_recurrent

    c = GDNContract(16, 32, 128, 128, scale=128**-0.5, profile=profile)
    args = _case(c, dtype, state_dtype, tokens=151)
    mask = torch.ones(151, dtype=torch.bool)
    mask[[0, 3, 9, 10, 11, 12, 47, 150]] = False
    for x in args[:3]:
        x[~mask] = float("nan")
    # Reset one head, keep another close to identity, and exercise repeated
    # fixed points as well as ordinary inputs requiring every correction.
    args[1][mask, 0] = 1000
    args[1][mask, 1] = -1000
    args[2][mask, 1] = -1000
    args[5][4, 1].fill_(-0.0)
    gpu = [x.cuda() for x in args[:-1]] + args[-1:]
    seed = gpu[5].clone()
    compact = [x[mask].cuda() for x in args[:3]] + gpu[3:7] + [torch.tensor([0, 4, 4, 7, 7, 143])]
    if profile == "train_fp32_v1":
        from rl_engine.ops.linear_attn.qwen4_gdn_backward import POLICY, qwen4_gdn

        expected, final = qwen4_gdn(*compact, contract=c, gradient_policy=POLICY)
    else:
        expected, final = gated_delta_rule_recurrent(*compact, contract=c)
    with patch.object(op, "_wy_window", side_effect=AssertionError("unexpected generic solve")):
        for size in (1, 2, 3, 4, 7, 8, 9, 17, 63, 64, 65, 128):
            y, bank = qwen4_gdn_chunked_forward(
                *gpu,
                contract=c,
                chunk_size=size,
                valid_mask=mask,
                backend="triton",
            )
            _bits(y[mask], expected)
            _bits(y[~mask], torch.zeros_like(y[~mask]))
            _bits(bank, final)
            _bits(gpu[5], seed)

        # Isolate the last sequence and split inside a tile. Its returned slot
        # must suffice for the unmodified provider to complete the request.
        def isolated(start, end, bank):
            return [
                *(x[start:end] for x in compact[:3]),
                *compact[3:5],
                bank,
                gpu[6][-1:],
                torch.tensor([0, end - start]),
            ]

        if state_dtype == torch.bfloat16:
            # The isolated 136-token request has only full groups, unlike
            # its packed counterpart. Both must produce the same stored bits.
            aligned, aligned_bank = qwen4_gdn_chunked_forward(
                *isolated(7, 143, seed), contract=c, chunk_size=64, backend="triton"
            )
            _bits(aligned, expected[7:])
            _bits(aligned_bank[2], final[2])

        prefix, carry = qwen4_gdn_chunked_forward(
            *isolated(7, 72, seed),
            contract=c,
            chunk_size=64,
            backend="triton",
        )
        rest = isolated(72, 143, carry)
        if profile == "train_fp32_v1":
            suffix, last = qwen4_gdn(*rest, contract=c, gradient_policy=POLICY)
        else:
            suffix, last = gated_delta_rule_recurrent(*rest, contract=c)
        _bits(torch.cat((prefix, suffix)), expected[7:])
        _bits(last[2], final[2])
        _bits(last[:2], seed[:2])
        _bits(last[3:], seed[3:])


@pytest.mark.ws1
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("k", [32, 128])
def test_train_profile_matches_qw4_17_and_qw4_18(dtype, k):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA")
    from rl_engine.ops.linear_attn import gated_delta_rule_decode_, gated_delta_rule_recurrent
    from rl_engine.ops.linear_attn.qwen4_gdn_backward import POLICY, qwen4_gdn_training

    # Exercise the generic WY verifier and the SM90 kernel. The -18
    # gate makes log(1+exp(x)) and log1p(exp(x)) observably different.
    c = GDNContract(16, 32, k, k, scale=k**-0.5, profile="train_fp32_v1")
    args = _case(c, dtype, torch.float32, tokens=35)
    args[1][:, 0] = -18
    args[3][0] = 18
    args[4][0] = 0
    args[6:] = [torch.tensor([3]), torch.tensor([0, 35])]
    gpu = [x.cuda().contiguous() for x in args[:-1]] + args[-1:]
    gpu[3:5] = [t.bfloat16() for t in gpu[3:5]]
    wide = [*gpu[:3], *(t.float() for t in gpu[3:5]), *gpu[5:]]
    expected, final = qwen4_gdn_training(*wide, contract=c, gradient_policy=POLICY)
    prefill, bank = gated_delta_rule_recurrent(*gpu, contract=c)
    _bits(prefill, expected)
    _bits(bank, final)
    serving, _ = gated_delta_rule_recurrent(*gpu, contract=replace(c, profile="vllm_decode_v1"))
    assert not torch.equal(serving, expected)
    for size in (1, 7, 32, 64):
        y, bank = qwen4_gdn_chunked_forward(*gpu, contract=c, backend="triton", chunk_size=size)
        _bits(y, expected)
        _bits(bank, final)
    start = 31
    prefix, bank = qwen4_gdn_chunked_forward(
        *(x[:start] for x in gpu[:3]),
        *gpu[3:7],
        torch.tensor([0, start]),
        contract=c,
        backend="triton",
        chunk_size=7,
    )
    _bits(prefix, expected[:start])
    for pos in range(start, 35):
        step = gated_delta_rule_decode_(
            *(x[pos : pos + 1] for x in gpu[:3]), *gpu[3:5], bank, gpu[6], contract=c
        )
        _bits(step, expected[pos : pos + 1])
    _bits(bank, final)


@pytest.mark.ws1
@pytest.mark.parametrize(
    "profile,sd,slow",
    [
        ("train_fp32_v1", torch.float32, True),
        ("vllm_decode_v1", torch.float32, True),
        ("vllm_decode_v1", torch.bfloat16, True),
        ("vllm_decode_v1", torch.bfloat16, False),
    ],
)
def test_wy_groups_are_live_through_decode(profile, sd, slow):
    """Inspect dense and zero-key groups before handing off to decode."""
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA")
    import triton

    if torch.cuda.get_device_capability() != (9, 0) or triton.__version__ not in ("3.4.0", "3.8.0"):
        pytest.skip("requires qualified SM90 Triton build")
    from rl_engine.backends.shared.triton.linear_attn import qwen4_gdn_chunked_forward as kernel
    from rl_engine.ops.linear_attn import gated_delta_rule_decode_, gated_delta_rule_recurrent

    c = GDNContract(16, 32, 128, 128, scale=128**-0.5, profile=profile)
    args = _case(c, torch.bfloat16, sd, tokens=2050)
    if slow:
        args[1].fill_(-8)
        args[3].zero_()
        args[4].zero_()
    # A zero key yields identical predictions on one head. Dense keys on
    # the other heads exercise both corrections and accepted projections.
    args[0][:, 2048:2176] = 0
    args[5][:, 0:2] = 0
    gpu = [x.cuda() for x in args[:6]]
    slot = torch.tensor([2], device="cuda")
    full, final = gated_delta_rule_recurrent(*gpu, slot, torch.tensor([0, 2050]), contract=c)
    trace = {}
    launch = kernel.run
    with patch.object(kernel, "run", side_effect=lambda *a: launch(*a, trace=trace)) as spy:
        y, bank = qwen4_gdn_chunked_forward(
            *(x[:-1] for x in gpu[:3]),
            *gpu[3:],
            slot,
            torch.tensor([0, 2049]),
            contract=c,
            chunk_size=64,
            backend="triton",
        )
    spy.assert_called_once()
    groups = trace["groups"]
    assert (groups[:2048:4] // 4 == 4).all()
    assert not groups[:2048].view(512, 4, -1)[:, 1:].any()
    assert (groups[-1] == 4).all()
    repairs = groups[:2048:4] % 4
    assert not repairs[:, :2].any()
    dense = repairs[:, 2:]
    if sd == torch.bfloat16:
        # BF16 certifies the third input before advancing to the fourth.
        # Both acceptance and repair must occur on dense heads.
        assert not (dense & 2).any()
        assert (dense == 1).any()
        assert (dense == 0).float().mean() > (0.9997 if slow else 0.999)
    else:
        assert (dense & 1).any() and (dense & 2).any()
    _bits(y, full[:-1])
    step = gated_delta_rule_decode_(*(x[-1:] for x in gpu[:3]), *gpu[3:5], bank, slot, contract=c)
    _bits(step, full[-1:])
    _bits(bank, final)


@pytest.mark.parametrize("target", ["training", "rollout"])
def test_registry_pins_cuda_chunked_forward(target):
    from rl_engine.runtime.registry import KernelRegistry
    from rl_engine.runtime.semantic_registry import OperatorRequirements, OperatorResolutionError

    session = KernelRegistry().semantic.session()

    def resolve(device="cuda", world_size=1):
        return session.resolve(
            semantic_op="qwen4_gdn_chunked_forward",
            requested_backend="rlkernel.gdn.chunked.triton",
            target=target,
            requirements=OperatorRequirements(
                device=device, dtype="bfloat16", topology={"world_size": world_size}
            ),
        )

    with pytest.raises(OperatorResolutionError):
        resolve(device="cpu")
    with pytest.raises(OperatorResolutionError):
        resolve(world_size=2)
    call = session.instantiate(resolve())
    profile = "train_fp32_v1" if target == "training" else "vllm_decode_v1"
    c = GDNContract(16, 32, 128, 128, scale=128**-0.5, profile=profile)
    args = _case(c, torch.bfloat16, torch.float32)
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        call(*args, contract=c, chunk_size=7)
    if torch.cuda.is_available() and torch.version.hip is None:
        from rl_engine.ops.linear_attn import gated_delta_rule_recurrent

        gpu = [x.cuda() for x in args[:-1]] + [args[-1]]
        y, bank = call(*gpu, contract=c, chunk_size=7)
        expected, final = gated_delta_rule_recurrent(*gpu, contract=c)
        _bits(y, expected)
        _bits(bank, final)
