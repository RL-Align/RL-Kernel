# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Bitwise checks of the single-launch attention and RoPE paths against the paths they replace."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability()[0] != 9,
    reason="strict CUDA fast paths require an SM90 GPU",
)

LENGTHS = [57, 640, 57, 1031, 3, 640, 640, 2900, 128, 129]
Q_HEADS, KV_HEADS, HEAD_DIM = 8, 2, 128


def _random(*shape, seed):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, generator=generator)


def _bits(value):
    return value.view(torch.int16) if value.element_size() == 2 else value.view(torch.int32)


def _assert_same_bits(actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    mismatches = int((_bits(actual) != _bits(expected)).sum())
    assert mismatches == 0, f"{mismatches} of {actual.numel()} values differ"


def test_packed_varlen_attention_matches_grouped_launches():
    pytest.importorskip("flash_attn.cute.interface")
    from rl_engine.backends.cuda.attention.strict_runtime import StrictCUDAAttentionRuntime
    from rl_engine.contracts.operators.attention import AttentionRole
    from rl_engine.integrations.common.operators import _dense_attention_contract

    scale = HEAD_DIM**-0.5
    offsets = [0]
    for length in LENGTHS:
        offsets.append(offsets[-1] + length)
    qkv = _random(offsets[-1], Q_HEADS + 2 * KV_HEADS, HEAD_DIM, seed=1234)
    dout = _random(offsets[-1], Q_HEADS, HEAD_DIM, seed=5)
    runtime = StrictCUDAAttentionRuntime()

    grouped_qkv = qkv.clone().requires_grad_()
    parts = grouped_qkv.split([Q_HEADS, KV_HEADS, KV_HEADS], dim=1)
    outputs, lses = [None] * len(LENGTHS), [None] * len(LENGTHS)
    for length in sorted(set(LENGTHS)):
        indices = [i for i, value in enumerate(LENGTHS) if value == length]
        ready = [
            torch.stack([x[offsets[i] : offsets[i + 1]].permute(1, 0, 2) for i in indices])
            for x in parts
        ]
        positions = torch.arange(length, device="cuda").repeat(len(indices), 1)
        result = runtime.forward_with_lse(
            *ready,
            contract=_dense_attention_contract(
                ready[0],
                ready[1],
                role=AttentionRole.TRAIN,
                causal=True,
                tp_rank=0,
                tp_world_size=1,
            ),
            causal=True,
            scale=scale,
            cp_world_size=1,
            query_position_ids=positions,
            key_position_ids=positions,
        )
        out = result.out.permute(0, 2, 1, 3).contiguous()
        for batch, index in enumerate(indices):
            outputs[index], lses[index] = out[batch], result.lse[batch]
    grouped = torch.cat(outputs)
    grouped.backward(dout)

    packed_qkv = qkv.clone().requires_grad_()
    packed = runtime.forward_packed_with_lse(
        *packed_qkv.split([Q_HEADS, KV_HEADS, KV_HEADS], dim=1),
        cu_seqlens=torch.tensor(offsets, dtype=torch.int32, device="cuda"),
        max_seqlen=max(LENGTHS),
        causal=True,
        scale=scale,
    )
    packed.out.backward(dout)

    _assert_same_bits(packed.out, grouped)
    for index, lse in enumerate(lses):
        _assert_same_bits(packed.lse[:, offsets[index] : offsets[index + 1]], lse)
    _assert_same_bits(packed_qkv.grad, grouped_qkv.grad)
    assert packed.provenance["core_launch_count"] == 1


@pytest.mark.parametrize("tokens", [1, 7, 128, 2048])
@pytest.mark.parametrize("strided", [False, True])
def test_rope_pair_matches_the_per_call_table(tokens, strided):
    from rl_engine.backends.cuda.rope.rope import RoPESM90Op

    op = RoPESM90Op()
    qkv = _random(tokens, (Q_HEADS + 2 * KV_HEADS) * HEAD_DIM, seed=tokens)
    query, key, _ = qkv.split([n * HEAD_DIM for n in (Q_HEADS, KV_HEADS, KV_HEADS)], dim=-1)
    if not strided:
        query, key = query.contiguous(), key.contiguous()
    generator = torch.Generator(device="cuda").manual_seed(tokens)
    positions = torch.randint(0, 4000, (tokens,), device="cuda", generator=generator)
    cos, sin = op.position_table(4000, HEAD_DIM, theta=1_000_000.0, device=query.device)
    actual = op.rotate_pair(query, key, positions, cos, sin, head_dim=HEAD_DIM)
    for value, output in zip((query, key), actual, strict=True):
        heads = value.view(tokens, -1, HEAD_DIM).transpose(0, 1)
        expected = op(heads, positions).transpose(0, 1).contiguous().view_as(value)
        _assert_same_bits(output, expected)


def test_rope_rows_outside_the_table_are_nan():
    from rl_engine.backends.cuda.rope.rope import RoPESM90Op

    op = RoPESM90Op()
    cos, sin = op.position_table(16, HEAD_DIM, theta=1_000_000.0, device=torch.device("cuda"))
    x = _random(4, HEAD_DIM, seed=0)
    positions = torch.tensor([16, 15, -1, 0], device="cuda")
    for output in op.rotate_pair(x, x, positions, cos, sin, head_dim=HEAD_DIM):
        assert torch.isnan(output).all(dim=-1).tolist() == [True, False, True, False]
        assert torch.isfinite(output[1::2]).all()


@pytest.mark.parametrize("packed", [False, True])
def test_megatron_rope_and_gradient_match_the_head_major_path(packed):
    from rl_engine.integrations.common.rope import sm90_rope_operator
    from rl_engine.integrations.engines.train.megatron import runtime

    op = sm90_rope_operator()
    lengths = [57, 640, 3, 128]
    tokens = sum(lengths) if packed else 640
    inv_freq = 1.0 / (1_000_000.0 ** (torch.arange(0, HEAD_DIM, 2, device="cuda") / HEAD_DIM))
    angles = torch.outer(torch.arange(640, device="cuda").float(), inv_freq)
    freqs = angles.repeat(1, 2)[:, None, None, :]
    cu_seqlens, rows = None, torch.arange(tokens, device="cuda")
    if packed:
        cu_seqlens = torch.tensor([0, 57, 697, 700, 828], dtype=torch.int32, device="cuda")
        rows = torch.cat([torch.arange(n, device="cuda") for n in lengths])
    tables = runtime._Sm90RopeTables()
    shapes = [(tokens, h, HEAD_DIM) if packed else (tokens, 2, h, HEAD_DIM) for h in (8, 2)]
    for seed, shape in enumerate(shapes):
        x, grad = _random(*shape, seed=seed), _random(*shape, seed=seed + 10)
        new = x.clone().requires_grad_()
        output = runtime._sm90_megatron_rope(op, new, freqs, cu_seqlens, None, tables=tables)
        output.backward(grad)
        old = x.clone().requires_grad_()
        heads = old.reshape(tokens, -1, HEAD_DIM).transpose(0, 1)
        expected = op.forward_from_freqs(heads, angles[rows]).transpose(0, 1).reshape(shape)
        expected.backward(grad)
        _assert_same_bits(output, expected.contiguous())
        _assert_same_bits(new.grad, old.grad)
