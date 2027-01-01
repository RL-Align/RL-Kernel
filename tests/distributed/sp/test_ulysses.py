# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Ulysses joint attention against one rank that holds every row and every head."""

from __future__ import annotations

import os
import socket
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.backends.extension import _EXT_AVAILABLE
from rl_engine.distributed.algorithms.sequence_parallel import (
    SequenceParallelLayout,
    gather_sequence,
)
from rl_engine.distributed.algorithms.ulysses import ulysses_joint_attention
from rl_engine.reference.attention.joint_attn_softmax import NativeJointAttnSoftmaxOp

HEADS, HEAD_DIM = 24, 128


def _assert_bytes(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    assert actual.shape == expected.shape, label
    assert actual.dtype == expected.dtype, label
    if actual.numel():
        actual = actual.detach().contiguous().view(torch.uint8)
        expected = expected.detach().contiguous().view(torch.uint8).to(actual.device)
        assert torch.equal(actual, expected), f"{label}: bytes differ"


def _ordered_matmul(a, b):
    """``a @ b`` in FP32 as one left-to-right sum, so no BLAS picks the order by shape."""
    output = a.new_zeros((*a.shape[:-1], b.size(-1)))
    for index in range(a.size(-1)):
        # Separate multiply and add: a fused one may be used for some shapes only.
        output += a[..., index : index + 1] * b[..., index : index + 1, :]
    return output


class _OrderedMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return _ordered_matmul(a, b)

    @staticmethod
    def backward(ctx, gradient):
        a, b = ctx.saved_tensors
        return (
            _ordered_matmul(gradient, b.transpose(-1, -2)),
            _ordered_matmul(a.transpose(-1, -2), gradient),
        )


def _attention(q, k, v, key_mask):
    """Merged joint softmax between two ordered products; layout ``[B, S, H, D]``."""
    if q.is_cuda:
        from rl_engine.backends.cuda.attention.joint_attn_softmax import JointAttnSoftmaxCudaOp

        softmax = JointAttnSoftmaxCudaOp()
    else:
        softmax = NativeJointAttnSoftmaxOp()
    query, key, value = (t.transpose(1, 2).float() for t in (q, k, v))
    scores = _OrderedMatmul.apply(query, key.transpose(-1, -2)) * HEAD_DIM**-0.5
    probabilities = softmax.forward_fp32(scores.contiguous(), key_padding_mask=key_mask)
    return _OrderedMatmul.apply(probabilities, value).transpose(1, 2).to(q.dtype)


def _inputs(batch, text_length, length, heads, dtype, device):
    """Global Q/K/V of both streams, output gradients, and a right-padded text mask."""
    generator = torch.Generator().manual_seed(386)

    def draw(rows):
        shape = (batch, rows, heads, HEAD_DIM)
        return torch.randn(shape, generator=generator).to(device=device, dtype=dtype)

    text, image = (tuple(draw(rows) for _ in range(3)) for rows in (text_length, length))
    mask = torch.ones(batch, text_length + length, dtype=torch.bool, device=device)
    for sample in range(batch):
        mask[sample, max(1, text_length - 2 - 3 * sample) : text_length] = False
    gradients = [draw(text_length), draw(length)]
    # A padded text row is never read, so no loss reaches its output.
    gradients[0][~mask[:, :text_length]] = 0
    return text, image, gradients, mask


def _leaves(tensors):
    return tuple(t.detach().clone().requires_grad_(True) for t in tensors)


def _single(text, image, gradients, mask):
    text, image = _leaves(text), _leaves(image)
    split = (text[0].size(1), image[0].size(1))
    joint = (torch.cat(pair, dim=1) for pair in zip(text, image, strict=True))
    text_out, image_out = _attention(*joint, mask).split(split, dim=1)
    torch.autograd.backward((text_out, image_out), gradients)
    return text_out, image_out, [t.grad for t in text], [t.grad for t in image]


def _shard(value, layout):
    return value[:, layout.start : layout.start + layout.local_length]


def _check_attention(batch, text_length, length, heads, dtype, device, group=None):
    layout = SequenceParallelLayout.from_group(length, group)
    text, image, gradients, mask = _inputs(batch, text_length, length, heads, dtype, device)
    text_out, image_out, text_grads, image_grads = _single(text, image, gradients, mask)
    padded = ~mask[:, :text_length]

    for poison in (None, -4096.0):
        local_text = [t.clone() for t in text]
        if poison is not None:
            for value in local_text:
                value[padded] = poison
        local_text = _leaves(local_text)
        local_image = _leaves(_shard(t, layout) for t in image)
        actual_image, actual_text = ulysses_joint_attention(
            local_image, local_text, mask, _attention, layout, group=group
        )
        torch.autograd.backward(
            (actual_text, actual_image), (gradients[0], _shard(gradients[1], layout))
        )
        label = f"B={batch} T={text_length} S={length} {dtype} poison={poison}"
        _assert_bytes(actual_image, _shard(image_out, layout), f"{label} image")
        kept = slice(None) if poison is None else ~padded
        _assert_bytes(actual_text[kept], text_out[kept], f"{label} text")
        for name, value, expected in zip("QKV", local_image, image_grads, strict=True):
            _assert_bytes(value.grad, _shard(expected, layout), f"{label} image d{name}")
        for name, value, expected in zip("QKV", local_text, text_grads, strict=True):
            _assert_bytes(value.grad, expected, f"{label} text d{name}")


def _check_wire(length, device):
    """What attention receives and what the wire carries, by plain indexing."""
    layout = SequenceParallelLayout.from_group(length)
    world_size, rank = layout.world_size, layout.rank
    text, image, _, mask = _inputs(2, 5, length, HEADS, torch.bfloat16, device)
    heads = slice(rank * HEADS // world_size, (rank + 1) * HEADS // world_size)
    sent = []

    def spy(q, k, v, key_mask):
        assert key_mask is mask
        for value, text_value, image_value in zip((q, k, v), text, image, strict=True):
            expected = torch.cat((text_value, image_value), dim=1)[:, :, heads]
            _assert_bytes(value, expected, "attention input")
        return q + k

    exchange = dist.all_to_all_single

    def counted(output, value, receive, send, group=None):
        assert output.size(0) == sum(receive) and value.size(0) == sum(send)
        sent.append(value.numel())
        return exchange(output, value, receive, send, group=group)

    with patch.object(dist, "all_to_all_single", counted):
        image_out, text_out = ulysses_joint_attention(
            tuple(_shard(t, layout) for t in image), text, mask, spy, layout
        )
    _assert_bytes(image_out, _shard(image[0] + image[1], layout), "image output")
    _assert_bytes(text_out, text[0] + text[1], "text output")
    # Q, K, V rows out and result rows back; a padded buffer would send more.
    rows = [2 * layout.local_length * HEADS * HEAD_DIM * 3, 2 * length * (heads.stop - heads.start)]
    rows[1] *= HEAD_DIM
    assert sent == ([] if world_size == 1 else rows)


def _two_blocks(text, image, mask, attend):
    """Two attentions; the second one's text output is discarded as in the last block.

    The first output becomes V: text Q would only reach the discarded text output.
    """
    first_image, first_text = attend(image, text, mask)
    second_image, _ = attend((*image[:2], first_image), (*text[:2], first_text), mask)
    return second_image


def _check_gradient_rule(length, device):
    """A full loss on every rank counts once per rank, for both streams, at any depth."""
    layout = SequenceParallelLayout.from_group(length)
    text, image, (_, gradient), mask = _inputs(2, 6, length, HEADS, torch.bfloat16, device)
    for losses in (layout.world_size, 1):  # on every rank, or on rank 0 only
        whole_text, whole_image = _leaves(text), _leaves(image)
        one = SequenceParallelLayout(length)

        def single(i, t, m):
            joint = (torch.cat(pair, dim=1) for pair in zip(t, i, strict=True))
            text_out, image_out = _attention(*joint, m).split((6, one.sequence_length), dim=1)
            return image_out, text_out

        _two_blocks(whole_text, whole_image, mask, single).backward(gradient * losses)

        local_text, local_image = _leaves(text), _leaves(_shard(t, layout) for t in image)

        def parallel(i, t, m):
            return ulysses_joint_attention(i, t, m, _attention, layout)

        output = gather_sequence(_two_blocks(local_text, local_image, mask, parallel), layout)
        counted = layout.rank < losses
        output.backward(gradient if counted else torch.zeros_like(gradient))
        for name, actual, expected in zip("QKV", local_text, whole_text, strict=True):
            assert torch.any(expected.grad != 0)
            _assert_bytes(actual.grad, expected.grad, f"{losses} losses, text d{name}")
        for name, actual, expected in zip("QKV", local_image, whole_image, strict=True):
            _assert_bytes(
                actual.grad, _shard(expected.grad, layout), f"{losses} losses, image d{name}"
            )


def _worker(rank, world_size, port, backend):
    torch.set_num_threads(1)
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    if backend == "nccl":
        torch.cuda.set_device(rank)
    dist.init_process_group(
        backend=backend,
        init_method=f"tcp://127.0.0.1:{port}",
        world_size=world_size,
        rank=rank,
        timeout=timedelta(seconds=300),
    )
    try:
        for dtype in (torch.float32, torch.bfloat16):
            # One row leaves every rank but the first without image tokens.
            for length in (1, 7, 41):
                _check_attention(2, 9, length, HEADS, dtype, device)
        _check_attention(1, 1, 8, HEADS, torch.bfloat16, device)
        for length in (1, 7):
            _check_wire(length, device)
        _check_gradient_rule(7, device)
        if world_size == 4:
            # Interleaved subgroups catch a global rank used as the group rank.
            groups = [dist.new_group(ranks) for ranks in ([0, 2], [1, 3])]
            _check_attention(2, 5, 7, HEADS, torch.bfloat16, device, groups[rank % 2])
        if backend == "nccl" and world_size > 1:
            for length in (4096, 6032, 6889):
                _check_attention(2, 256, length, HEADS, torch.bfloat16, device)
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.ws2
@pytest.mark.parametrize(
    "backend,world_size",
    [("gloo", 1), ("gloo", 2), ("gloo", 4), ("gloo", 8), ("nccl", 1), ("nccl", 2), ("nccl", 4)],
)
def test_ulysses_equals_one_rank(backend, world_size):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        pytest.skip("this test owns its workers; run pytest without torchrun")
    if backend == "nccl":
        if torch.version.hip is not None or torch.cuda.device_count() < world_size:
            pytest.skip(f"requires {world_size} NVIDIA GPUs")
        if not _EXT_AVAILABLE:
            pytest.skip("requires the built rl_engine._C extension")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    mp.spawn(_worker, args=(world_size, port, backend), nprocs=world_size, join=True)


def _rejects(match, image=None, text=None, mask=None, length=7):
    image = (torch.zeros(1, 7, 4, 8),) * 3 if image is None else image
    text = (torch.zeros(1, 2, 4, 8),) * 3 if text is None else text
    with pytest.raises(ValueError, match=match):
        ulysses_joint_attention(
            image, text, mask, lambda q, k, v, m: q, SequenceParallelLayout(length)
        )


def test_invalid_inputs():
    row = torch.zeros(1, 7, 4, 8)
    _rejects("local image length", length=8)
    _rejects("same shape", image=(row, row, torch.zeros(1, 6, 4, 8)))
    _rejects("dtype and device", image=(row, row, row.bfloat16()))
    _rejects("batch, heads", text=(torch.zeros(1, 2, 2, 8),) * 3)
    _rejects("nonempty", text=(torch.zeros(1, 0, 4, 8),) * 3)
    _rejects("key_mask", mask=torch.ones(1, 7, dtype=torch.bool))
    _rejects(r"\[B,S,H,D\]", image=(row[0],) * 3)


def test_rejects_heads_that_do_not_divide():
    layout = SequenceParallelLayout(8, 4, 0)
    image, text = (torch.zeros(1, 2, 6, 8),) * 3, (torch.zeros(1, 2, 6, 8),) * 3
    target = "rl_engine.distributed.algorithms.ulysses._check_group"
    with patch(target), pytest.raises(ValueError, match="6 heads do not divide over SP=4"):
        ulysses_joint_attention(image, text, None, lambda q, k, v, m: q, layout)
