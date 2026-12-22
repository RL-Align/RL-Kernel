# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Tests for the Ascend NPU deterministic token embedding.

Validates the same two orthogonal properties as the CUDA deterministic op,
but with a stronger correctness claim than the attention op: embedding is a
pure row gather (a bit copy, no arithmetic), so the Ascend output is
**bitwise identical** to the ``NativeEmbeddingOp`` PyTorch reference at every
dtype -- there is no reduction tolerance to calibrate.

1. **Correctness** - ``forward``/``forward_fp32`` match the PyTorch reference
   bitwise (``torch.equal``), and the deterministic sorted-segment backward
   reproduces the fixed-order duplicate-id sum bitwise in the gradient dtype.
2. **Batch-invariance** - a token's gathered row is bitwise identical
   regardless of batch size, batch position, or how many AI-core blocks were
   launched (each row is copied end-to-end by one block).
"""

import multiprocessing as mp
import queue
import socket
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from rl_engine.backends.ascend.embedding import embedding as ascend_emb
from rl_engine.ops.autograd.embedding import _deterministic_embedding_grad_weight
from rl_engine.reference.embedding.embedding import NativeEmbeddingOp

_VOCAB = 128
_HIDDEN = 64

# Gradient tolerances from the gtest contract, "elementwise" op class.
_GRAD_ATOL = {
    torch.float32: 1.0e-5,
    torch.bfloat16: 2.0e-2,
    torch.float16: 1.0e-3,
}
_GRAD_RTOL = {
    torch.float32: 1.0e-5,
    torch.bfloat16: 1.6e-2,
    torch.float16: 1.0e-3,
}


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return hasattr(torch, "npu") and torch.npu.is_available()


def _ascend_kernel_available() -> bool:
    if not _npu_available():
        return False
    try:
        from rl_engine.backends.ascend.embedding.embedding import _NPU_EXT_AVAILABLE, _C_npu
    except Exception:
        return False
    return _NPU_EXT_AVAILABLE and hasattr(_C_npu, "embedding_ascend")


requires_ascend = pytest.mark.skipif(
    not _ascend_kernel_available(),
    reason="embedding_ascend kernel not compiled "
    "(needs KERNEL_ALIGN_FORCE_ASCEND=1 on an Ascend NPU host).",
)


def _get_op():
    from rl_engine.backends.ascend.embedding.embedding import AscendEmbeddingOp

    return AscendEmbeddingOp()


def _make_inputs(shape, vocab=_VOCAB, hidden=_HIDDEN, dtype=torch.float32, seed=0):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    weight = torch.randn(vocab, hidden, dtype=dtype, generator=generator).to("npu")
    token_ids = torch.randint(0, vocab, shape, generator=generator).long().to("npu")
    return token_ids, weight


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@requires_ascend
class TestAscendEmbeddingCorrectness:
    def test_forward_matches_pytorch_reference_bitwise(self, dtype):
        """Ascend forward == NativeEmbeddingOp.forward, bitwise (pure gather)."""
        op = _get_op()
        token_ids, weight = _make_inputs((3, 5), dtype=dtype)
        out = op(token_ids, weight)
        ref = NativeEmbeddingOp().forward(token_ids, weight)
        assert out.dtype == dtype
        assert torch.equal(out, ref)

    def test_forward_matches_direct_indexing_bitwise(self, dtype):
        op = _get_op()
        token_ids, weight = _make_inputs((3, 5), dtype=dtype)
        out = op(token_ids, weight)
        assert torch.equal(out, weight[token_ids])

    def test_forward_fp32_matches_reference_bitwise(self, dtype):
        """Ascend forward_fp32 == NativeEmbeddingOp.forward_fp32, bitwise."""
        op = _get_op()
        token_ids, weight = _make_inputs((3, 5), dtype=dtype)
        out = op.forward_fp32(token_ids, weight)
        ref = NativeEmbeddingOp().forward_fp32(token_ids, weight)
        assert out.dtype == torch.float32
        assert torch.equal(out, ref)

    def test_output_shape_leading_dims(self, dtype):
        op = _get_op()
        token_ids, weight = _make_inputs((2, 4, 3), dtype=dtype)
        out = op(token_ids, weight)
        assert out.shape == (2, 4, 3, _HIDDEN)

    def test_backward_matches_fixed_order_sum_bitwise(self, dtype):
        """The sorted-segment dweight equals the input-order row sum, bitwise.

        The backward is the same deterministic formula the SM90 CUDA op uses
        (stable-sorted segments, fixed addition order), so this asserts the
        Ascend op reproduces that exact arithmetic on NPU.
        """
        op = _get_op()
        token_ids, weight = _make_inputs((3, 5), dtype=dtype)
        flat = token_ids.reshape(-1)
        flat[1::3] = flat[0]  # force duplicates of the first token id
        grad_out = torch.randn(3, 5, _HIDDEN, device="npu", dtype=dtype)

        weight_g = weight.clone().requires_grad_()
        op(flat.reshape(3, 5), weight_g).backward(grad_out)
        grad_asc = weight_g.grad

        grad_weight = _deterministic_embedding_grad_weight(
            flat,
            grad_out.reshape(flat.numel(), _HIDDEN),
            weight_shape=tuple(weight.shape),
            weight_dtype=dtype,
        )
        assert torch.equal(grad_asc, grad_weight)

    def test_backward_matches_native_reference(self, dtype):
        """vs the native op's backward at the elementwise gradient contract.

        Not bitwise by design: the deterministic formula accumulates
        duplicate-id rows in the grad dtype (one rounding per add) while the
        native backward accumulates in fp32, and the native reduction order
        is unspecified. Two duplicates keep the drift within the contract.
        """
        op = _get_op()
        token_ids, weight = _make_inputs((3, 5), dtype=dtype)
        flat = token_ids.reshape(-1)
        flat[1] = flat[0]  # a single duplicate exercises multi-row accumulation
        grad_out = torch.randn(3, 5, _HIDDEN, device="npu", dtype=dtype)

        weight_a = weight.clone().requires_grad_()
        op(flat.reshape(3, 5), weight_a).backward(grad_out)

        weight_n = weight.clone().requires_grad_()
        NativeEmbeddingOp().forward(flat.reshape(3, 5), weight_n).backward(grad_out)

        assert torch.allclose(
            weight_a.grad.float(),
            weight_n.grad.float(),
            atol=_GRAD_ATOL[dtype],
            rtol=_GRAD_RTOL[dtype],
        )

    def test_unused_rows_stay_zero(self, dtype):
        op = _get_op()
        token_ids, weight = _make_inputs((1, 2), dtype=dtype)
        grad_out = torch.randn(1, 2, _HIDDEN, device="npu", dtype=dtype)
        weight_g = weight.clone().requires_grad_()
        op(token_ids, weight_g).backward(grad_out)
        used = set(token_ids.reshape(-1).cpu().tolist())
        for row in range(_VOCAB):
            if row not in used:
                assert torch.equal(
                    weight_g.grad[row], torch.zeros(_HIDDEN, device="npu", dtype=dtype)
                )


# ---------------------------------------------------------------------------
# Input guards
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendEmbeddingGuards:
    def test_rejects_non_npu(self):
        op = _get_op()
        token_ids, weight = _make_inputs((2, 3))
        with pytest.raises(RuntimeError):
            op(token_ids.cpu(), weight.cpu())


# ---------------------------------------------------------------------------
# Batch invariance
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendEmbeddingBatchInvariance:
    def _run_row(self, batch, seq, dtype, pos, seed=7):
        """One fixed token embedded at position `pos` of a random batch."""
        op = _get_op()
        token_ids, weight = _make_inputs((batch, seq), dtype=dtype, seed=seed)
        out = op(token_ids, weight)
        return out[0, pos, :].clone()

    def test_batch_size_1_vs_n(self):
        dtype = torch.float16
        alone = self._run_row(1, 8, dtype, pos=0, seed=7)
        for batch in (2, 4, 8):
            in_batch = self._run_row(batch, 8, dtype, pos=0, seed=7)
            assert torch.equal(alone, in_batch), f"drift at batch_size={batch}"

    def test_different_positions_in_batch(self):
        # The same weight row gathered at every position of a batch must be
        # bitwise-identical regardless of where the token lands.
        dtype = torch.bfloat16
        op = _get_op()
        token_ids, weight = _make_inputs((2, 16), dtype=dtype, seed=11)
        fixed_id = token_ids[0, 0]
        token_ids[0, :] = fixed_id  # one token id repeated across positions
        out = op(token_ids, weight)
        ref = weight[fixed_id]
        for pos in range(16):
            assert torch.equal(out[0, pos, :], ref), f"drift at position={pos}"

    def test_block_striding(self):
        # 1024 tokens > MAX_BLOCKS (128): rows are strided across blocks, so
        # the copied bytes must not depend on block assignment. The same
        # (weight row, token id) gathered in a small run and in the strided
        # run must be bitwise-identical.
        dtype = torch.bfloat16
        op = _get_op()
        small_ids, small_weight = _make_inputs((1,), dtype=dtype, seed=3)
        small = op(small_ids, small_weight)
        big_ids, big_weight = _make_inputs((1024,), dtype=dtype, seed=4)
        big_ids[511] = small_ids[0]
        big_weight[:] = small_weight  # same table content
        big = op(big_ids, big_weight)
        assert torch.equal(big[511, :], small[0, :])

    def test_multi_tile_rows(self):
        # hidden > TILE_LENGTH would need a 4096+ column table; use a
        # multi-tile-equivalent via a large hidden with the tile loop.
        # (TILE_LENGTH = 4096; hidden = 12288 exercises 3 tiles per row.)
        dtype = torch.float16
        op = _get_op()
        generator = torch.Generator(device="cpu").manual_seed(9)
        weight = torch.randn(256, 12288, dtype=dtype, generator=generator).to("npu")
        token_ids = torch.randint(0, 256, (2, 3), generator=generator).long().to("npu")
        out = op(token_ids, weight)
        assert torch.equal(out, weight[token_ids])

    def test_repeated_runs_deterministic(self):
        dtype = torch.bfloat16
        token_ids, weight = _make_inputs((3, 5), dtype=dtype, seed=5)
        op = _get_op()
        first = op(token_ids, weight)
        for _ in range(3):
            again = op(token_ids, weight)
            assert torch.equal(first, again)


# ---------------------------------------------------------------------------
# Registry dispatch
# ---------------------------------------------------------------------------


@requires_ascend
class TestAscendRegistryDispatch:
    def test_get_op_embedding(self):
        from rl_engine.runtime.registry import kernel_registry

        op = kernel_registry.get_op("embedding", device="npu")
        assert type(op).__name__ == "AscendEmbeddingOp"


# ---------------------------------------------------------------------------
# NPU-gated Qwen3-8B target-shape validation
# ---------------------------------------------------------------------------

_QWEN3_8B_VOCAB = 151936
_QWEN3_8B_HIDDEN = 4096
_QWEN3_8B_TP2_SHARD = _QWEN3_8B_VOCAB // 2  # 75968
_QWEN3_8B_TP4_SHARD = _QWEN3_8B_VOCAB // 4  # 37984


@pytest.mark.skipif(not _npu_available(), reason="Ascend NPU is unavailable.")
@requires_ascend
def test_qwen3_8b_target_shape_npu():
    """Full Qwen3-8B target shape (151936x4096, bf16): forward, forward_fp32, backward, BI."""
    op = _get_op()
    gen = torch.Generator(device="cpu").manual_seed(563)
    weight = (
        torch.randn(_QWEN3_8B_VOCAB, _QWEN3_8B_HIDDEN, dtype=torch.bfloat16, generator=gen)
        .to("npu")
        .requires_grad_()
    )
    token_ids = torch.tensor(
        [
            [0, 37983, 37984, 75967, 75968, _QWEN3_8B_VOCAB - 1],
            [37984, 113951, 113952, 50000, 50000, 0],
        ],
        dtype=torch.int64,
        device="npu",
    )
    grad_out = torch.randn(2, 6, _QWEN3_8B_HIDDEN, dtype=torch.bfloat16, generator=gen).to("npu")

    out = op(token_ids, weight)
    assert out.shape == (2, 6, _QWEN3_8B_HIDDEN)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out.view(torch.int16), weight.detach()[token_ids].view(torch.int16))

    out_fp32 = op.forward_fp32(token_ids, weight.detach())
    assert out_fp32.shape == (2, 6, _QWEN3_8B_HIDDEN)
    assert out_fp32.dtype == torch.float32
    assert torch.equal(
        out_fp32.view(torch.int32),
        weight.detach()[token_ids].float().view(torch.int32),
    )

    # Batch invariance at full 151936x4096 shape.
    single_out = op(token_ids[0:1, 2:3], weight.detach())
    assert torch.equal(single_out.view(torch.int16), out.detach()[0:1, 2:3].view(torch.int16))

    out.backward(grad_out)
    expected_grad = _deterministic_embedding_grad_weight(
        token_ids.reshape(-1),
        grad_out.reshape(-1, _QWEN3_8B_HIDDEN),
        weight_shape=(_QWEN3_8B_VOCAB, _QWEN3_8B_HIDDEN),
        weight_dtype=torch.bfloat16,
    )
    assert weight.grad is not None
    assert torch.equal(weight.grad.view(torch.int16), expected_grad.view(torch.int16))


@pytest.mark.skipif(not _npu_available(), reason="Ascend NPU is unavailable.")
@requires_ascend
def test_qwen3_8b_tp4_sharded_npu():
    """Full Qwen3-8B (151936x4096, bf16) partitioned across all 4 TP4 shards (37984 each)."""
    op = _get_op()
    gen = torch.Generator(device="cpu").manual_seed(564)
    weight = (
        torch.randn(_QWEN3_8B_VOCAB, _QWEN3_8B_HIDDEN, dtype=torch.bfloat16, generator=gen)
        .to("npu")
        .requires_grad_()
    )
    token_ids = torch.tensor(
        [
            [0, 37983, 37984, 75967, 75968, _QWEN3_8B_VOCAB - 1],
            [37984, 113951, 113952, 50000, 50000, 0],
        ],
        dtype=torch.int64,
        device="npu",
    )
    grad_out = torch.randn(2, 6, _QWEN3_8B_HIDDEN, dtype=torch.bfloat16, generator=gen).to("npu")

    out_full = op(token_ids, weight)
    out_full.backward(grad_out)
    assert weight.grad is not None

    partial_outputs = []
    for rank in range(4):
        start = rank * _QWEN3_8B_TP4_SHARD
        end = start + _QWEN3_8B_TP4_SHARD
        weight_shard = weight.detach()[start:end].clone().requires_grad_()
        out_shard = op(
            token_ids,
            weight_shard,
            vocab_start_index=start,
            vocab_end_index=end,
            reduce_output=False,
        )
        in_shard = (token_ids >= start) & (token_ids < end)
        expected_shard = out_full.detach().masked_fill(~in_shard.unsqueeze(-1), 0)
        assert torch.equal(out_shard.view(torch.int16), expected_shard.view(torch.int16))

        out_shard.backward(grad_out)
        assert weight_shard.grad is not None
        assert torch.equal(
            weight_shard.grad.view(torch.int16),
            weight.grad[start:end].view(torch.int16),
        )
        partial_outputs.append(out_shard.detach())

    reduced = _balanced_tree_sum_list(partial_outputs)
    assert torch.equal(reduced.view(torch.int16), out_full.detach().view(torch.int16))


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _hccl_tp2_embedding_worker(rank, init_method, q, done_event):
    initialized = False
    try:
        import torch_npu  # noqa: F401
        from rl_engine.distributed.algorithms.collectives import _COLLECTIVES

        torch.npu.set_device(rank)
        device = torch.device("npu", rank)
        dist.init_process_group(
            backend="hccl",
            init_method=init_method,
            rank=rank,
            world_size=2,
        )
        initialized = True

        use_platform = ascend_emb._should_use_platform_npu_collective(device, 2)
        if not use_platform:
            raise RuntimeError(
                f"expected platform NPU deterministic collective on {device} for world_size=2"
            )

        op = _get_op()
        start = rank * _QWEN3_8B_TP2_SHARD
        end = start + _QWEN3_8B_TP2_SHARD

        gen = torch.Generator(device="cpu").manual_seed(566)
        weight_full_cpu = torch.randn(
            _QWEN3_8B_VOCAB, _QWEN3_8B_HIDDEN, dtype=torch.bfloat16, generator=gen
        )
        token_ids = torch.tensor(
            [
                [0, 1, 37984, 75967, 75968, 113952, _QWEN3_8B_VOCAB - 1, 75967],
                [75968, 0, 50000, 50000, 100000, 100000, _QWEN3_8B_VOCAB - 1, 0],
            ],
            dtype=torch.int64,
            device=device,
        )
        grad_out_bf16 = torch.randn(
            2, 8, _QWEN3_8B_HIDDEN, dtype=torch.bfloat16, generator=gen
        ).to(device)
        grad_out_fp32 = torch.randn(
            2, 8, _QWEN3_8B_HIDDEN, dtype=torch.float32, generator=gen
        ).to(device)

        # Single-card full reference on this NPU.
        weight_full = weight_full_cpu.to(device).requires_grad_()
        y_full_bf16 = op(token_ids, weight_full)
        y_full_bf16.backward(grad_out_bf16)
        grad_full_bf16 = weight_full.grad[start:end].detach().clone()

        weight_full_f32 = weight_full_cpu.to(device).requires_grad_()
        y_full_fp32 = op.forward_fp32(token_ids, weight_full_f32)
        y_full_fp32.backward(grad_out_fp32)
        grad_full_fp32 = weight_full_f32.grad[start:end].detach().clone()

        # Real 2-card HCCL TP2 sharded BF16 forward + backward + repeatability.
        weight_shard_1 = weight_full_cpu[start:end].to(device).requires_grad_()
        y_tp_bf16_1 = op(
            token_ids,
            weight_shard_1,
            vocab_start_index=start,
            vocab_end_index=end,
            tp_group=dist.group.WORLD,
            reduce_output=True,
        )
        y_tp_bf16_1.backward(grad_out_bf16)

        weight_shard_2 = weight_full_cpu[start:end].to(device).requires_grad_()
        y_tp_bf16_2 = op(
            token_ids,
            weight_shard_2,
            vocab_start_index=start,
            vocab_end_index=end,
            tp_group=dist.group.WORLD,
            reduce_output=True,
        )
        y_tp_bf16_2.backward(grad_out_bf16)

        # Real 2-card HCCL TP2 sharded FP32 forward_fp32 + backward + repeatability.
        weight_shard_f32_1 = weight_full_cpu[start:end].to(device).requires_grad_()
        y_tp_fp32_1 = op.forward_fp32(
            token_ids,
            weight_shard_f32_1,
            vocab_start_index=start,
            vocab_end_index=end,
            tp_group=dist.group.WORLD,
            reduce_output=True,
        )
        y_tp_fp32_1.backward(grad_out_fp32)

        weight_shard_f32_2 = weight_full_cpu[start:end].to(device).requires_grad_()
        y_tp_fp32_2 = op.forward_fp32(
            token_ids,
            weight_shard_f32_2,
            vocab_start_index=start,
            vocab_end_index=end,
            tp_group=dist.group.WORLD,
            reduce_output=True,
        )
        y_tp_fp32_2.backward(grad_out_fp32)

        dist.barrier()
        torch.npu.synchronize(device)

        q.put(
            {
                "ok": True,
                "rank": rank,
                "bf16_shape": tuple(y_tp_bf16_1.shape),
                "fp32_shape": tuple(y_tp_fp32_1.shape),
                "bf16_fwd_exact": bool(
                    torch.equal(_bit_view(y_tp_bf16_1), _bit_view(y_full_bf16))
                ),
                "bf16_fwd_repeat_exact": bool(
                    torch.equal(_bit_view(y_tp_bf16_1), _bit_view(y_tp_bf16_2))
                ),
                "bf16_bwd_exact": bool(
                    torch.equal(_bit_view(weight_shard_1.grad), _bit_view(grad_full_bf16))
                ),
                "bf16_bwd_repeat_exact": bool(
                    torch.equal(_bit_view(weight_shard_1.grad), _bit_view(weight_shard_2.grad))
                ),
                "fp32_fwd_exact": bool(
                    torch.equal(_bit_view(y_tp_fp32_1), _bit_view(y_full_fp32))
                ),
                "fp32_fwd_repeat_exact": bool(
                    torch.equal(_bit_view(y_tp_fp32_1), _bit_view(y_tp_fp32_2))
                ),
                "fp32_bwd_exact": bool(
                    torch.equal(_bit_view(weight_shard_f32_1.grad), _bit_view(grad_full_fp32))
                ),
                "fp32_bwd_repeat_exact": bool(
                    torch.equal(
                        _bit_view(weight_shard_f32_1.grad),
                        _bit_view(weight_shard_f32_2.grad),
                    )
                ),
            }
        )
        for collective in list(_COLLECTIVES.values()):
            collective.close()
        _COLLECTIVES.clear()
    except BaseException as exc:  # pragma: no cover - surfaced in parent
        q.put({"ok": False, "rank": rank, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        if initialized:
            try:
                torch.npu.synchronize()
            finally:
                dist.destroy_process_group()
        done_event.wait(timeout=60)


@pytest.mark.skipif(
    not _npu_available() or torch.npu.device_count() < 2,
    reason="Real 2-card Ascend HCCL TP2 test requires at least 2 Ascend NPUs.",
)
@requires_ascend
def test_qwen3_8b_hccl_tp2_npu():
    """Real 2-card HCCL TP2 Qwen3-8B (151936x4096) sharded embedding via _C_npu collective."""
    torch.npu.empty_cache()
    port = _find_free_port()
    init_method = f"tcp://127.0.0.1:{port}"
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    done_event = ctx.Event()
    processes = [
        ctx.Process(
            target=_hccl_tp2_embedding_worker,
            args=(rank, init_method, result_queue, done_event),
        )
        for rank in range(2)
    ]
    for proc in processes:
        proc.start()

    results = []
    try:
        for _ in processes:
            results.append(result_queue.get(timeout=120))
    except queue.Empty:
        done_event.set()
        for proc in processes:
            if proc.is_alive():
                proc.terminate()
        pytest.fail("timed out waiting for 2-card HCCL TP2 NPU embedding workers")
    finally:
        done_event.set()
        for proc in processes:
            proc.join(timeout=30)
            if proc.is_alive():
                proc.terminate()

    sorted_results = sorted(results, key=lambda item: item["rank"])
    for res in sorted_results:
        assert res["ok"], f"rank {res['rank']} failed: {res.get('error')}"
        assert res["bf16_shape"] == (2, 8, _QWEN3_8B_HIDDEN)
        assert res["fp32_shape"] == (2, 8, _QWEN3_8B_HIDDEN)
        assert res["bf16_fwd_exact"], f"rank {res['rank']} BF16 forward bit mismatch"
        assert res["bf16_fwd_repeat_exact"], f"rank {res['rank']} BF16 forward repeat mismatch"
        assert res["bf16_bwd_exact"], f"rank {res['rank']} BF16 backward bit mismatch"
        assert res["bf16_bwd_repeat_exact"], f"rank {res['rank']} BF16 backward repeat mismatch"
        assert res["fp32_fwd_exact"], f"rank {res['rank']} FP32 forward bit mismatch"
        assert res["fp32_fwd_repeat_exact"], f"rank {res['rank']} FP32 forward repeat mismatch"
        assert res["fp32_bwd_exact"], f"rank {res['rank']} FP32 backward bit mismatch"
        assert res["fp32_bwd_repeat_exact"], f"rank {res['rank']} FP32 backward repeat mismatch"


# ---------------------------------------------------------------------------
# CPU-runnable validation with faithful _C_npu.embedding_ascend stub
# ---------------------------------------------------------------------------


def _gloo_available() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_gloo_available()


requires_gloo = pytest.mark.skipif(
    not _gloo_available(),
    reason="torch.distributed Gloo backend is unavailable.",
)


def _bit_view(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype == torch.float32:
        return tensor.contiguous().view(torch.int32)
    if tensor.dtype in (torch.float16, torch.bfloat16):
        return tensor.contiguous().view(torch.int16)
    raise AssertionError(f"unexpected dtype for bit comparison: {tensor.dtype}")


def _assert_bit_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    assert torch.equal(_bit_view(actual), _bit_view(expected))


class _FaithfulEmbeddingAscendStub:
    """CPU mirror of csrc/ascend/embedding_ascend.asc host checks + row gather."""

    def __init__(self) -> None:
        self.calls = 0

    def embedding_ascend(
        self, token_ids: torch.Tensor, weight: torch.Tensor, output_fp32: bool
    ) -> torch.Tensor:
        self.calls += 1
        if weight.dim() != 2:
            raise RuntimeError("embedding weight must be [vocab, hidden]")
        if not weight.is_contiguous():
            raise RuntimeError("embedding weight must be contiguous")
        if weight.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise RuntimeError("embedding_ascend supports fp32, fp16, and bf16 weights")
        vocab_size = int(weight.size(0))
        ids = token_ids.reshape(-1).to(dtype=torch.int64).contiguous()
        if ids.numel() > 0:
            min_id = int(ids.min().item())
            max_id = int(ids.max().item())
            if min_id < 0 or max_id >= vocab_size:
                raise RuntimeError(
                    f"embedding_ascend token ids must be in [0, {vocab_size - 1}], "
                    f"got [{min_id}, {max_id}]"
                )
        out_shape = (*token_ids.shape, int(weight.size(1)))
        if ids.numel() == 0 or weight.size(1) == 0:
            out = torch.empty(out_shape, device=weight.device, dtype=weight.dtype)
        else:
            out = weight.index_select(0, ids).reshape(out_shape)
        return out.to(torch.float32) if output_fp32 else out


def _fixed_order_grad_weight_reference(
    token_ids: torch.Tensor,
    grad_output: torch.Tensor,
    *,
    weight_shape: tuple[int, int],
    weight_dtype: torch.dtype,
    vocab_start: int = 0,
    vocab_end: int | None = None,
) -> torch.Tensor:
    """Independent scalar-loop fixed-order reference matching sorted-segment dW."""
    vocab_size, hidden = weight_shape
    end = vocab_start + vocab_size if vocab_end is None else vocab_end
    ids = token_ids.reshape(-1).tolist()
    rows = grad_output.reshape(len(ids), hidden)
    buckets: dict[int, list[torch.Tensor]] = {}
    for pos, tok in enumerate(ids):
        if vocab_start <= tok < end:
            buckets.setdefault(tok - vocab_start, []).append(rows[pos])
    grad_w = torch.zeros(weight_shape, device=grad_output.device, dtype=rows.dtype)
    for local_idx, contribs in buckets.items():
        acc = contribs[0]
        for row in contribs[1:]:
            acc = acc + row
        grad_w[local_idx] = acc
    return grad_w.to(weight_dtype)


@pytest.fixture
def cpu_ascend_op(monkeypatch):
    stub = _FaithfulEmbeddingAscendStub()
    monkeypatch.setattr(ascend_emb, "_C_npu", stub)
    monkeypatch.setattr(ascend_emb, "_NPU_EXT_AVAILABLE", True)
    monkeypatch.setattr(ascend_emb, "_REQUIRED_DEVICE_TYPE", "cpu")
    return ascend_emb.AscendEmbeddingOp(), stub


class TestAscendEmbeddingCPUForwardAndBackward:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("shape", [(7,), (2, 5), (2, 1, 4)])
    @pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
    def test_single_card_forward_and_forward_fp32_layouts_and_dtypes(
        self, cpu_ascend_op, dtype, shape, id_dtype
    ):
        op, _ = cpu_ascend_op
        gen = torch.Generator().manual_seed(17)
        weight = torch.randn(32, 24, dtype=dtype, generator=gen)
        token_ids = torch.randint(0, 32, shape, dtype=id_dtype, generator=gen)

        out = op(token_ids, weight)
        ref = NativeEmbeddingOp().forward(token_ids, weight)
        _assert_bit_equal(out, ref)

        out_f32 = op.forward_fp32(token_ids, weight)
        ref_f32 = NativeEmbeddingOp().forward_fp32(token_ids, weight)
        _assert_bit_equal(out_f32, ref_f32)

        # Non-contiguous weight slice and strided token_ids preserve bitwise parity.
        weight_nc = torch.randn(32, 48, dtype=dtype, generator=gen)[:, ::2]
        assert not weight_nc.is_contiguous()
        _assert_bit_equal(op(token_ids, weight_nc), weight_nc[token_ids.long()])

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("output_fp32", [False, True])
    def test_repeated_token_backward_determinism_and_reference_parity(
        self, cpu_ascend_op, dtype, output_fp32
    ):
        op, _ = cpu_ascend_op
        vocab, hidden = 16, 24
        gen = torch.Generator().manual_seed(42)
        weight = torch.randn(vocab, hidden, dtype=dtype, generator=gen)
        # Heavy duplicates + unused rows
        token_ids = torch.tensor([[3, 7, 3, 0, 3, 7], [3, 12, 7, 3, 12, 0]], dtype=torch.int64)
        out_dtype = torch.float32 if output_fp32 else dtype
        grad_out = torch.randn(2, 6, hidden, dtype=out_dtype, generator=gen)
        if out_dtype == torch.float32:
            # Order-sensitive cancellation test for repeated token 3
            grad_out[0, 0, 0] = 1.0e20
            grad_out[0, 2, 0] = -1.0e20
            grad_out[0, 4, 0] = 3.0

        def run_once(ids: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
            w = weight.clone().requires_grad_()
            y = op.forward_fp32(ids, w) if output_fp32 else op(ids, w)
            y.backward(dy)
            assert w.grad is not None
            return w.grad.detach()

        grad_first = run_once(token_ids, grad_out)
        grad_second = run_once(token_ids, grad_out)
        _assert_bit_equal(grad_first, grad_second)

        # 0-bit mismatch vs independent scalar fixed-order reference
        ref_fixed = _fixed_order_grad_weight_reference(
            token_ids,
            grad_out,
            weight_shape=(vocab, hidden),
            weight_dtype=dtype,
        )
        _assert_bit_equal(grad_first, ref_fixed)

        # Matches FP64 reference (excluding synthetic 1e20 cancellation entry)
        w64 = weight.double().requires_grad_()
        dy64 = grad_out.double()
        if out_dtype == torch.float32:
            dy64 = dy64.clone()
            dy64[0, 0, 0] = 0.0
            dy64[0, 2, 0] = 0.0
            dy64[0, 4, 0] = 3.0
        torch.nn.functional.embedding(token_ids, w64).backward(dy64)
        assert torch.allclose(
            grad_first.double(),
            w64.grad,
            atol=_GRAD_ATOL[dtype],
            rtol=_GRAD_RTOL[dtype],
        )

        # Batch/padding invariance: appending extra zero-grad padding tokens or
        # flattening [2, 6] -> [12] must not change a single bit of grad_weight.
        pad_ids = torch.tensor([[1, 2, 4, 5], [6, 8, 9, 10]], dtype=torch.int64)
        pad_dy = torch.zeros(2, 4, hidden, dtype=out_dtype)
        padded_grad = run_once(
            torch.cat([token_ids, pad_ids], dim=1),
            torch.cat([grad_out, pad_dy], dim=1),
        )
        _assert_bit_equal(grad_first, padded_grad)
        flat_grad = run_once(token_ids.reshape(-1), grad_out.reshape(-1, hidden))
        _assert_bit_equal(grad_first, flat_grad)

        # Permuting distinct token IDs (while preserving each token's relative order)
        # yields bit-exact grad_weight.
        perm_ids = torch.tensor([12, 3, 0, 3, 7, 3, 7, 3, 7, 12, 3, 0], dtype=torch.int64)
        # Build matching grad_out preserving relative order per token id
        flat_ids_list = token_ids.reshape(-1).tolist()
        flat_dy = grad_out.reshape(-1, hidden)
        per_token_queues: dict[int, list[torch.Tensor]] = {}
        for idx, tok in enumerate(flat_ids_list):
            per_token_queues.setdefault(tok, []).append(flat_dy[idx])
        perm_dy = torch.stack([per_token_queues[tok].pop(0) for tok in perm_ids.tolist()], dim=0)
        _assert_bit_equal(grad_first, run_once(perm_ids, perm_dy))

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("empty_shape", [(0,), (2, 0)])
    @pytest.mark.parametrize("sharded", [False, True])
    @pytest.mark.parametrize("output_fp32", [False, True])
    def test_empty_token_ids_forward_and_backward_skip_kernel(
        self, cpu_ascend_op, dtype, empty_shape, sharded, output_fp32
    ):
        op, stub = cpu_ascend_op
        weight = torch.randn(16, 12, dtype=dtype, requires_grad=True)
        token_ids = torch.empty(empty_shape, dtype=torch.int64)
        kwargs = (
            {"vocab_start_index": 8, "vocab_end_index": 24, "reduce_output": False}
            if sharded
            else {}
        )

        out = (
            op.forward_fp32(token_ids, weight, **kwargs)
            if output_fp32
            else op(token_ids, weight, **kwargs)
        )
        expected_dtype = torch.float32 if output_fp32 else dtype
        assert out.shape == (*empty_shape, 12)
        assert out.dtype == expected_dtype
        assert out.device == weight.device
        assert stub.calls == 0

        out.sum().backward()
        assert weight.grad is not None
        assert weight.grad.shape == weight.shape
        assert weight.grad.dtype == dtype
        _assert_bit_equal(weight.grad, torch.zeros_like(weight))
        assert stub.calls == 0


def _balanced_tree_sum_list(tensors: list[torch.Tensor]) -> torch.Tensor:
    level = list(tensors)
    while len(level) > 1:
        level = [level[i] + level[i + 1] for i in range(0, len(level), 2)]
    return level[0]


def _tensor_to_raw_bits(tensor: torch.Tensor) -> tuple[bytes, tuple[int, ...]]:
    bits = _bit_view(tensor.detach().cpu())
    return bits.numpy().tobytes(), tuple(tensor.shape)


def _raw_bits_to_tensor(raw: bytes, shape: tuple[int, ...], dtype_name: str) -> torch.Tensor:
    dtype = getattr(torch, dtype_name)
    bit_dtype = torch.int32 if dtype == torch.float32 else torch.int16
    return torch.frombuffer(bytearray(raw), dtype=bit_dtype).view(dtype).reshape(shape)


def _gloo_sharded_embedding_worker(rank, world_size, init_method, q, done_event):
    try:
        import torch.distributed as dist

        torch.set_num_threads(1)
        dist.init_process_group(
            backend="gloo",
            init_method=init_method,
            rank=rank,
            world_size=world_size,
        )

        stub = _FaithfulEmbeddingAscendStub()
        orig_c, orig_avail, orig_dev = (
            ascend_emb._C_npu,
            ascend_emb._NPU_EXT_AVAILABLE,
            ascend_emb._REQUIRED_DEVICE_TYPE,
        )
        ascend_emb._C_npu = stub
        ascend_emb._NPU_EXT_AVAILABLE = True
        ascend_emb._REQUIRED_DEVICE_TYPE = "cpu"
        try:
            op = ascend_emb.AscendEmbeddingOp()
            # Real vocab 13 padded to 16 (divisible by TP2 and TP4).
            real_vocab, padded_vocab, hidden = 13, 16, 20
            shard_size = padded_vocab // world_size
            start = rank * shard_size
            end = start + shard_size
            # Include boundary IDs, heavy repeats, and a padded-tail ID.
            token_ids = torch.tensor(
                [[0, 3, 4, 12, 3, 15, 7, 8], [12, 0, 8, 3, 11, 7, 12, 4]],
                dtype=torch.int64,
            )

            cases: dict[tuple[str, bool], dict[str, object]] = {}
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                dtype_name = str(dtype).split(".")[-1]
                for output_fp32 in (False, True):
                    gen = torch.Generator().manual_seed(563)
                    weight_full = torch.randn(padded_vocab, hidden, dtype=dtype, generator=gen)
                    weight_full[real_vocab:] = 0
                    out_dtype = torch.float32 if output_fp32 else dtype
                    grad_out = torch.randn(2, 8, hidden, dtype=out_dtype, generator=gen)

                    w_ref = weight_full.clone().requires_grad_()
                    y_ref = (
                        op.forward_fp32(token_ids, w_ref) if output_fp32 else op(token_ids, w_ref)
                    )
                    y_ref.backward(grad_out)

                    w_shard = weight_full[start:end].detach().clone().requires_grad_()
                    if output_fp32:
                        y_tp = op.forward_fp32(
                            token_ids,
                            w_shard,
                            vocab_start_index=start,
                            vocab_end_index=end,
                            tp_group=dist.group.WORLD,
                            reduce_output=True,
                        )
                    else:
                        y_tp = op(
                            token_ids,
                            w_shard,
                            vocab_start_index=start,
                            vocab_end_index=end,
                            tp_group=dist.group.WORLD,
                            reduce_output=True,
                        )
                    y_tp.backward(grad_out)

                    cases[(dtype_name, output_fp32)] = {
                        "fwd_exact": torch.equal(_bit_view(y_tp), _bit_view(y_ref)),
                        "bwd_exact": torch.equal(
                            _bit_view(w_shard.grad), _bit_view(w_ref.grad[start:end])
                        ),
                        "grad_shard": _tensor_to_raw_bits(w_shard.grad),
                        "grad_ref": _tensor_to_raw_bits(w_ref.grad) if rank == 0 else None,
                    }
            q.put({"ok": True, "rank": rank, "cases": cases})
        finally:
            ascend_emb._C_npu = orig_c
            ascend_emb._NPU_EXT_AVAILABLE = orig_avail
            ascend_emb._REQUIRED_DEVICE_TYPE = orig_dev
            dist.destroy_process_group()
    except BaseException as exc:  # pragma: no cover - surfaced in parent
        q.put({"ok": False, "rank": rank, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        done_event.wait(timeout=30)


class TestAscendEmbeddingCPUSharding:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
    @pytest.mark.parametrize("output_fp32", [False, True])
    @pytest.mark.parametrize(
        "boundaries",
        [
            [0, 8, 16],  # TP2 with real_vocab=13, padded=16
            [0, 4, 8, 12, 16],  # TP4 with real_vocab=13, padded=16
            [0, 3, 7, 12, 16],  # uneven shards
        ],
    )
    def test_simulated_shard_loop_bitwise_parity(
        self, cpu_ascend_op, dtype, output_fp32, boundaries
    ):
        op, _ = cpu_ascend_op
        real_vocab, padded_vocab, hidden = 13, 16, 16
        gen = torch.Generator().manual_seed(101)
        weight_full = torch.randn(padded_vocab, hidden, dtype=dtype, generator=gen)
        weight_full[real_vocab:] = 0
        token_ids = torch.tensor(
            [[0, 2, 3, 6, 7, 11, 12, 14, 3, 12, 0], [12, 7, 7, 2, 15, 0, 3, 11, 6, 12, 3]],
            dtype=torch.int64,
        )
        out_dtype = torch.float32 if output_fp32 else dtype
        grad_out = torch.randn(*token_ids.shape, hidden, dtype=out_dtype, generator=gen)

        w_unsharded = weight_full.clone().requires_grad_()
        y_unsharded = (
            op.forward_fp32(token_ids, w_unsharded)
            if output_fp32
            else op(token_ids, w_unsharded)
        )
        y_unsharded.backward(grad_out)

        partial_outputs = []
        shard_grads = []
        for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
            w_shard = weight_full[start:end].detach().clone().requires_grad_()
            y_partial = (
                op.forward_fp32(
                    token_ids,
                    w_shard,
                    vocab_start_index=start,
                    vocab_end_index=end,
                    reduce_output=False,
                )
                if output_fp32
                else op(
                    token_ids,
                    w_shard,
                    vocab_start_index=start,
                    vocab_end_index=end,
                    reduce_output=False,
                )
            )
            in_shard = (token_ids >= start) & (token_ids < end)
            assert torch.equal(y_partial[~in_shard], torch.zeros_like(y_partial[~in_shard]))
            y_partial.backward(grad_out)
            partial_outputs.append(y_partial.detach())
            shard_grads.append(w_shard.grad.detach())

        y_sharded = _balanced_tree_sum_list(partial_outputs)
        _assert_bit_equal(y_sharded, y_unsharded.detach())
        _assert_bit_equal(torch.cat(shard_grads, dim=0), w_unsharded.grad.detach())

    def test_out_of_shard_masking_ignores_nan_in_local_row_zero(self, cpu_ascend_op):
        """Out-of-shard tokens remap to local index 0 before gather; masked_fill must zero NaN."""
        op, _ = cpu_ascend_op
        weight = torch.randn(8, 6, dtype=torch.float32)
        weight[0] = float("nan")
        token_ids = torch.tensor([0, 7, 8, 9, 15, 20], dtype=torch.int64)
        out = op(token_ids, weight, vocab_start_index=8, vocab_end_index=16, reduce_output=False)
        # Rows 0, 1 (ids 0, 7) and 5 (id 20) are out-of-shard -> exact 0 (not NaN).
        for pos in (0, 1, 5):
            assert torch.equal(out[pos], torch.zeros(6))
        # Row 2 (id 8 -> local 0) legitimately reads weight[0] (NaN).
        assert torch.isnan(out[2]).all()
        # Rows 3, 4 (ids 9, 15 -> local 1, 7) match weight[1], weight[7] bitwise.
        _assert_bit_equal(out[3], weight[1])
        _assert_bit_equal(out[4], weight[7])

    def test_qwen3_8b_shard_bounds_and_default_vocab_end_index(self, cpu_ascend_op):
        """Exercises real Qwen3-8B TP4 offset (vocab_start_index=37984) on CPU."""
        op, _ = cpu_ascend_op
        start = _QWEN3_8B_TP4_SHARD  # 37984
        local_vocab, hidden = 32, 16
        gen = torch.Generator().manual_seed(77)
        weight_shard = torch.randn(local_vocab, hidden, dtype=torch.bfloat16, generator=gen)
        weight_shard.requires_grad_()
        # Mix of out-of-shard (< start, >= start + local_vocab) and repeated in-shard IDs
        token_ids = torch.tensor(
            [[0, start - 1, start, start + 5, start, start + 31, start + 32, _QWEN3_8B_VOCAB - 1]],
            dtype=torch.int32,
        )
        grad_out = torch.randn(1, 8, hidden, dtype=torch.bfloat16, generator=gen)

        # Omit vocab_end_index -> defaults to vocab_start_index + weight.shape[0]
        out = op(token_ids, weight_shard, vocab_start_index=start, reduce_output=False)
        in_shard = (token_ids.long() >= start) & (token_ids.long() < start + local_vocab)
        assert torch.equal(out[~in_shard], torch.zeros_like(out[~in_shard]))
        _assert_bit_equal(out[0, 2], weight_shard[0])
        _assert_bit_equal(out[0, 3], weight_shard[5])
        _assert_bit_equal(out[0, 4], weight_shard[0])
        _assert_bit_equal(out[0, 5], weight_shard[31])

        out.backward(grad_out)
        expected_grad = _fixed_order_grad_weight_reference(
            token_ids.long(),
            grad_out,
            weight_shape=(local_vocab, hidden),
            weight_dtype=torch.bfloat16,
            vocab_start=start,
            vocab_end=start + local_vocab,
        )
        _assert_bit_equal(weight_shard.grad, expected_grad)

    def test_qwen3_8b_full_vocab_boundary_and_tp4_contract(self, cpu_ascend_op):
        """Full Qwen3-8B vocab (151936) boundaries + all 4 TP4 shards (37984 each) on CPU.

        Uses compact hidden=8 (~2.4 MB in bf16) so full-vocab boundary indexing and
        complete 4-shard reconstruction run quickly without allocating 1.24 GB on CPU.
        """
        op, _ = cpu_ascend_op
        hidden = 8
        gen = torch.Generator().manual_seed(563)
        weight_full = torch.randn(_QWEN3_8B_VOCAB, hidden, dtype=torch.bfloat16, generator=gen)
        # Cover every TP4 shard boundary [0, 37984, 75968, 113952, 151936) + duplicates.
        token_ids = torch.tensor(
            [
                [0, 37983, 37984, 75967, 75968, 113951],
                [113952, _QWEN3_8B_VOCAB - 1, 37984, 0, _QWEN3_8B_VOCAB - 1, 75968],
            ],
            dtype=torch.int64,
        )
        grad_out = torch.randn(*token_ids.shape, hidden, dtype=torch.bfloat16, generator=gen)

        w_unsharded = weight_full.clone().requires_grad_()
        out_full = op(token_ids, w_unsharded)
        _assert_bit_equal(out_full, weight_full[token_ids])
        _assert_bit_equal(op.forward_fp32(token_ids, weight_full), weight_full[token_ids].float())
        out_full.backward(grad_out)
        assert w_unsharded.grad is not None

        # Out-of-range full-vocab IDs fail closed.
        with pytest.raises(RuntimeError, match="token ids must be in"):
            op(torch.tensor([-1, 0], dtype=torch.int64), weight_full)
        with pytest.raises(RuntimeError, match="token ids must be in"):
            op(torch.tensor([0, _QWEN3_8B_VOCAB], dtype=torch.int64), weight_full)

        # Complete 4-shard TP4 partition covering [0, 151936).
        partial_outputs = []
        shard_grads = []
        for rank in range(4):
            start = rank * _QWEN3_8B_TP4_SHARD
            end = start + _QWEN3_8B_TP4_SHARD
            w_shard = weight_full[start:end].detach().clone().requires_grad_()
            y_partial = op(
                token_ids,
                w_shard,
                vocab_start_index=start,
                vocab_end_index=end,
                reduce_output=False,
            )
            in_shard = (token_ids >= start) & (token_ids < end)
            assert torch.equal(y_partial[~in_shard], torch.zeros_like(y_partial[~in_shard]))
            y_partial.backward(grad_out)
            assert w_shard.grad is not None
            partial_outputs.append(y_partial.detach())
            shard_grads.append(w_shard.grad.detach())

        _assert_bit_equal(_balanced_tree_sum_list(partial_outputs), out_full.detach())
        _assert_bit_equal(torch.cat(shard_grads, dim=0), w_unsharded.grad.detach())

    def test_qwen3_8b_hidden_width_contract(self, cpu_ascend_op):
        """Full Qwen3-8B hidden width (4096, bf16) with compact vocab on CPU."""
        op, _ = cpu_ascend_op
        gen = torch.Generator().manual_seed(565)
        weight = torch.randn(16, _QWEN3_8B_HIDDEN, dtype=torch.bfloat16, generator=gen)
        token_ids = torch.tensor([[0, 5, 5, 15], [15, 3, 5, 0]], dtype=torch.int64)
        grad_out = torch.randn(2, 4, _QWEN3_8B_HIDDEN, dtype=torch.bfloat16, generator=gen)

        w_req = weight.clone().requires_grad_()
        out = op(token_ids, w_req)
        assert out.shape == (2, 4, _QWEN3_8B_HIDDEN)
        _assert_bit_equal(out, weight[token_ids])
        _assert_bit_equal(op.forward_fp32(token_ids, weight), weight[token_ids].float())
        _assert_bit_equal(op(token_ids[0:1, 1:2], weight), out.detach()[0:1, 1:2])

        out.backward(grad_out)
        expected_grad = _fixed_order_grad_weight_reference(
            token_ids,
            grad_out,
            weight_shape=(16, _QWEN3_8B_HIDDEN),
            weight_dtype=torch.bfloat16,
        )
        assert w_req.grad is not None
        _assert_bit_equal(w_req.grad, expected_grad)

    def test_injectable_deterministic_reduce_hook(self, cpu_ascend_op):
        op, _ = cpu_ascend_op
        weight = torch.randn(8, 4, dtype=torch.float32)
        token_ids = torch.tensor([8, 9, 0], dtype=torch.int64)
        called = []

        def custom_reduce(x: torch.Tensor) -> torch.Tensor:
            called.append(tuple(x.shape))
            return x + 1.0

        out = op(
            token_ids,
            weight,
            vocab_start_index=8,
            reduce_output=True,
            deterministic_reduce=custom_reduce,
        )
        assert called == [(3, 4)]
        _assert_bit_equal(out[0], weight[0] + 1.0)
        _assert_bit_equal(out[2], torch.ones(4))

        called.clear()
        with pytest.raises(
            ValueError,
            match="deterministic_reduce cannot be set when reduce_output=False",
        ):
            op(
                token_ids,
                weight,
                vocab_start_index=8,
                reduce_output=False,
                deterministic_reduce=custom_reduce,
            )
        assert called == []

        out_unreduced = op(
            token_ids,
            weight,
            vocab_start_index=8,
            reduce_output=False,
        )
        _assert_bit_equal(out_unreduced[2], torch.zeros(4))

    @requires_gloo
    @pytest.mark.parametrize("world_size", [2, 4])
    def test_multi_rank_gloo_tp_sharded_forward_and_backward_bitwise(self, world_size):
        ctx = mp.get_context("spawn")
        with tempfile.TemporaryDirectory() as tmpdir:
            init_method = (Path(tmpdir) / "gloo_init").as_uri()
            result_queue = ctx.Queue()
            done_event = ctx.Event()
            processes = [
                ctx.Process(
                    target=_gloo_sharded_embedding_worker,
                    args=(rank, world_size, init_method, result_queue, done_event),
                )
                for rank in range(world_size)
            ]
            for proc in processes:
                proc.start()

            results = []
            try:
                for _ in processes:
                    results.append(result_queue.get(timeout=45))
            except queue.Empty:
                done_event.set()
                for proc in processes:
                    if proc.is_alive():
                        proc.terminate()
                pytest.fail(f"timed out waiting for Gloo TP{world_size} workers")
            finally:
                done_event.set()
                for proc in processes:
                    proc.join(timeout=10)
                    if proc.is_alive():
                        proc.terminate()

        sorted_results = sorted(results, key=lambda item: item["rank"])
        for res in sorted_results:
            assert res["ok"], f"rank {res['rank']} failed: {res.get('error')}"

        for case_key in sorted_results[0]["cases"]:
            dtype_name, _ = case_key
            for res in sorted_results:
                case = res["cases"][case_key]
                assert case["fwd_exact"], f"rank {res['rank']} {case_key} forward bit mismatch"
                assert case["bwd_exact"], f"rank {res['rank']} {case_key} backward bit mismatch"
            full_grad = torch.cat(
                [
                    _raw_bits_to_tensor(*res["cases"][case_key]["grad_shard"], dtype_name)
                    for res in sorted_results
                ],
                dim=0,
            )
            grad_ref = _raw_bits_to_tensor(
                *sorted_results[0]["cases"][case_key]["grad_ref"], dtype_name
            )
            _assert_bit_equal(full_grad, grad_ref)


class TestAscendEmbeddingCPUValidation:
    def test_rejects_non_npu_by_default(self, monkeypatch):
        stub = _FaithfulEmbeddingAscendStub()
        monkeypatch.setattr(ascend_emb, "_C_npu", stub)
        monkeypatch.setattr(ascend_emb, "_NPU_EXT_AVAILABLE", True)
        op = ascend_emb.AscendEmbeddingOp()
        with pytest.raises(RuntimeError, match="Ascend NPU"):
            op(torch.tensor([0, 1]), torch.randn(4, 8))

    def test_rejects_invalid_inputs_and_shard_bounds(self, cpu_ascend_op):
        op, _ = cpu_ascend_op
        ids = torch.tensor([0, 1], dtype=torch.int64)
        weight = torch.randn(8, 4, dtype=torch.float32)

        # Invalid token_ids dtypes
        with pytest.raises(TypeError, match="integer dtype"):
            op(torch.tensor([0.0, 1.0], dtype=torch.float32), weight)
        with pytest.raises(TypeError, match="integer dtype"):
            op(torch.tensor([True, False], dtype=torch.bool), weight)
        with pytest.raises(TypeError, match="integer dtype"):
            op(torch.zeros(2, dtype=torch.complex64), weight)

        # Invalid weight shapes & dtypes
        with pytest.raises(ValueError, match="2D"):
            op(ids, torch.randn(8))
        with pytest.raises(ValueError, match="2D"):
            op(ids, torch.randn(2, 4, 4))
        with pytest.raises(ValueError, match="positive vocab"):
            op(ids, torch.empty(0, 4))
        with pytest.raises(TypeError, match="bf16/fp16/fp32"):
            op(ids, torch.randn(8, 4, dtype=torch.float64))
        with pytest.raises(TypeError, match="bf16/fp16/fp32"):
            op(ids, torch.zeros(8, 4, dtype=torch.int32))

        # Device mismatch
        with pytest.raises(RuntimeError, match="Ascend NPU|same device"):
            op(ids, torch.empty(8, 4, device="meta"))

        # Invalid shard bounds and mismatched sharding args
        with pytest.raises(ValueError, match="vocab_end_index cannot be set"):
            op(ids, weight, vocab_end_index=8)
        with pytest.raises(ValueError, match="tp_group requires vocab_start_index"):
            op(ids, weight, tp_group=object())
        with pytest.raises(ValueError, match="deterministic_reduce requires vocab_start_index"):
            op(ids, weight, deterministic_reduce=lambda x: x)
        with pytest.raises(TypeError, match="vocab_start_index must be an int"):
            op(ids, weight, vocab_start_index=True)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="vocab_end_index must be an int"):
            op(ids, weight, vocab_start_index=0, vocab_end_index=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Invalid shard bounds"):
            op(ids, weight, vocab_start_index=-1)
        with pytest.raises(ValueError, match="Invalid shard bounds"):
            op(ids, weight, vocab_start_index=8, vocab_end_index=8)
        with pytest.raises(ValueError, match="Shard span"):
            op(ids, weight, vocab_start_index=0, vocab_end_index=10)
        with pytest.raises(TypeError, match="callable"):
            op(ids, weight, vocab_start_index=0, deterministic_reduce="not_callable")  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="torch.distributed"):
            op(ids, weight, vocab_start_index=0, tp_group=object(), reduce_output=True)

        # Bad deterministic_reduce return values
        with pytest.raises(TypeError, match="must return a torch.Tensor"):
            op(ids, weight, vocab_start_index=0, deterministic_reduce=lambda _: 123)  # type: ignore[arg-type,return-value]
        with pytest.raises(ValueError, match="must match input shape, dtype, and device"):
            op(ids, weight, vocab_start_index=0, deterministic_reduce=lambda x: x.to(torch.float16))

        # Unsharded out-of-range token_ids fail closed
        with pytest.raises(RuntimeError, match="token ids must be in"):
            op(torch.tensor([-1, 0], dtype=torch.int64), weight)
        with pytest.raises(RuntimeError, match="token ids must be in"):
            op(torch.tensor([0, 8], dtype=torch.int64), weight)

    def test_sharded_without_reducer_fails_closed_unless_explicit_local_shard(
        self, cpu_ascend_op, monkeypatch
    ):
        """Sharded calls with reduce_output=True must fail closed without a reducer/tp_group."""
        op, _ = cpu_ascend_op
        ids = torch.tensor([0, 8, 9, 15], dtype=torch.int64)
        weight = torch.randn(8, 4, dtype=torch.float32)

        # Partial shard with default reduce_output=True and no tp_group/deterministic_reduce
        with pytest.raises(ValueError, match="requires either tp_group or deterministic_reduce"):
            op(ids, weight, vocab_start_index=8, vocab_end_index=16)
        with pytest.raises(ValueError, match="requires either tp_group or deterministic_reduce"):
            op.forward_fp32(ids, weight, vocab_start_index=8, vocab_end_index=16)
        # Rank-0 shard (vocab_start_index=0) also fails closed when reduce_output=True has no
        # reducer, preventing rank-0 silent truncation when tp_group is omitted.
        with pytest.raises(ValueError, match="requires either tp_group or deterministic_reduce"):
            op(ids, weight, vocab_start_index=0, vocab_end_index=8)
        # Empty token_ids still validates shard/reducer contract before early return.
        with pytest.raises(ValueError, match="requires either tp_group or deterministic_reduce"):
            op(
                torch.empty((0,), dtype=torch.int64),
                weight,
                vocab_start_index=8,
                vocab_end_index=16,
            )
        # Direct helper call also fails closed instead of silently returning unreduced tensor.
        with pytest.raises(ValueError, match="requires either tp_group or deterministic_reduce"):
            ascend_emb._deterministic_tp_reduce(torch.zeros(2, 4))

        # Explicit local-shard-only opt-out succeeds cleanly.
        local_out = op(ids, weight, vocab_start_index=8, vocab_end_index=16, reduce_output=False)
        assert torch.equal(local_out[0], torch.zeros(4))
        _assert_bit_equal(local_out[1], weight[0])
        _assert_bit_equal(local_out[3], weight[7])

        # Legitimate single-card / TP=1 full-vocab call (vocab_start_index=None) succeeds.
        full_ids = torch.tensor([0, 1, 7], dtype=torch.int64)
        _assert_bit_equal(op(full_ids, weight), weight[full_ids])

        # Legitimate TP=1 group with vocab_start_index=0 succeeds; non-zero offset with TP=1 fails.
        monkeypatch.setattr(dist, "is_available", lambda: True)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_world_size", lambda group=None: 1)
        tp1_group = object()
        out_tp1 = op(
            full_ids,
            weight,
            vocab_start_index=0,
            vocab_end_index=8,
            tp_group=tp1_group,
            reduce_output=True,
        )
        _assert_bit_equal(out_tp1, weight[full_ids])
        with pytest.raises(ValueError, match="multi-rank tp_group"):
            op(
                ids,
                weight,
                vocab_start_index=8,
                vocab_end_index=16,
                tp_group=tp1_group,
                reduce_output=True,
            )

    def test_tp_reduce_all_reduce_failure_fails_closed_without_all_gather_fallback(
        self, cpu_ascend_op, monkeypatch
    ):
        """An all_reduce failure must propagate fail-closed and NEVER fall back to all_gather."""
        from rl_engine.distributed.algorithms import collectives as collectives_mod

        op, _ = cpu_ascend_op
        ids = torch.tensor([0, 1], dtype=torch.int64)
        weight = torch.randn(8, 4, dtype=torch.float32)
        tp_group = object()

        all_reduce_calls = 0
        all_gather_calls = 0

        class _FailingCollective:
            def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
                nonlocal all_reduce_calls
                all_reduce_calls += 1
                raise RuntimeError("simulated rank-local all_reduce failure")

        def _forbid_all_gather(*_args, **_kwargs):
            nonlocal all_gather_calls
            all_gather_calls += 1
            raise AssertionError("dist.all_gather fallback must never be invoked")

        monkeypatch.setattr(dist, "is_available", lambda: True)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
        monkeypatch.setattr(
            ascend_emb,
            "_should_use_platform_npu_collective",
            lambda _device, _world_size: True,
        )
        monkeypatch.setattr(
            collectives_mod,
            "collective_for_group",
            lambda *_args, **_kwargs: _FailingCollective(),
        )
        monkeypatch.setattr(dist, "all_gather", _forbid_all_gather)

        with pytest.raises(RuntimeError, match="simulated rank-local all_reduce failure"):
            op(
                ids,
                weight,
                vocab_start_index=0,
                vocab_end_index=8,
                tp_group=tp_group,
                reduce_output=True,
            )
        assert all_reduce_calls == 1
        assert all_gather_calls == 0

        # Failure while acquiring the chosen platform collective also propagates without fallback.
        def _failing_collective_lookup(*_args, **_kwargs):
            raise RuntimeError("simulated collective_for_group failure")

        monkeypatch.setattr(collectives_mod, "collective_for_group", _failing_collective_lookup)
        with pytest.raises(RuntimeError, match="simulated collective_for_group failure"):
            ascend_emb._deterministic_tp_reduce(torch.ones(2, 4), tp_group=tp_group)
        assert all_gather_calls == 0

        # Returning None on the platform collective branch also fails closed without fallback.
        monkeypatch.setattr(collectives_mod, "collective_for_group", lambda *_args, **_kwargs: None)
        with pytest.raises(RuntimeError, match="expected a platform deterministic collective"):
            ascend_emb._deterministic_tp_reduce(torch.ones(2, 4), tp_group=tp_group)
        assert all_gather_calls == 0

    def test_platform_collective_selection_is_deterministic_without_comms(self, monkeypatch):
        """Collective path selection depends solely on static device/world_size/extension state."""
        full_ext = SimpleNamespace(
            deterministic_collective_create=object(),
            deterministic_collective_destroy=object(),
            deterministic_collective_stage=object(),
            deterministic_collective_reduce=object(),
        )
        partial_ext = SimpleNamespace(deterministic_collective_create=object())
        npu_dev = SimpleNamespace(type="npu", index=0)
        npu_no_idx = SimpleNamespace(type="npu", index=None)
        cpu_dev = SimpleNamespace(type="cpu", index=None)

        monkeypatch.setattr(ascend_emb, "_NPU_EXT_AVAILABLE", True)
        monkeypatch.setattr(ascend_emb, "_C_npu", full_ext)
        for ws in (2, 4, 8):
            assert ascend_emb._should_use_platform_npu_collective(npu_dev, ws) is True
        for ws in (1, 3, 6, 16):
            assert ascend_emb._should_use_platform_npu_collective(npu_dev, ws) is False
        assert ascend_emb._should_use_platform_npu_collective(npu_no_idx, 2) is False
        assert ascend_emb._should_use_platform_npu_collective(cpu_dev, 2) is False

        monkeypatch.setattr(ascend_emb, "_C_npu", partial_ext)
        assert ascend_emb._should_use_platform_npu_collective(npu_dev, 2) is False

        monkeypatch.setattr(ascend_emb, "_NPU_EXT_AVAILABLE", False)
        monkeypatch.setattr(ascend_emb, "_C_npu", full_ext)
        assert ascend_emb._should_use_platform_npu_collective(npu_dev, 2) is False

    def test_rejects_deterministic_reduce_with_reduce_output_false(self, cpu_ascend_op):
        """Passing deterministic_reduce with reduce_output=False must fail closed."""
        op, _ = cpu_ascend_op
        ids = torch.tensor([0, 1], dtype=torch.int64)
        weight = torch.randn(8, 4, dtype=torch.float32)

        with pytest.raises(
            ValueError,
            match="deterministic_reduce cannot be set when reduce_output=False",
        ):
            op(
                ids,
                weight,
                vocab_start_index=0,
                vocab_end_index=8,
                reduce_output=False,
                deterministic_reduce=lambda x: x,
            )
        with pytest.raises(
            ValueError,
            match="deterministic_reduce cannot be set when reduce_output=False",
        ):
            op.forward_fp32(
                ids,
                weight,
                vocab_start_index=0,
                vocab_end_index=8,
                reduce_output=False,
                deterministic_reduce=lambda x: x,
            )

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("output_fp32", [False, True])
    def test_sharded_backward_with_zero_in_shard_tokens_returns_exact_zeros(
        self, cpu_ascend_op, monkeypatch, dtype, output_fp32
    ):
        """When shard filtering leaves 0 in-shard tokens, backward returns exact zeros."""
        op, _ = cpu_ascend_op
        weight = torch.randn(8, 16, dtype=dtype, requires_grad=True)
        # All token IDs fall outside the local shard [8, 16) (both below and above).
        ids = torch.tensor([[0, 1, 7], [16, 20, 31]], dtype=torch.int64)

        def _forbid_grad_weight_helper(*_args, **_kwargs):
            raise AssertionError(
                "_deterministic_embedding_grad_weight must not be called "
                "when post-filter ids are empty"
            )

        monkeypatch.setattr(
            ascend_emb,
            "_deterministic_embedding_grad_weight",
            _forbid_grad_weight_helper,
        )

        if output_fp32:
            out = op.forward_fp32(
                ids,
                weight,
                vocab_start_index=8,
                vocab_end_index=16,
                reduce_output=False,
            )
        else:
            out = op(
                ids,
                weight,
                vocab_start_index=8,
                vocab_end_index=16,
                reduce_output=False,
            )

        _assert_bit_equal(out, torch.zeros_like(out))
        out.backward(torch.randn_like(out))
        assert weight.grad is not None
        assert weight.grad.shape == weight.shape
        assert weight.grad.dtype == weight.dtype
        assert weight.grad.device == weight.device
        _assert_bit_equal(weight.grad, torch.zeros_like(weight))

    def test_collective_prefers_npu_when_transfer_to_npu_enables_cuda_is_available(
        self, monkeypatch
    ):
        """Under transfer_to_npu, cuda.is_available() and _npu_available() are both True."""
        from rl_engine.distributed.algorithms import collectives as collectives_mod

        real_device = torch.device

        def _fake_device(*args, **kwargs):
            if args and isinstance(args[0], str) and args[0].startswith("npu"):
                if ":" in args[0]:
                    _, idx_str = args[0].split(":", 1)
                    return SimpleNamespace(type="npu", index=int(idx_str))
                idx = args[1] if len(args) > 1 else None
                return SimpleNamespace(type="npu", index=idx)
            if args and isinstance(args[0], SimpleNamespace) and args[0].type == "npu":
                return args[0]
            return real_device(*args, **kwargs)

        def _forbid_cuda(*_args, **_kwargs):
            raise AssertionError("CUDA path must not be selected when _npu_available() is True")

        npu_hooks: list[str] = []

        monkeypatch.setattr(collectives_mod, "_COLLECTIVES", {})
        monkeypatch.setattr(collectives_mod, "_npu_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "current_device", _forbid_cuda)
        monkeypatch.setattr(
            torch,
            "npu",
            SimpleNamespace(current_device=lambda: 1, synchronize=lambda _d: None),
            raising=False,
        )
        monkeypatch.setattr(torch, "device", _fake_device)
        monkeypatch.setattr(dist, "is_available", lambda: True)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_rank", lambda group=None: 0)
        monkeypatch.setattr(dist, "get_world_size", lambda group=None: 2)
        monkeypatch.setattr(
            collectives_mod.DeterministicCollective,
            "_load_cuda_extension",
            _forbid_cuda,
        )
        monkeypatch.setattr(
            collectives_mod.DeterministicCollective,
            "_create_cuda_state",
            _forbid_cuda,
        )
        monkeypatch.setattr(
            collectives_mod.DeterministicCollective,
            "_load_npu_extension",
            lambda self: npu_hooks.append("load_npu"),
        )
        monkeypatch.setattr(
            collectives_mod.DeterministicCollective,
            "_create_npu_state",
            lambda self: npu_hooks.append("create_npu"),
        )
        monkeypatch.setattr(
            collectives_mod.DeterministicCollective,
            "_synchronize_ranks",
            lambda self: npu_hooks.append("sync"),
        )

        group = object()
        direct = collectives_mod.DeterministicCollective(group=group, device=None)
        assert direct._backend == "npu"
        assert direct.device.type == "npu"
        assert direct.device.index == 1
        assert npu_hooks == ["load_npu", "create_npu", "sync"]

        ascend_calls: list[dict[str, object]] = []

        def _fake_ascend_collective(**kwargs):
            ascend_calls.append(kwargs)
            dev = kwargs.get("device")
            if dev is None:
                dev = _fake_device("npu", torch.npu.current_device())
            return SimpleNamespace(
                _backend="npu",
                device=dev,
                max_size_bytes=kwargs["max_size_bytes"],
                max_workspace_bytes=kwargs.get("max_workspace_bytes"),
            )

        monkeypatch.setattr(
            collectives_mod,
            "AscendDeterministicCollective",
            _fake_ascend_collective,
            raising=False,
        )

        factory_direct = collectives_mod.create_deterministic_collective(group=group, device=None)
        assert factory_direct._backend == "npu"
        assert factory_direct.device.type == "npu"
        assert factory_direct.device.index == 1
        assert len(ascend_calls) == 1

        cached = collectives_mod.collective_for_group(group, device=None)
        assert cached is not None
        assert cached._backend == "npu"
        assert cached.device.type == "npu"
        assert cached.device.index == 1
        assert len(ascend_calls) == 2
        # Subsequent lookup with int device=1 hits the same NPU cache entry without touching CUDA.
        assert collectives_mod.collective_for_group(group, device=1) is cached
        assert len(ascend_calls) == 2
