# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Transport, preflight, autograd and real-Gloo exchange tests for Ulysses SP."""

from __future__ import annotations

import copy
import json
import os
import socket
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from rl_engine.distributed.algorithms.ulysses_sp import (
    UlyssesRoleObservation,
    UlyssesSPError,
    UlyssesSPPreflightError,
    UlyssesSPTopology,
    UlyssesSPUnavailable,
    simulate_all_to_all_single,
    simulate_head_to_seq_sharded,
    simulate_seq_to_head_sharded,
    ulysses_backward_anchor,
    ulysses_head_to_seq_sharded,
    ulysses_seq_to_head_sharded,
    ulysses_seq_to_head_sharded_many,
)
from rl_engine.distributed.transports.ulysses import TorchDistributedUlyssesTransport
from rl_engine.models.qwen4.ulysses_sp import Qwen4GDNSPLayout, Qwen4QSASPLayout
from rl_engine.validation.common.tensor_comparison import raw_bitwise_equal

pytestmark = pytest.mark.ws2


class FakeDist:
    def __init__(
        self,
        *,
        backend: str = "gloo",
        rank: int = 0,
        world: int = 1,
        fail_gather: bool = False,
        non_callable_a2a: bool = False,
    ) -> None:
        self.backend = backend
        self.rank = rank
        self.world = world
        self.fail_gather = fail_gather
        if non_callable_a2a:
            self.all_to_all_single = None

    def is_available(self) -> bool:
        return True

    def is_initialized(self) -> bool:
        return True

    def get_backend(self, group=None) -> str:
        return self.backend

    def get_rank(self, group=None) -> int:
        return self.rank

    def get_world_size(self, group=None) -> int:
        return self.world

    def all_gather_object(self, object_list, obj, group=None) -> None:
        if self.fail_gather:
            raise RuntimeError("gather boom")
        object_list[:] = [obj for _ in range(self.world)]

    def all_to_all_single(
        self, output, input, output_split_sizes=None, input_split_sizes=None, group=None
    ):
        assert self.world == 1
        output.copy_(input)


def _snapshot(rank: int = 0, world: int = 2, *, backend: str = "gloo") -> dict[str, Any]:
    supported = backend in {"gloo", "nccl"}
    return {
        "backend": backend,
        "backend_supported": supported,
        "backend_device_type": "cpu" if backend == "gloo" else "cuda",
        "api_available": True,
        "group_rank": rank,
        "group_world_size": world,
        "configured_device": None,
        "current_cuda_device": None,
        "observe_error": None,
    }


class _CustomTransport:
    def __init__(
        self,
        *,
        rank: int = 0,
        world: int = 2,
        preflight_fn=None,
        a2a_fn=None,
        snapshot_fn=None,
        name: str = "custom",
    ) -> None:
        self.rank = rank
        self.world_size = world
        self._preflight_fn = preflight_fn
        self._a2a_fn = a2a_fn
        self._snapshot_fn = snapshot_fn
        self.name = name
        self.observe_calls = 0
        self.preflight_calls = 0
        self.fail_preflight = False
        self.a2a_fail = False

    def observe(self):
        self.observe_calls += 1
        if self._snapshot_fn is not None:
            return self._snapshot_fn()
        return _snapshot(self.rank, self.world_size)

    def preflight(self, record):
        self.preflight_calls += 1
        if self.fail_preflight:
            raise RuntimeError("preflight runtime boom")
        if self._preflight_fn is not None:
            return self._preflight_fn(record)
        return (record,)

    def all_to_all_single(self, input, *, input_split_sizes, output_split_sizes):
        if self.a2a_fail:
            raise RuntimeError("a2a runtime boom")
        if self._a2a_fn is not None:
            return self._a2a_fn(input, input_split_sizes, output_split_sizes)
        raise AssertionError("not reached")


def _peer_records(local_record, world: int = 2, *, peer_rank: int = 1):
    records = [copy.deepcopy(local_record) for _ in range(world)]
    for idx, record in enumerate(records):
        record["sp_rank"] = idx
        record["transport"]["group_rank"] = idx
    return tuple(records)


def test_transport_constructor_observe_and_argument_validation():
    fake = FakeDist()
    with pytest.raises(UlyssesSPError):
        TorchDistributedUlyssesTransport(device=True, dist_module=fake)
    with pytest.raises(UlyssesSPError):
        TorchDistributedUlyssesTransport(device="cuda:bad", dist_module=fake)
    for bad_device in ("cuda:١", "cuda:²"):
        with pytest.raises(UlyssesSPError):
            TorchDistributedUlyssesTransport(device=bad_device, dist_module=fake)
    with pytest.raises(UlyssesSPError):
        TorchDistributedUlyssesTransport(device=-1, dist_module=fake)
    with pytest.raises(UlyssesSPUnavailable):
        TorchDistributedUlyssesTransport(dist_module=object())
    transport = TorchDistributedUlyssesTransport(device="cpu", dist_module=fake)
    obs = transport.observe()
    assert obs["backend"] == "gloo" and obs["backend_supported"] is True
    assert obs["backend_device_type"] == "cpu" and obs["api_available"] is True
    assert obs["group_rank"] == 0 and obs["group_world_size"] == 1
    assert obs["configured_device"] == "cpu" and obs["observe_error"] is None
    # rccl / unknown fail-closed observation.
    rccl = TorchDistributedUlyssesTransport(dist_module=FakeDist(backend="rccl")).observe()
    assert rccl["backend"] == "rccl" and rccl["backend_supported"] is False
    assert rccl["backend_device_type"] == "cuda"
    # Non-callable all_to_all_single is api_available False.
    non_callable = TorchDistributedUlyssesTransport(
        dist_module=FakeDist(non_callable_a2a=True)
    ).observe()
    assert non_callable["api_available"] is False
    # all_to_all_single local validation errors.
    t = torch.zeros(2, 3)
    with pytest.raises(UlyssesSPError):
        transport.all_to_all_single(t.t(), input_split_sizes=[2], output_split_sizes=[2])
    with pytest.raises(UlyssesSPError):
        transport.all_to_all_single(t, input_split_sizes=[1], output_split_sizes=[2])
    with pytest.raises(UlyssesSPError):
        transport.all_to_all_single(t, input_split_sizes=[True], output_split_sizes=[2])
    with pytest.raises(UlyssesSPError):
        transport.all_to_all_single(
            t.to(torch.complex64), input_split_sizes=[2], output_split_sizes=[2]
        )
    out = transport.all_to_all_single(t, input_split_sizes=[2], output_split_sizes=[2])
    assert torch.equal(out, t)
    int_out = transport.all_to_all_single(
        torch.ones(2, dtype=torch.int32), input_split_sizes=[2], output_split_sizes=[2]
    )
    assert int_out.dtype == torch.int32
    with pytest.raises(UlyssesSPUnavailable):
        TorchDistributedUlyssesTransport(dist_module=FakeDist(fail_gather=True)).preflight({"a": 1})


def test_generic_helper_validation_and_custom_transport_failures():
    topo = UlyssesSPTopology(2, 0, (2, 2))
    obs = [UlyssesRoleObservation(name="r", tensor=torch.zeros(2, 4, 3))]
    # Structural malformed preflight return is local Unavailable.
    bad_shape = _CustomTransport(preflight_fn=lambda record: (record,))
    with pytest.raises(UlyssesSPUnavailable):
        ulysses_seq_to_head_sharded_many(obs, topo, transport=bad_shape)

    # Structurally valid gathered list with malformed peer record is synchronized PreflightError.
    def malformed_peer(record):
        recs = [copy.deepcopy(record), copy.deepcopy(record)]
        recs[1]["sp_rank"] = 1
        recs[1]["transport"]["group_rank"] = 1
        recs[1]["roles"][0]["extra"] = "bad"
        return tuple(recs)

    with pytest.raises(UlyssesSPPreflightError):
        ulysses_seq_to_head_sharded_many(
            obs, topo, transport=_CustomTransport(preflight_fn=malformed_peer)
        )
    # Invalid layout_meta is folded for P>1 and hits synchronized preflight error.
    bad_meta_transport = _CustomTransport(preflight_fn=lambda record: _peer_records(record))
    with pytest.raises(UlyssesSPPreflightError):
        ulysses_seq_to_head_sharded_many(
            obs, topo, layout_meta={"bad": object()}, transport=bad_meta_transport
        )
    # Valid peer records + malformed all_to_all_single return -> Unavailable.
    bad_output = _CustomTransport(
        preflight_fn=lambda record: _peer_records(record),
        a2a_fn=lambda inp, ins, outs: torch.zeros(1),
    )
    with pytest.raises(UlyssesSPUnavailable):
        ulysses_seq_to_head_sharded_many(obs, topo, transport=bad_output)
    # Unsupported backend observation fails closed through preflight.
    rccl_transport = _CustomTransport(
        snapshot_fn=lambda: _snapshot(0, 2, backend="rccl"),
        preflight_fn=lambda record: _peer_records(record),
    )
    with pytest.raises(UlyssesSPPreflightError):
        ulysses_seq_to_head_sharded_many(obs, topo, transport=rccl_transport)
    # Backend normalization must already be canonical; raw uppercase rejected.
    upper_transport = _CustomTransport(
        snapshot_fn=lambda: _snapshot(0, 2, backend="GLOO"),
        preflight_fn=lambda record: _peer_records(record),
    )
    with pytest.raises(UlyssesSPPreflightError):
        ulysses_seq_to_head_sharded_many(obs, topo, transport=upper_transport)

    # Valid peer records and valid exchange pass.
    def valid_a2a(inp, ins, outs):
        assert tuple(inp.shape) == (4, 2, 3)
        return torch.cat([inp[i * 2 : (i + 1) * 2] for i in range(2)], dim=0)

    # With equal shards the sequence->head send is [P*S_r, H/P, D] and the
    # destination receives [T, H/P, D] = [4, 2, 3].
    ok_transport = _CustomTransport(
        preflight_fn=lambda record: _peer_records(record),
        a2a_fn=valid_a2a,
    )
    out = ulysses_seq_to_head_sharded_many(obs, topo, transport=ok_transport)[0]
    assert tuple(out.shape) == (4, 2, 3)
    inputs = [torch.full((2, 4, 3), float(r + 1), requires_grad=True) for r in range(2)]
    del inputs


def _free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _make_sharded_inputs(shards, h, d, *, dtype=torch.float32):
    per_rank = []
    for r, length in enumerate(shards):
        t = torch.arange(length * h * d, dtype=dtype).reshape(length, h, d) + r * 100
        per_rank.append(t)
    return per_rank


def _pattern(shape, *, dtype=torch.float32, offset=0.0):
    """Deterministic asymmetric CPU pattern with distinct token/head/dim values."""
    numel = 1
    for dim in shape:
        numel *= dim
    base = ((torch.arange(numel, dtype=torch.float32) % 23) - 11.0) * 0.125
    return (base.reshape(*shape) + float(offset)).to(dtype).contiguous()


def _assert_equal(a, b, label):
    assert raw_bitwise_equal(a, b), f"{label}: expected {b.tolist()} got {a.tolist()}"


def _worker_2rank(rank: int, port: int) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        transport = TorchDistributedUlyssesTransport(group=dist.group.WORLD)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            for shards, label in (((2, 2), "equal"), ((1, 5), "uneven"), ((0, 6), "zero")):
                topo = UlyssesSPTopology(2, rank, shards)
                per_rank = [
                    _pattern((length, 4, 3), dtype=dtype, offset=(r + 1) * 0.5)
                    for r, length in enumerate(shards)
                ]
                x = per_rank[rank].clone().requires_grad_(True)
                out = ulysses_seq_to_head_sharded(x, topo, transport=transport)
                expected = simulate_seq_to_head_sharded(per_rank, topo, num_heads=4)[rank]
                _assert_equal(out.detach(), expected, f"2rank {label} {dtype} fwd")
                total = shards[0] + shards[1]
                grads = [
                    _pattern((total, 2, 3), dtype=dtype, offset=(s + 1) * 0.25) for s in range(2)
                ]
                assert all(int(torch.count_nonzero(g).item()) > 0 for g in grads)
                out.backward(grads[rank])
                expected_grad = simulate_head_to_seq_sharded(grads, topo, num_heads=4)[rank]
                _assert_equal(x.grad, expected_grad, f"2rank {label} {dtype} bwd")
                assert tuple(x.grad.shape) == tuple(x.shape) and x.grad.dtype == dtype
                if shards[rank] > 0:
                    assert int(torch.count_nonzero(x.grad).item()) > 0
                # Inverse direction.
                y = expected.detach().clone().requires_grad_(True)
                back = ulysses_head_to_seq_sharded(y, topo, transport=transport)
                _assert_equal(back.detach(), per_rank[rank], f"2rank {label} {dtype} inv fwd")
                back_grads = [
                    _pattern((length, 4, 3), dtype=dtype, offset=(s + 1) * 0.75)
                    for s, length in enumerate(shards)
                ]
                back.backward(back_grads[rank])
                expected_y_grad = simulate_seq_to_head_sharded(back_grads, topo, num_heads=4)[rank]
                _assert_equal(y.grad, expected_y_grad, f"2rank {label} {dtype} inv bwd")
                assert tuple(y.grad.shape) == tuple(y.shape) and y.grad.dtype == dtype
        # Zero-loss anchor backward participates on both ranks for zero-token shards.
        topo_zero = UlyssesSPTopology(2, rank, (0, 6))
        anchor_inputs = [
            _pattern((length, 4, 3), dtype=torch.float32, offset=(r + 1) * 0.5)
            for r, length in enumerate((0, 6))
        ]
        x_anchor = anchor_inputs[rank].clone().requires_grad_(True)
        y_anchor = ulysses_seq_to_head_sharded(x_anchor, topo_zero, transport=transport)
        loss = y_anchor.float().sum() * 0.0 + ulysses_backward_anchor(y_anchor)
        loss.backward()
        assert x_anchor.grad is not None
        assert tuple(x_anchor.grad.shape) == tuple(x_anchor.shape)
        assert x_anchor.grad.dtype == torch.float32
        assert int(torch.count_nonzero(x_anchor.grad).item()) == 0

        topo = UlyssesSPTopology(2, rank, (2, 2))
        qsa = Qwen4QSASPLayout(topo, dense_proxy=True)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            q_inputs = [_pattern((2, 16, 256), dtype=dtype, offset=(r + 1) * 0.5) for r in range(2)]
            k_inputs = [_pattern((2, 2, 256), dtype=dtype, offset=(r + 1) * 0.75) for r in range(2)]
            v_inputs = [_pattern((2, 2, 256), dtype=dtype, offset=(r + 1) * 1.0) for r in range(2)]
            expected_qsa = qsa.simulate_to_head_sharded(
                [(q_inputs[r], k_inputs[r], v_inputs[r]) for r in range(2)]
            )[rank]
            q = q_inputs[rank].clone().requires_grad_(True)
            k = k_inputs[rank].clone().requires_grad_(True)
            v = v_inputs[rank].clone().requires_grad_(True)
            oq, ok, ov = qsa.to_head_sharded(q, k, v, transport=transport)
            for observed, expected_t in zip((oq, ok, ov), expected_qsa, strict=True):
                _assert_equal(observed.detach(), expected_t, f"qsa sp2 {dtype}")
            grad_q = [_pattern((4, 8, 256), dtype=dtype, offset=(s + 1) * 0.25) for s in range(2)]
            grad_k = [_pattern((4, 1, 256), dtype=dtype, offset=(s + 1) * 0.5) for s in range(2)]
            grad_v = [_pattern((4, 1, 256), dtype=dtype, offset=(s + 1) * 0.75) for s in range(2)]
            loss = (oq * grad_q[rank]).sum() + (ok * grad_k[rank]).sum() + (ov * grad_v[rank]).sum()
            loss.backward()
            expected_dq = simulate_head_to_seq_sharded(grad_q, topo, num_heads=16)[rank]
            expected_dk = simulate_head_to_seq_sharded(grad_k, topo, num_heads=2)[rank]
            expected_dv = simulate_head_to_seq_sharded(grad_v, topo, num_heads=2)[rank]
            for name, grad, expected_g, input_t in (
                ("q", q.grad, expected_dq, q),
                ("k", k.grad, expected_dk, k),
                ("v", v.grad, expected_dv, v),
            ):
                assert grad is not None
                _assert_equal(grad, expected_g, f"qsa sp2 {name} bwd {dtype}")
                assert tuple(grad.shape) == tuple(input_t.shape) and grad.dtype == dtype
                assert int(torch.count_nonzero(grad).item()) > 0
            # Inverse QSA wrapper forward/backward.
            inv_inputs = [
                _pattern((4, 8, 256), dtype=dtype, offset=(r + 1) * 0.25) for r in range(2)
            ]
            inv_y = inv_inputs[rank].clone().requires_grad_(True)
            inv_back = qsa.to_sequence_sharded(inv_y, transport=transport)
            expected_inv = simulate_head_to_seq_sharded(inv_inputs, topo, num_heads=16)[rank]
            _assert_equal(inv_back.detach(), expected_inv, f"qsa sp2 inv {dtype}")
            inv_grads = [
                _pattern((2, 16, 256), dtype=dtype, offset=(s + 1) * 0.125) for s in range(2)
            ]
            inv_back.backward(inv_grads[rank])
            expected_inv_grad = simulate_seq_to_head_sharded(inv_grads, topo, num_heads=16)[rank]
            _assert_equal(inv_y.grad, expected_inv_grad, f"qsa sp2 inv bwd {dtype}")
        # QSA default (non-dense-proxy) SP2 fails closed via preflight.
        default_qsa = Qwen4QSASPLayout(topo)
        try:
            default_qsa.to_head_sharded(
                torch.zeros(2, 16, 256),
                torch.zeros(2, 2, 256),
                torch.zeros(2, 2, 256),
                transport=transport,
            )
        except UlyssesSPPreflightError:
            pass
        else:
            raise AssertionError("default QSA SP2 should fail closed")

        gdn = Qwen4GDNSPLayout(topo)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            g_inputs = [
                [_pattern((2, 16, 128), dtype=dtype, offset=(r + 1) * 0.5) for r in range(2)],
                [_pattern((2, 16, 128), dtype=dtype, offset=(r + 1) * 0.75) for r in range(2)],
                [_pattern((2, 32, 128), dtype=dtype, offset=(r + 1) * 1.0) for r in range(2)],
                [_pattern((2, 32, 128), dtype=dtype, offset=(r + 1) * 1.25) for r in range(2)],
                [_pattern((2, 32), dtype=dtype, offset=(r + 1) * 1.5) for r in range(2)],
                [_pattern((2, 32), dtype=dtype, offset=(r + 1) * 1.75) for r in range(2)],
            ]
            per_rank_gdn = [
                (
                    g_inputs[0][r],
                    g_inputs[1][r],
                    g_inputs[2][r],
                    g_inputs[3][r],
                    g_inputs[4][r],
                    g_inputs[5][r],
                )
                for r in range(2)
            ]
            exp_gdn = gdn.simulate_to_head_sharded(per_rank_gdn)[rank]
            args_r = [g_inputs[i][rank].clone().requires_grad_(True) for i in range(6)]
            outs = gdn.to_head_sharded(*args_r, transport=transport)
            for idx, (observed, expected_t) in enumerate(zip(outs, exp_gdn, strict=True)):
                _assert_equal(observed.detach(), expected_t, f"gdn sp2 role{idx} {dtype}")
            assert outs[4].ndim == 2 and outs[5].ndim == 2
            role_heads = (16, 16, 32, 32, 32, 32)
            out_shapes = ((4, 8, 128), (4, 8, 128), (4, 16, 128), (4, 16, 128), (4, 16), (4, 16))
            grad_cpu = [
                [
                    _pattern(shape, dtype=dtype, offset=(s + 1) * (0.125 * (role_i + 1)))
                    for s in range(2)
                ]
                for role_i, shape in enumerate(out_shapes)
            ]
            loss = sum((out * grad_cpu[i][rank]).sum() for i, out in enumerate(outs))
            loss.backward()
            for i, (arg, grads_rank, heads, shape) in enumerate(
                zip(args_r, grad_cpu, role_heads, out_shapes, strict=True)
            ):
                wire_grads = [g.unsqueeze(-1) if len(shape) == 2 else g for g in grads_rank]
                expected_g = simulate_head_to_seq_sharded(wire_grads, topo, num_heads=heads)[rank]
                if len(shape) == 2:
                    expected_g = expected_g.squeeze(-1)
                assert arg.grad is not None
                _assert_equal(arg.grad, expected_g, f"gdn sp2 role{i} bwd {dtype}")
                assert tuple(arg.grad.shape) == tuple(arg.shape) and arg.grad.dtype == dtype
                assert int(torch.count_nonzero(arg.grad).item()) > 0
            inv_inputs = [
                _pattern((4, 16, 128), dtype=dtype, offset=(r + 1) * 0.25) for r in range(2)
            ]
            inv_y = inv_inputs[rank].clone().requires_grad_(True)
            inv_back = gdn.to_sequence_sharded(inv_y, transport=transport)
            expected_inv = simulate_head_to_seq_sharded(inv_inputs, topo, num_heads=32)[rank]
            _assert_equal(inv_back.detach(), expected_inv, f"gdn sp2 inv {dtype}")
            inv_grads = [
                _pattern((2, 32, 128), dtype=dtype, offset=(s + 1) * 0.125) for s in range(2)
            ]
            inv_back.backward(inv_grads[rank])
            expected_inv_grad = simulate_seq_to_head_sharded(inv_grads, topo, num_heads=32)[rank]
            _assert_equal(inv_y.grad, expected_inv_grad, f"gdn sp2 inv bwd {dtype}")

        # Mixed requires_grad and unused outputs (None grad materialized as zero).
        mixed_base = [
            _pattern((2, 16, 128), offset=0.5),
            _pattern((2, 16, 128), offset=0.75),
            _pattern((2, 32, 128), offset=1.0),
            _pattern((2, 32, 128), offset=1.25),
            _pattern((2, 32), offset=1.5),
            _pattern((2, 32), offset=1.75),
        ]
        mixed_needs = (True, False, True, False, True, False)
        mixed_args = [mixed_base[i].clone().requires_grad_(mixed_needs[i]) for i in range(6)]
        mixed_outs = gdn.to_head_sharded(*mixed_args, transport=transport)
        mixed_loss = mixed_outs[0].sum() + mixed_outs[4].sum() * 0.5
        mixed_loss.backward()
        assert (
            mixed_args[1].grad is None and mixed_args[3].grad is None and mixed_args[5].grad is None
        )
        assert mixed_args[0].grad is not None and mixed_args[4].grad is not None
        assert mixed_args[2].grad is not None
        assert int(torch.count_nonzero(mixed_args[2].grad).item()) == 0
        expected_q_mixed = simulate_head_to_seq_sharded(
            [torch.ones(4, 8, 128), torch.ones(4, 8, 128)], topo, num_heads=16
        )[rank]
        _assert_equal(mixed_args[0].grad, expected_q_mixed, "mixed q grad")
        expected_a_mixed = simulate_head_to_seq_sharded(
            [torch.full((4, 16, 1), 0.5), torch.full((4, 16, 1), 0.5)], topo, num_heads=32
        )[rank].squeeze(-1)
        _assert_equal(mixed_args[4].grad, expected_a_mixed, "mixed a grad")
    finally:
        dist.destroy_process_group()


def _worker_4rank(rank: int, port: int) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=60),
    )
    try:
        transport = TorchDistributedUlyssesTransport()
        topo = UlyssesSPTopology(4, rank, (0, 2, 1, 3))
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            per_rank = [
                _pattern((length, 4, 3), dtype=dtype, offset=(r + 1) * 0.5)
                for r, length in enumerate((0, 2, 1, 3))
            ]
            x = per_rank[rank].clone().requires_grad_(True)
            out = ulysses_seq_to_head_sharded(x, topo, transport=transport)
            expected = simulate_seq_to_head_sharded(per_rank, topo, num_heads=4)[rank]
            _assert_equal(out.detach(), expected, f"4rank uneven/zero {dtype} fwd")
            grads = [_pattern((6, 1, 3), dtype=dtype, offset=(s + 1) * 0.25) for s in range(4)]
            assert all(int(torch.count_nonzero(g).item()) > 0 for g in grads)
            out.backward(grads[rank])
            exp_grad = simulate_head_to_seq_sharded(grads, topo, num_heads=4)[rank]
            _assert_equal(x.grad, exp_grad, f"4rank uneven/zero {dtype} bwd")
            if topo.shard_lengths[rank] > 0:
                assert int(torch.count_nonzero(x.grad).item()) > 0
            y = expected.detach().clone().requires_grad_(True)
            back = ulysses_head_to_seq_sharded(y, topo, transport=transport)
            _assert_equal(back.detach(), per_rank[rank], f"4rank inv {dtype} fwd")
            back_grads = [
                _pattern((length, 4, 3), dtype=dtype, offset=(s + 1) * 0.75)
                for s, length in enumerate(topo.shard_lengths)
            ]
            back.backward(back_grads[rank])
            expected_y_grad = simulate_seq_to_head_sharded(back_grads, topo, num_heads=4)[rank]
            _assert_equal(y.grad, expected_y_grad, f"4rank inv {dtype} bwd")
        # GDN SP4 wrapper forward/backward.
        sp4 = UlyssesSPTopology(4, rank, (1, 1, 1, 1))
        gdn = Qwen4GDNSPLayout(sp4)
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            q_in = [_pattern((1, 16, 128), dtype=dtype, offset=(r + 1) * 0.5) for r in range(4)]
            k_in = [_pattern((1, 16, 128), dtype=dtype, offset=(r + 1) * 0.75) for r in range(4)]
            v_in = [_pattern((1, 32, 128), dtype=dtype, offset=(r + 1) * 1.0) for r in range(4)]
            z_in = [_pattern((1, 32, 128), dtype=dtype, offset=(r + 1) * 1.25) for r in range(4)]
            a_in = [_pattern((1, 32), dtype=dtype, offset=(r + 1) * 1.5) for r in range(4)]
            b_in = [_pattern((1, 32), dtype=dtype, offset=(r + 1) * 1.75) for r in range(4)]
            per_rank_gdn = [
                (q_in[r], k_in[r], v_in[r], z_in[r], a_in[r], b_in[r]) for r in range(4)
            ]
            exp = gdn.simulate_to_head_sharded(per_rank_gdn)[rank]
            args_r = [
                q_in[rank].clone().requires_grad_(True),
                k_in[rank].clone().requires_grad_(True),
                v_in[rank].clone().requires_grad_(True),
                z_in[rank].clone().requires_grad_(True),
                a_in[rank].clone().requires_grad_(True),
                b_in[rank].clone().requires_grad_(True),
            ]
            outs = gdn.to_head_sharded(*args_r, transport=transport)
            for idx, (observed, expected_t) in enumerate(zip(outs, exp, strict=True)):
                _assert_equal(observed.detach(), expected_t, f"gdn sp4 role{idx} {dtype}")
            role_heads = (16, 16, 32, 32, 32, 32)
            out_shapes = ((4, 4, 128), (4, 4, 128), (4, 8, 128), (4, 8, 128), (4, 8), (4, 8))
            grad_cpu = [
                [
                    _pattern(shape, dtype=dtype, offset=(s + 1) * (0.125 * (role_i + 1)))
                    for s in range(4)
                ]
                for role_i, shape in enumerate(out_shapes)
            ]
            loss = sum((out * grad_cpu[i][rank]).sum() for i, out in enumerate(outs))
            loss.backward()
            for i, (arg, grads_rank, heads, shape) in enumerate(
                zip(args_r, grad_cpu, role_heads, out_shapes, strict=True)
            ):
                wire_grads = [g.unsqueeze(-1) if len(shape) == 2 else g for g in grads_rank]
                expected_g = simulate_head_to_seq_sharded(wire_grads, sp4, num_heads=heads)[rank]
                if len(shape) == 2:
                    expected_g = expected_g.squeeze(-1)
                assert arg.grad is not None
                _assert_equal(arg.grad, expected_g, f"gdn sp4 role{i} bwd {dtype}")
                assert tuple(arg.grad.shape) == tuple(arg.shape) and arg.grad.dtype == dtype
                assert int(torch.count_nonzero(arg.grad).item()) > 0
        # Non-default subgroup with group-local rank convention.
        sub01 = dist.new_group(ranks=[0, 1])
        sub23 = dist.new_group(ranks=[2, 3])
        sub = sub01 if rank < 2 else sub23
        sub_transport = TorchDistributedUlyssesTransport(group=sub)
        local_rank = dist.get_rank(sub)
        assert sub_transport.rank == local_rank and sub_transport.world_size == 2
        sub_topo = UlyssesSPTopology(2, local_rank, (1, 2))
        sub_inputs = [
            _pattern((length, 4, 3), dtype=torch.float32, offset=(r + 1) * 0.5)
            for r, length in enumerate((1, 2))
        ]
        x_sub = sub_inputs[local_rank].clone().requires_grad_(True)
        out_sub = ulysses_seq_to_head_sharded(x_sub, sub_topo, transport=sub_transport)
        expected_sub = simulate_seq_to_head_sharded(sub_inputs, sub_topo, num_heads=4)[local_rank]
        _assert_equal(out_sub.detach(), expected_sub, "subgroup fwd")
        sub_grads = [
            _pattern((3, 2, 3), dtype=torch.float32, offset=(s + 1) * 0.25) for s in range(2)
        ]
        out_sub.backward(sub_grads[local_rank])
        expected_sub_grad = simulate_head_to_seq_sharded(sub_grads, sub_topo, num_heads=4)[
            local_rank
        ]
        _assert_equal(x_sub.grad, expected_sub_grad, "subgroup bwd")
        # QSA SP4 unsupported negative.
        qsa4 = Qwen4QSASPLayout(sp4, dense_proxy=True)
        try:
            qsa4.to_sequence_sharded(torch.zeros(4, 4, 256), transport=transport)
        except UlyssesSPPreflightError:
            pass
        else:
            raise AssertionError("QSA SP4 should fail closed")
    finally:
        dist.destroy_process_group()


def _worker_sp1_reference_loop(rank: int, port: int) -> None:
    """Real 2-rank Gloo SP1-reference closed loop for GDN and QSA."""
    from rl_engine.validation.distributed.ulysses_sp import (
        gdn_per_head_reference,
        qsa_geometry_reference_attention,
    )

    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        transport = TorchDistributedUlyssesTransport()
        shards = (2, 2)
        total_tokens = 4
        start, end = (0, 2) if rank == 0 else (2, 4)
        topo = UlyssesSPTopology(2, rank, shards)

        # GDN: SP1 full reference -> token shard -> real Gloo exchange ->
        # local per-head reference -> real inverse exchange -> SP1 bit compare.
        hk, hv, k_dim, v_dim = 16, 32, 128, 128
        blocks = 2
        seqs = (2, 2)
        q_full = _pattern((total_tokens, hk, k_dim), offset=0.25)
        k_full = _pattern((total_tokens, hk, k_dim), offset=0.5)
        v_full = _pattern((total_tokens, hv, v_dim), offset=0.75)
        z_full = _pattern((total_tokens, hv, v_dim), offset=1.0)
        a_full = _pattern((total_tokens, hv), offset=1.25)
        b_full = _pattern((total_tokens, hv), offset=1.5)
        A_log = _pattern((hv,), offset=0.125)
        dt_bias = _pattern((hv,), offset=-0.125)
        initial_state = _pattern((blocks, hv, v_dim, k_dim), offset=0.1)
        indices = torch.arange(blocks, dtype=torch.int32)
        cu_parts = [0]
        for seq_len in seqs:
            cu_parts.append(cu_parts[-1] + seq_len)
        cu_seqlens = torch.tensor(cu_parts, dtype=torch.int32)
        full_mixed = torch.cat(
            (
                q_full.reshape(total_tokens, -1),
                k_full.reshape(total_tokens, -1),
                v_full.reshape(total_tokens, -1),
            ),
            dim=1,
        ).contiguous()
        scale = k_dim**-0.5
        sp1_out, sp1_state = gdn_per_head_reference(
            full_mixed,
            a_full,
            b_full,
            A_log,
            dt_bias,
            initial_state,
            indices,
            cu_seqlens,
            num_k_heads=hk,
            num_v_heads=hv,
            key_dim=k_dim,
            value_dim=v_dim,
            scale=scale,
            use_qk_l2norm=True,
        )
        gdn = Qwen4GDNSPLayout(topo)
        ex_q, ex_k, ex_v, ex_z, ex_a, ex_b = gdn.to_head_sharded(
            q_full[start:end].contiguous(),
            k_full[start:end].contiguous(),
            v_full[start:end].contiguous(),
            z_full[start:end].contiguous(),
            a_full[start:end].contiguous(),
            b_full[start:end].contiguous(),
            transport=transport,
        )
        del ex_z
        local_hk = hk // 2
        local_hv = hv // 2
        v_start = rank * local_hv
        ex_mixed = torch.cat(
            (
                ex_q.reshape(total_tokens, -1),
                ex_k.reshape(total_tokens, -1),
                ex_v.reshape(total_tokens, -1),
            ),
            dim=1,
        ).contiguous()
        local_out, local_state = gdn_per_head_reference(
            ex_mixed,
            ex_a,
            ex_b,
            A_log.narrow(0, v_start, local_hv),
            dt_bias.narrow(0, v_start, local_hv),
            initial_state.narrow(1, v_start, local_hv),
            indices,
            cu_seqlens,
            num_k_heads=local_hk,
            num_v_heads=local_hv,
            key_dim=k_dim,
            value_dim=v_dim,
            scale=scale,
            use_qk_l2norm=True,
        )
        restored_out = gdn.to_sequence_sharded(local_out, transport=transport)
        assert raw_bitwise_equal(restored_out, sp1_out[start:end].contiguous())
        assert raw_bitwise_equal(
            local_state, sp1_state[:, v_start : v_start + local_hv].contiguous()
        )

        # QSA: SP1 dense reference -> real exchange -> local reference ->
        # real inverse exchange -> SP1 output/LSE bit compare.
        docs = (2, 2)
        qq = _pattern((total_tokens, 16, 256), offset=0.025)
        kk = _pattern((total_tokens, 2, 256), offset=0.05)
        vv = _pattern((total_tokens, 2, 256), offset=0.075)
        sp1_q_out, sp1_lse = qsa_geometry_reference_attention(
            qq, kk, vv, document_lengths=docs, output_dtype=torch.float32
        )
        qsa = Qwen4QSASPLayout(topo, dense_proxy=True)
        eq, ek, ev = qsa.to_head_sharded(
            qq[start:end].contiguous(),
            kk[start:end].contiguous(),
            vv[start:end].contiguous(),
            transport=transport,
        )
        local_q_out, local_lse = qsa_geometry_reference_attention(
            eq, ek, ev, document_lengths=docs, output_dtype=torch.float32
        )
        q_heads = 16 // 2
        q_start = rank * q_heads
        assert raw_bitwise_equal(
            local_q_out, sp1_q_out[:, q_start : q_start + q_heads].contiguous()
        )
        assert raw_bitwise_equal(local_lse, sp1_lse[:, q_start : q_start + q_heads].contiguous())
        restored_q_out = qsa.to_sequence_sharded(local_q_out, transport=transport)
        assert raw_bitwise_equal(restored_q_out, sp1_q_out[start:end].contiguous())
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(int(os.environ.get("WORLD_SIZE", "1")) != 1, reason="spawn guard")
def test_real_gloo_2rank_exchange_and_wrappers():
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    mp.spawn(_worker_2rank, args=(_free_port(),), nprocs=2, join=True)


@pytest.mark.skipif(int(os.environ.get("WORLD_SIZE", "1")) != 1, reason="spawn guard")
def test_real_gloo_4rank_exchange_and_wrappers():
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    mp.spawn(_worker_4rank, args=(_free_port(),), nprocs=4, join=True)


@pytest.mark.skipif(int(os.environ.get("WORLD_SIZE", "1")) != 1, reason="spawn guard")
def test_real_gloo_sp1_reference_closed_loop():
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    mp.spawn(_worker_sp1_reference_loop, args=(_free_port(),), nprocs=2, join=True)


def _run_forked_workers(worker, args_list, *, timeout: float = 20.0) -> None:
    import multiprocessing as std_mp

    ctx = std_mp.get_context("fork")
    procs = [ctx.Process(target=worker, args=args) for args in args_list]
    for proc in procs:
        proc.start()
    deadline = time.monotonic() + timeout
    for proc in procs:
        proc.join(max(0.0, deadline - time.monotonic()))
    alive = [proc for proc in procs if proc.is_alive()]
    if alive:
        for proc in alive:
            proc.terminate()
        for proc in alive:
            proc.join(2.0)
            if proc.is_alive():
                proc.kill()
                proc.join(1.0)
        raise AssertionError(f"workers hung after {timeout}s")
    assert all(proc.exitcode == 0 for proc in procs), [proc.exitcode for proc in procs]


def _nested_scenario_input(scenario: str):
    """Build nested tensors in the parent process to avoid fork/threadpool deadlocks."""
    if scenario in ("gdn_nested_q", "gdn_nested_q_rank1"):
        return torch.nested.nested_tensor(
            [_pattern((1, 16, 128), offset=0.5), _pattern((1, 16, 128), offset=0.55)],
            layout=torch.strided,
        )
    if scenario == "qsa_nested_q":
        return torch.nested.nested_tensor(
            [_pattern((1, 16, 256), offset=0.5), _pattern((1, 16, 256), offset=0.55)],
            layout=torch.strided,
        )
    if scenario == "qsa_nested_out":
        return torch.nested.nested_tensor(
            [_pattern((2, 8, 256), offset=0.5), _pattern((2, 8, 256), offset=0.55)],
            layout=torch.strided,
        )
    if scenario == "gdn_nested_out":
        return torch.nested.nested_tensor(
            [_pattern((2, 16, 128), offset=0.5), _pattern((2, 16, 128), offset=0.55)],
            layout=torch.strided,
        )
    return None


def _invalid_input_worker(
    rank: int, port: int, scenario: str, result_dir: str, nested_input: Any = None
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=15),
    )
    try:
        transport = TorchDistributedUlyssesTransport()
        topo = UlyssesSPTopology(2, rank, (2, 2))
        outcome = "no_error"
        message = ""
        if scenario == "gdn_csr_a":
            gdn = Qwen4GDNSPLayout(topo)
            q = _pattern((2, 16, 128), offset=0.5)
            k = _pattern((2, 16, 128), offset=0.75)
            v = _pattern((2, 32, 128), offset=1.0)
            z = _pattern((2, 32, 128), offset=1.25)
            b = _pattern((2, 32), offset=1.5)
            if rank == 0:
                rows = torch.tensor([0, 2, 4], dtype=torch.int64)
                cols = torch.tensor([0, 1, 0, 1], dtype=torch.int64)
                vals = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32)
                a = torch.sparse_csr_tensor(rows, cols, vals, size=(2, 32), check_invariants=True)
            else:
                a = _pattern((2, 32), offset=1.75)
            try:
                gdn.to_head_sharded(q, k, v, z, a, b, transport=transport)
            except UlyssesSPPreflightError as exc:
                outcome = "preflight_error"
                message = str(exc)
            except Exception as exc:  # pragma: no cover - failure path probe
                outcome = f"other:{type(exc).__name__}:{exc}"
        elif scenario in ("gdn_nested_q", "gdn_nested_q_rank1"):
            gdn = Qwen4GDNSPLayout(topo)
            nested_rank = 0 if scenario == "gdn_nested_q" else 1
            q = nested_input if rank == nested_rank else _pattern((2, 16, 128), offset=0.5)
            k = _pattern((2, 16, 128), offset=0.75)
            v = _pattern((2, 32, 128), offset=1.0)
            z = _pattern((2, 32, 128), offset=1.25)
            a = _pattern((2, 32), offset=1.5)
            b = _pattern((2, 32), offset=1.75)
            try:
                gdn.to_head_sharded(q, k, v, z, a, b, transport=transport)
            except UlyssesSPPreflightError as exc:
                outcome = "preflight_error"
                message = str(exc)
            except Exception as exc:  # pragma: no cover - failure path probe
                outcome = f"other:{type(exc).__name__}:{exc}"
        elif scenario == "qsa_nested_q":
            qsa = Qwen4QSASPLayout(topo, dense_proxy=True)
            q = nested_input if rank == 0 else _pattern((2, 16, 256), offset=0.5)
            k = _pattern((2, 2, 256), offset=0.75)
            v = _pattern((2, 2, 256), offset=1.0)
            try:
                qsa.to_head_sharded(q, k, v, transport=transport)
            except UlyssesSPPreflightError as exc:
                outcome = "preflight_error"
                message = str(exc)
            except Exception as exc:  # pragma: no cover - failure path probe
                outcome = f"other:{type(exc).__name__}:{exc}"
        elif scenario == "gdn_nested_out":
            gdn = Qwen4GDNSPLayout(topo)
            out = nested_input if rank == 0 else _pattern((4, 16, 128), offset=0.5)
            try:
                gdn.to_sequence_sharded(out, transport=transport)
            except UlyssesSPPreflightError as exc:
                outcome = "preflight_error"
                message = str(exc)
            except Exception as exc:  # pragma: no cover - failure path probe
                outcome = f"other:{type(exc).__name__}:{exc}"
        elif scenario == "qsa_nested_out":
            qsa = Qwen4QSASPLayout(topo, dense_proxy=True)
            out = nested_input if rank == 0 else _pattern((4, 8, 256), offset=0.5)
            try:
                qsa.to_sequence_sharded(out, transport=transport)
            except UlyssesSPPreflightError as exc:
                outcome = "preflight_error"
                message = str(exc)
            except Exception as exc:  # pragma: no cover - failure path probe
                outcome = f"other:{type(exc).__name__}:{exc}"
        elif scenario == "sparse_grad":
            x = _pattern((2, 4, 3), offset=(rank + 1) * 0.5).requires_grad_(True)
            y = ulysses_seq_to_head_sharded(x, topo, transport=transport)
            if rank == 0:
                coords = torch.nonzero(torch.ones_like(y), as_tuple=False).T.contiguous()
                vals = torch.ones(y.numel(), dtype=y.dtype)
                grad = torch.sparse_coo_tensor(coords, vals, size=y.shape)
            else:
                grad = _pattern(y.shape, offset=(rank + 1) * 0.25)
            try:
                y.backward(grad)
            except UlyssesSPPreflightError as exc:
                outcome = "preflight_error"
                message = str(exc)
            except Exception as exc:  # pragma: no cover - failure path probe
                outcome = f"other:{type(exc).__name__}:{exc}"
        else:
            raise AssertionError(f"unknown scenario {scenario}")
        Path(result_dir, f"r{rank}_{scenario}.json").write_text(
            json.dumps({"rank": rank, "scenario": scenario, "outcome": outcome, "message": message})
        )
        assert outcome == "preflight_error", (rank, scenario, outcome, message)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "scenario",
    [
        "gdn_csr_a",
        "sparse_grad",
        "gdn_nested_q",
        "gdn_nested_q_rank1",
        "qsa_nested_q",
        "gdn_nested_out",
        "qsa_nested_out",
    ],
)
def test_single_rank_invalid_input_synchronized_preflight_without_hang(tmp_path, scenario):
    """One rank's invalid input must fail both ranks synchronously (no hang)."""
    result_dir = str(tmp_path)
    port = _free_port()
    nested_input = _nested_scenario_input(scenario)
    _run_forked_workers(
        _invalid_input_worker,
        [(rank, port, scenario, result_dir, nested_input) for rank in range(2)],
        timeout=20.0,
    )
    for rank in range(2):
        data = json.loads(Path(result_dir, f"r{rank}_{scenario}.json").read_text())
        assert data["outcome"] == "preflight_error", data
        if "nested" in scenario:
            assert "nested" in data["message"].lower(), data


def test_forward_single_observe_preflight_and_runtime_failure_mapping():
    topo = UlyssesSPTopology(2, 0, (2, 2))
    obs = [UlyssesRoleObservation(name="r", tensor=torch.zeros(2, 4, 3))]

    def valid_a2a(inp, ins, outs):
        return torch.cat([inp[0:2], inp[2:4]], dim=0)

    transport = _CustomTransport(
        preflight_fn=lambda record: _peer_records(record),
        a2a_fn=valid_a2a,
    )
    x = torch.zeros(2, 4, 3, requires_grad=True)
    out = ulysses_seq_to_head_sharded_many(
        [UlyssesRoleObservation(name="r", tensor=x)], topo, transport=transport
    )[0]
    assert transport.observe_calls == 1
    assert transport.preflight_calls == 1
    out.backward(torch.zeros_like(out))
    assert transport.observe_calls == 2
    assert transport.preflight_calls == 2
    # Preflight runtime failure wraps as Unavailable.
    failing_preflight = _CustomTransport(preflight_fn=lambda record: _peer_records(record))
    failing_preflight.fail_preflight = True
    with pytest.raises(UlyssesSPUnavailable):
        ulysses_seq_to_head_sharded_many(obs, topo, transport=failing_preflight)
    # all_to_all_single runtime failure wraps as Unavailable.
    failing_a2a = _CustomTransport(preflight_fn=lambda record: _peer_records(record))
    failing_a2a.a2a_fail = True
    with pytest.raises(UlyssesSPUnavailable):
        ulysses_seq_to_head_sharded_many(obs, topo, transport=failing_a2a)
    # Backward preflight failure maps to Unavailable.
    backward_fail = _CustomTransport(
        preflight_fn=lambda record: _peer_records(record),
        a2a_fn=valid_a2a,
    )
    y = torch.zeros(2, 4, 3, requires_grad=True)
    z = ulysses_seq_to_head_sharded_many(
        [UlyssesRoleObservation(name="r", tensor=y)], topo, transport=backward_fail
    )[0]
    backward_fail.fail_preflight = True
    with pytest.raises(UlyssesSPUnavailable):
        z.backward(torch.zeros_like(z))


def test_malformed_gathered_fields_and_observation_metadata_fail_cleanly():
    topo = UlyssesSPTopology(2, 0, (2, 2))
    obs = [UlyssesRoleObservation(name="r", tensor=torch.zeros(2, 4, 3))]

    def malformed_case(mutator):
        def make(record):
            recs = list(_peer_records(record))
            mutator(recs)
            return tuple(recs)

        return _CustomTransport(preflight_fn=make)

    mutators = [
        lambda recs: recs[1].update(transport=None),
        lambda recs: recs[1].update(input_split_sizes=5),
        lambda recs: recs[1].update(output_split_sizes={"bad": 1}),
        lambda recs: recs[1].update(topology=None),
        lambda recs: recs[1]["roles"].__setitem__(0, {"bad": "role"}),
        lambda recs: recs[1].update(layout_meta={"x": object()}),
    ]
    for mutate in mutators:
        with pytest.raises(UlyssesSPPreflightError):
            ulysses_seq_to_head_sharded_many(obs, topo, transport=malformed_case(mutate))
    # Malformed observation metadata folds at P>1 and raises UlyssesSPError at P=1.
    bad_obs_list = (
        {
            "name": "r",
            "tensor": torch.zeros(2, 4, 3),
            "expected_global_heads": "16",
        },
        {"name": "r", "tensor": torch.zeros(2, 4, 3), "original_shape": 5},
        {"name": "r", "tensor": torch.zeros(2, 4, 3), "expected_head_dim": []},
    )
    for bad_obs_kwargs in bad_obs_list:
        bad_obs = [UlyssesRoleObservation(**bad_obs_kwargs)]  # type: ignore[arg-type]
        with pytest.raises(UlyssesSPPreflightError):
            ulysses_seq_to_head_sharded_many(
                bad_obs,
                topo,
                transport=_CustomTransport(preflight_fn=lambda record: (record, record)),
            )
        p1 = UlyssesSPTopology.equal(1, 2)
        with pytest.raises(UlyssesSPError):
            ulysses_seq_to_head_sharded_many(bad_obs, p1)


def test_gathered_record_contradictions_rejected_with_preflight_error():
    topo = UlyssesSPTopology(2, 0, (2, 2))
    obs = [UlyssesRoleObservation(name="r", tensor=torch.zeros(2, 4, 3))]

    def make(mutator):
        def preflight(record):
            recs = list(_peer_records(record))
            mutator(recs)
            return tuple(recs)

        return _CustomTransport(preflight_fn=preflight)

    mutators = [
        lambda recs: recs[1]["transport"].update(api_available=False),
        lambda recs: recs[1]["transport"].update(group_world_size=3),
        lambda recs: recs[1]["roles"][0].update(observed_shape=[2, 4, 4]),
        lambda recs: recs[1]["roles"][0].update(observed_shape=None),
        lambda recs: recs[1]["topology"].update(shard_lengths=[2, None]),
        lambda recs: recs[1]["roles"][0].update(error="contradiction"),
        lambda recs: recs[1].update(general_errors=["contradiction"]),
        lambda recs: recs[1]["transport"].update(backend_supported=False),
        lambda recs: recs[1]["transport"].update(backend="GLOO"),
        lambda recs: recs[1]["transport"].update(backend_device_type="cuda"),
        lambda recs: recs[1]["transport"].update(configured_device="cuda:١"),
        lambda recs: recs[1]["topology"].update(sp_size=1, shard_lengths=[4], total_tokens=4),
    ]
    for mutate in mutators:
        with pytest.raises(UlyssesSPPreflightError):
            ulysses_seq_to_head_sharded_many(obs, topo, transport=make(mutate))


def test_mixed_topology_gathered_record_rejected_without_index_error():
    topo = UlyssesSPTopology(4, 0, (1, 1, 1, 1))
    obs = [UlyssesRoleObservation(name="r", tensor=torch.zeros(1, 16, 3))]

    def preflight(record):
        recs = list(_peer_records(record, world=4))
        # Peer at gather index 2 declares a smaller SP2 topology (2 shards).
        recs[2]["topology"] = {"sp_size": 2, "shard_lengths": [1, 1], "total_tokens": 2}
        return tuple(recs)

    with pytest.raises(UlyssesSPPreflightError):
        ulysses_seq_to_head_sharded_many(
            obs, topo, transport=_CustomTransport(world=4, preflight_fn=preflight)
        )


def test_snapshot_validation_rejects_wrong_cuda_tensor_index():
    from rl_engine.distributed.algorithms.ulysses_sp import _validate_transport_snapshot

    class T:
        rank = 0
        world_size = 2

    topo = UlyssesSPTopology(2, 0, (2, 2))
    snapshot = {
        "backend": "nccl",
        "backend_supported": True,
        "backend_device_type": "cuda",
        "api_available": True,
        "group_rank": 0,
        "group_world_size": 2,
        "configured_device": None,
        "current_cuda_device": 0,
        "observe_error": None,
    }
    errors: list[str] = []
    _validate_transport_snapshot(
        snapshot,
        topo,
        T(),
        "cuda",
        errors,
        group_supplied=False,
        common_device=torch.device("cuda", 1),
    )
    assert any("device index" in e for e in errors), errors


def test_snapshot_validation_rejects_non_ascii_cuda_device_index():
    from rl_engine.distributed.algorithms.ulysses_sp import _validate_transport_snapshot

    class T:
        rank = 0
        world_size = 2

    topo = UlyssesSPTopology(2, 0, (2, 2))
    snapshot = _snapshot(0, 2, backend="nccl")
    snapshot["current_cuda_device"] = 0
    snapshot["configured_device"] = "cuda:١"
    errors: list[str] = []
    _validate_transport_snapshot(
        snapshot,
        topo,
        T(),
        "cuda",
        errors,
        group_supplied=False,
    )
    assert any("configured_device" in e for e in errors), errors


def test_observe_queries_cuda_device_only_for_cuda_backends(monkeypatch):
    calls = {"is_available": 0, "current_device": 0}

    def fake_is_available():
        calls["is_available"] += 1
        return True

    def fake_current_device():
        calls["current_device"] += 1
        return 2

    monkeypatch.setattr(torch.cuda, "is_available", fake_is_available)
    monkeypatch.setattr(torch.cuda, "current_device", fake_current_device)

    gloo = TorchDistributedUlyssesTransport(dist_module=FakeDist(backend="gloo")).observe()
    assert gloo["backend_device_type"] == "cpu"
    assert gloo["current_cuda_device"] is None
    assert gloo["observe_error"] is None
    assert calls == {"is_available": 0, "current_device": 0}

    nccl = TorchDistributedUlyssesTransport(dist_module=FakeDist(backend="nccl")).observe()
    assert nccl["backend_device_type"] == "cuda"
    assert nccl["current_cuda_device"] == 2
    assert nccl["observe_error"] is None
    assert calls == {"is_available": 1, "current_device": 1}

    unknown = TorchDistributedUlyssesTransport(dist_module=FakeDist(backend="mpi")).observe()
    assert unknown["backend_device_type"] is None
    assert unknown["current_cuda_device"] is None
    assert calls == {"is_available": 1, "current_device": 1}


def test_gloo_observe_does_not_initialize_cuda_before_fork(monkeypatch, tmp_path):
    calls = {"is_available": 0, "current_device": 0}
    parent_state = {"cuda_initialized": False}

    def fake_is_available():
        calls["is_available"] += 1
        return True

    def fake_current_device():
        calls["current_device"] += 1
        parent_state["cuda_initialized"] = True
        return 0

    monkeypatch.setattr(torch.cuda, "is_available", fake_is_available)
    monkeypatch.setattr(torch.cuda, "current_device", fake_current_device)

    obs = TorchDistributedUlyssesTransport(dist_module=FakeDist(backend="gloo")).observe()
    assert obs["backend_device_type"] == "cpu"
    assert obs["current_cuda_device"] is None
    assert obs["observe_error"] is None
    assert calls == {"is_available": 0, "current_device": 0}

    # On a CUDA host the pre-fix observe() called torch.cuda.current_device() in
    # the parent process, so fork-started Gloo workers failed with
    # "Cannot re-initialize CUDA in forked subprocess". The guard mirrors that.
    def worker(rank: int, port: int, result_dir: str) -> None:
        if parent_state["cuda_initialized"]:
            raise RuntimeError("Cannot re-initialize CUDA in forked subprocess")
        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=30),
        )
        try:
            transport = TorchDistributedUlyssesTransport()
            snapshot = transport.observe()
            assert snapshot["current_cuda_device"] is None
            topo = UlyssesSPTopology(2, rank, (2, 2))
            per_rank = [
                torch.arange(length * 4 * 3, dtype=torch.float32).reshape(length, 4, 3) + r * 100
                for r, length in enumerate((2, 2))
            ]
            x = per_rank[rank].clone().requires_grad_(True)
            out = ulysses_seq_to_head_sharded(x, topo, transport=transport)
            expected = simulate_seq_to_head_sharded(per_rank, topo, num_heads=4)[rank]
            assert torch.equal(out.detach(), expected)
            Path(result_dir, f"r{rank}.json").write_text(
                json.dumps({"rank": rank, "current_cuda_device": snapshot["current_cuda_device"]})
            )
        finally:
            dist.destroy_process_group()

    port = _free_port()
    _run_forked_workers(worker, [(rank, port, str(tmp_path)) for rank in range(2)], timeout=30.0)
    assert calls == {"is_available": 0, "current_device": 0}
    for rank in range(2):
        data = json.loads(Path(tmp_path, f"r{rank}.json").read_text())
        assert data["current_cuda_device"] is None


def test_nested_tensors_rejected_by_algorithm_and_transport_helpers():
    nt = torch.nested.nested_tensor([torch.zeros(1, 4), torch.zeros(1, 4)], layout=torch.strided)
    topo = UlyssesSPTopology(1, 0, (2,))
    with pytest.raises(UlyssesSPError):
        simulate_seq_to_head_sharded([nt], topo, num_heads=4)
    with pytest.raises(UlyssesSPError):
        simulate_head_to_seq_sharded([nt], topo, num_heads=4)
    with pytest.raises(UlyssesSPError):
        simulate_all_to_all_single([nt], [[2]], [[2]])
    with pytest.raises(UlyssesSPError):
        ulysses_backward_anchor(nt.requires_grad_(True))
    transport = TorchDistributedUlyssesTransport(dist_module=FakeDist(world=1))
    with pytest.raises(UlyssesSPError):
        transport.all_to_all_single(nt, input_split_sizes=[2], output_split_sizes=[2])
