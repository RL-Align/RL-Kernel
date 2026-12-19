# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Transport, preflight, autograd and real-Gloo exchange tests for Ulysses SP."""

from __future__ import annotations

import copy
import os
import socket
from datetime import timedelta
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
    simulate_head_to_seq_sharded,
    simulate_seq_to_head_sharded,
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
        for shards, label in (((2, 2), "equal"), ((1, 5), "uneven"), ((0, 6), "zero")):
            topo = UlyssesSPTopology(2, rank, shards)
            per_rank = _make_sharded_inputs(shards, 4, 3)
            x = per_rank[rank].clone().requires_grad_(True)
            out = ulysses_seq_to_head_sharded(x, topo, transport=transport)
            expected = simulate_seq_to_head_sharded(per_rank, topo, num_heads=4)[rank]
            _assert_equal(out.detach(), expected, f"2rank {label} fwd")
            local_heads = 2
            grads = [
                torch.arange(shards[0] + shards[1], dtype=torch.float32)
                .reshape(-1, 1, 1)
                .expand(-1, local_heads, 3)
                .contiguous()
                * ((s + 1) * 7)
                for s in range(2)
            ]
            # Add a simple per-value offset so ranks differ.
            grads = [g + s for s, g in enumerate(grads)]
            out.backward(grads[rank])
            expected_grad = simulate_head_to_seq_sharded(grads, topo, num_heads=4)[rank]
            _assert_equal(x.grad, expected_grad, f"2rank {label} bwd")
            # Inverse direction.
            y = (
                simulate_seq_to_head_sharded(per_rank, topo, num_heads=4)[rank]
                .clone()
                .requires_grad_(True)
            )
            back = ulysses_head_to_seq_sharded(y, topo, transport=transport)
            _assert_equal(back.detach(), per_rank[rank], f"2rank {label} inv fwd")
            back_grads = _make_sharded_inputs(shards, 4, 3)
            back.backward(back_grads[rank])
            expected_y_grad = simulate_seq_to_head_sharded(back_grads, topo, num_heads=4)[rank]
            _assert_equal(y.grad, expected_y_grad, f"2rank {label} inv bwd")
        # QSA SP2 wrapper forward/backward with dense_proxy=True.
        topo = UlyssesSPTopology(2, rank, (2, 2))
        qsa = Qwen4QSASPLayout(topo, dense_proxy=True)
        q_inputs = _make_sharded_inputs((2, 2), 16, 256)
        k_inputs = _make_sharded_inputs((2, 2), 2, 256)
        v_inputs = _make_sharded_inputs((2, 2), 2, 256)
        expected_q = qsa.simulate_to_head_sharded(
            [(q_inputs[r], k_inputs[r], v_inputs[r]) for r in range(2)]
        )[rank]
        q = q_inputs[rank].clone().requires_grad_(True)
        k = k_inputs[rank].clone()
        v = v_inputs[rank].clone()
        oq, ok, ov = qsa.to_head_sharded(q, k, v, transport=transport)
        _assert_equal(oq.detach(), expected_q[0], "qsa sp2 q")
        _assert_equal(ok.detach(), expected_q[1], "qsa sp2 k")
        _assert_equal(ov.detach(), expected_q[2], "qsa sp2 v")
        grad_q = [torch.full((4, 8, 256), float(r + 1)) for r in range(2)]
        grad_k = [torch.full((4, 1, 256), float(r + 2)) for r in range(2)]
        grad_v = [torch.full((4, 1, 256), float(r + 3)) for r in range(2)]
        (oq * grad_q[rank]).sum().backward(retain_graph=True)
        expected_dq = simulate_head_to_seq_sharded(grad_q, topo, num_heads=16)[rank]
        _assert_equal(q.grad, expected_dq, "qsa sp2 q bwd")
        del ok, ov, grad_k, grad_v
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
        # GDN SP2 wrapper forward/backward.
        gdn = Qwen4GDNSPLayout(topo)
        g_inputs = [
            _make_sharded_inputs((2, 2), 16, 128),
            _make_sharded_inputs((2, 2), 16, 128),
            _make_sharded_inputs((2, 2), 32, 128),
            _make_sharded_inputs((2, 2), 32, 128),
        ]
        a_inputs = [torch.arange(2 * 32, dtype=torch.float32).reshape(2, 32) + r for r in range(2)]
        b_inputs = [
            torch.arange(2 * 32, dtype=torch.float32).reshape(2, 32) + (r + 1) for r in range(2)
        ]
        per_rank_gdn = [
            (
                g_inputs[0][r],
                g_inputs[1][r],
                g_inputs[2][r],
                g_inputs[3][r],
                a_inputs[r],
                b_inputs[r],
            )
            for r in range(2)
        ]
        exp_gdn = gdn.simulate_to_head_sharded(per_rank_gdn)[rank]
        args_r = [g_inputs[i][rank].clone().requires_grad_(True) for i in range(4)] + [
            a_inputs[rank].clone().requires_grad_(True),
            b_inputs[rank].clone().requires_grad_(True),
        ]
        outs = gdn.to_head_sharded(*args_r, transport=transport)
        for idx, (observed, expected) in enumerate(zip(outs, exp_gdn, strict=True)):
            _assert_equal(observed.detach(), expected, f"gdn sp2 role{idx}")
        assert outs[4].ndim == 2 and outs[5].ndim == 2
        loss = sum(o.sum() for o in outs[:4]) + outs[4].sum() * 2 + outs[5].sum() * 3
        loss.backward()
        assert all(arg.grad is not None for arg in args_r)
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
        per_rank = _make_sharded_inputs((0, 2, 1, 3), 4, 3)
        x = per_rank[rank].clone().requires_grad_(True)
        out = ulysses_seq_to_head_sharded(x, topo, transport=transport)
        expected = simulate_seq_to_head_sharded(per_rank, topo, num_heads=4)[rank]
        _assert_equal(out.detach(), expected, "4rank uneven/zero fwd")
        grads = [torch.full((6, 1, 3), float(s + 1)) for s in range(4)]
        out.backward(grads[rank])
        exp_grad = simulate_head_to_seq_sharded(grads, topo, num_heads=4)[rank]
        _assert_equal(x.grad, exp_grad, "4rank uneven/zero bwd")
        # GDN SP4 wrapper forward.
        sp4 = UlyssesSPTopology(4, rank, (1, 1, 1, 1))
        gdn = Qwen4GDNSPLayout(sp4)
        q_in = _make_sharded_inputs((1, 1, 1, 1), 16, 128)
        k_in = _make_sharded_inputs((1, 1, 1, 1), 16, 128)
        v_in = _make_sharded_inputs((1, 1, 1, 1), 32, 128)
        z_in = _make_sharded_inputs((1, 1, 1, 1), 32, 128)
        a_in = [torch.arange(1 * 32, dtype=torch.float32).reshape(1, 32) + r for r in range(4)]
        b_in = [torch.arange(1 * 32, dtype=torch.float32).reshape(1, 32) + r for r in range(4)]
        per_rank_gdn = [(q_in[r], k_in[r], v_in[r], z_in[r], a_in[r], b_in[r]) for r in range(4)]
        exp = gdn.simulate_to_head_sharded(per_rank_gdn)[rank]
        outs = gdn.to_head_sharded(
            *(q_in[rank], k_in[rank], v_in[rank], z_in[rank], a_in[rank], b_in[rank]),
            transport=transport,
        )
        for idx, (observed, expected) in enumerate(zip(outs, exp, strict=True)):
            _assert_equal(observed, expected, f"gdn sp4 role{idx}")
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
