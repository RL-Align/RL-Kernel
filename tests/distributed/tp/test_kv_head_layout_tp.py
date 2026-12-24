# SPDX-License-Identifier: Apache-2.0
"""TP2/4/8 gated attention with replicated KV heads equals TP1 byte for byte.

On CPU one thread per TP rank calls the public global and local attention entry points with
a real ``KVHeadLayout``. The packed TP header exchange, the floor(h / 16) head ownership and
``finish_dkv`` run unchanged; the replica subgroup sums with the production balanced tree.
The strict kernels are GPU-only, so the CPU run swaps in a stand-in with their dK/dV contract
(docs/contracts/muse-glimmer-kv-head-replication.md, "Backward order"): each group of four Q
heads yields one FP32 root, a rank with all four groups stores BF16(((r0 + r1) + (r2 + r3)) *
scale), TP4 returns the FP32 pair and TP8 the single root. With a GPU the last test runs the
real 8- and 4-head kernels in one process. tools/validation/models/museglimmer_kv_tp.py
remains the multi-GPU transport check.
"""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from rl_engine.contracts.operators.gated_attention import (
    CANONICAL_HEAD_GROUP,
    GQA_GROUP,
    HEAD_DIM,
    LOCAL_WINDOW,
    NUM_KV_HEADS,
    NUM_Q_HEADS,
    SM_SCALE,
)
from rl_engine.distributed.algorithms import kv_head_layout as kvl
from rl_engine.distributed.algorithms.kv_head_layout import KVHeadLayout
from rl_engine.distributed.transports.rccl import TorchDistributedDeterministicCollective
from rl_engine.ops.attention import gated_attention as ga
from rl_engine.ops.attention.gated_attention import global_gated_attention
from rl_engine.ops.attention.local_gated_attention import local_gated_attention

LENGTHS = {"single": (13,), "packed": (6, 9)}
TOPOLOGIES = {
    "tp2": (2, False),
    "tp4": (4, False),
    "tp4-subgroup": (4, True),
    "tp8": (8, False),
    "tp8-subgroup": (8, True),
}
NAMES = ("y", "dq", "dk", "dv", "dgate")
BALANCED_TREE = "torch_distributed_balanced_tree"


def _tree(parts):
    """``(p0 + p1) + (p2 + p3)`` over four parts; two or one for the TP4 and TP8 roots."""
    if len(parts) == 4:
        return (parts[0] + parts[1]) + (parts[2] + parts[3])
    return parts[0] + parts[1] if len(parts) == 2 else parts[0]


class _CpuKernels:
    """Stand-in for the strict CUDA ops. Each head is computed alone on contiguous rows, so its
    values cannot depend on which other heads the rank owns."""

    def __init__(self, round_roots: bool = False):
        # Negative control: store TP4/TP8 roots in BF16 before the replica sum.
        self.round_roots = round_roots

    @staticmethod
    def _heads(q, k, cu, local):
        group = q.shape[1] // k.shape[1]
        for start, end in zip(cu[:-1].tolist(), cu[1:].tolist(), strict=True):
            pos = torch.arange(end - start)
            mask = pos[None, :] <= pos[:, None]
            if local:
                mask &= pos[None, :] > pos[:, None] - LOCAL_WINDOW
            for h in range(q.shape[1]):
                qh = q[start:end, h].float().contiguous()
                kh = k[start:end, h // group].float().contiguous()
                scores = (qh @ kh.t() * SM_SCALE).masked_fill(~mask, float("-inf"))
                yield slice(start, end), h, h // group, qh, kh, torch.softmax(scores, -1)

    def gated_attention_forward(self, q, k, v, gate, cu, *args):
        o = torch.empty(q.shape, dtype=torch.float32)
        for rows, h, kv, _, _, p in self._heads(q, k, cu, local=args[-1]):
            o[rows, h] = p @ v[rows, kv].float().contiguous()
        ob = o.bfloat16()
        y = (ob.float() * torch.sigmoid(gate.float().view_as(o))).bfloat16()
        lse = torch.zeros(q.shape[1], q.shape[0])
        return y.flatten(1), ob.flatten(1), lse

    def gated_attention_backward(self, dy, q, k, v, gate, ob, lse, cu, *args):
        sig = torch.sigmoid(gate.float().view_as(q))
        dyf, obf = dy.float().view_as(q), ob.float().view_as(q)
        dgate = (dyf * obf * sig * (1 - sig)).bfloat16().flatten(1)
        do = dyf * sig
        dq = torch.empty(q.shape, dtype=torch.float32)
        head_k = torch.empty(q.shape[1], q.shape[0], HEAD_DIM)
        head_v = torch.empty_like(head_k)
        for rows, h, kv, qh, kh, p in self._heads(q, k, cu, local=args[-1]):
            vh, doh = v[rows, kv].float().contiguous(), do[rows, h].contiguous()
            head_v[h, rows] = p.t() @ doh
            ds = p * (doh @ vh.t() - (doh * obf[rows, h]).sum(-1, keepdim=True))
            dq[rows, h] = ds @ kh * SM_SCALE
            head_k[h, rows] = ds.t() @ qh
        # One FP32 root per canonical group of four Q heads, then the kernel combine.
        shape = (k.shape[1], -1, CANONICAL_HEAD_GROUP, q.shape[0], HEAD_DIM)
        dk, dv = (_tree(_tree(x.view(shape).unbind(2)).unbind(1)) for x in (head_k, head_v))
        if q.shape[1] == GQA_GROUP * k.shape[1]:
            dk, dv = (dk * SM_SCALE).bfloat16(), dv.bfloat16()
        elif self.round_roots:
            dk, dv = dk.bfloat16().float(), dv.bfloat16().float()
        return (
            dq.bfloat16(),
            dk.transpose(0, 1).contiguous(),
            dv.transpose(0, 1).contiguous(),
            dgate,
        )


class _ThreadGroup:
    """Rank-ordered exchange between threads; sums use the production balanced tree."""

    backend_id = BALANCED_TREE
    device = torch.device("cpu")

    def __init__(self, shared, ranks, rank):
        self.shared, self.group, self.rank = shared, list(ranks), rank
        self.world_size = len(self.group)

    def _exchange(self, tensor):
        barrier, slots = self.shared["barrier"], self.shared["slots"]
        slots[self.rank] = tensor.detach().clone()
        barrier.wait()
        parts = [slots[r] for r in range(self.world_size)]
        barrier.wait()
        return parts

    def all_gather(self, tensor):
        return torch.cat(self._exchange(tensor))

    def all_reduce(self, tensor, *, out=None):
        parts = torch.stack(self._exchange(tensor))
        total = TorchDistributedDeterministicCollective._balanced_tree_sum(parts)
        return total.clone() if out is None else out.copy_(total)


def _inputs(lengths, device):
    gen = torch.Generator().manual_seed(1252)
    total = sum(lengths)

    def rand(*shape):
        return torch.randn(*shape, generator=gen).bfloat16().to(device)

    q = rand(total, NUM_Q_HEADS, HEAD_DIM)
    k, v = rand(total, NUM_KV_HEADS, HEAD_DIM), rand(total, NUM_KV_HEADS, HEAD_DIM)
    gate, dy = rand(total, NUM_Q_HEADS * HEAD_DIM), rand(total, NUM_Q_HEADS * HEAD_DIM)
    offsets = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    return q, k, v, gate, dy, offsets.to(device)


def _attend(inputs, layout, backend, local):
    """One rank of the packed op; ``layout=None`` is the unsharded TP1 call."""
    q, k, v, gate, dy, cu = inputs
    hq, hk = (NUM_Q_HEADS, NUM_KV_HEADS) if layout is None else (layout.q_heads, layout.kv_heads)
    first_q = 0 if layout is None else layout.rank * hq
    first_kv = 0 if layout is None else layout.kv_start
    cols = slice(first_q * HEAD_DIM, (first_q + hq) * HEAD_DIM)
    leaves = tuple(
        t.clone(memory_format=torch.contiguous_format).requires_grad_()
        for t in (
            q[:, first_q : first_q + hq],
            k[:, first_kv : first_kv + hk],
            v[:, first_kv : first_kv + hk],
            gate[:, cols],
        )
    )
    op = local_gated_attention if local else global_gated_attention
    longest = int((cu[1:] - cu[:-1]).max())
    y = op(*leaves, cu, longest, layout=layout, backend=backend)
    return (y.detach(), *torch.autograd.grad(y, leaves, dy[:, cols].contiguous()))


def _mismatches(reference, results):
    """``(rank, name)`` of every output that differs from its slice of TP1 in any bit."""
    total = reference[0].shape[0]
    heads = [t.view(total, -1, HEAD_DIM) for t in reference]
    bad = []
    for layout, got in results:
        q_rows = slice(layout.rank * layout.q_heads, (layout.rank + 1) * layout.q_heads)
        kv_rows = slice(layout.kv_start, layout.kv_start + layout.kv_heads)
        for name, value, full in zip(NAMES, got, heads, strict=True):
            want = full[:, kv_rows if name in ("dk", "dv") else q_rows].contiguous()
            value = value.reshape(want.shape)
            if value.dtype != torch.bfloat16 or not torch.equal(
                value.view(torch.int16), want.view(torch.int16)
            ):
                bad.append((layout.rank, name))
    return bad


def _run_threads(tp, subgroup, inputs, local):
    """Run one thread per TP rank; return ``[(layout, outputs)]`` in rank order."""
    barriers = []

    def shared(size):
        barriers.append(threading.Barrier(size, timeout=120))
        return {"barrier": barriers[-1], "slots": {}}

    copies = max(1, tp // NUM_KV_HEADS)
    world = shared(tp)
    replicas = [shared(copies) for _ in range(tp // copies)] if subgroup else []
    results = {}

    def worker(rank):
        try:
            sub = None
            if subgroup:
                first = rank - rank % copies
                sub = _ThreadGroup(
                    replicas[rank // copies], range(first, first + copies), rank % copies
                )
            layout = KVHeadLayout(_ThreadGroup(world, range(tp), rank), sub)
            results[rank] = (layout, _attend(inputs, layout, "cuda", local))
        except BaseException as exc:  # release the peers waiting in a collective
            for barrier in barriers:
                barrier.abort()
            results[rank] = exc

    threads = [threading.Thread(target=worker, args=(rank,)) for rank in range(tp)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    errors = [r for r in results.values() if isinstance(r, BaseException)]
    if errors:
        raise next(
            (e for e in errors if not isinstance(e, threading.BrokenBarrierError)), errors[0]
        )
    return [results[rank] for rank in range(tp)]


@pytest.fixture
def cpu_kernels(monkeypatch):
    """Send backend="cuda" to the CPU stand-in; layout, checks and autograd stay production."""
    kernels = _CpuKernels()
    monkeypatch.delenv("RL_KERNEL_STRICT_CANONICAL_TP", raising=False)
    monkeypatch.setattr(ga, "_check_device", lambda _: None)
    monkeypatch.setattr(ga, "_cuda", lambda: kernels)
    # The cached header template is pinned, which needs a GPU.
    monkeypatch.setattr(kvl, "_host_header", lambda values: torch.tensor(values, dtype=torch.int64))
    # Thread groups carry their TP ranks in ``group``.
    monkeypatch.setattr(dist, "get_process_group_ranks", lambda group: list(group))
    return kernels


@pytest.mark.parametrize("local", [False, True], ids=["global", "local"])
@pytest.mark.parametrize("lengths", LENGTHS.values(), ids=LENGTHS.keys())
@pytest.mark.parametrize("tp, subgroup", TOPOLOGIES.values(), ids=TOPOLOGIES.keys())
def test_tp_matches_tp1_bytes_on_cpu(cpu_kernels, tp, subgroup, lengths, local):
    inputs = _inputs(lengths, torch.device("cpu"))
    reference = _attend(inputs, None, "cuda", local)
    results = _run_threads(tp, subgroup, inputs, local)
    # floor(h / 16) for the first Q head of every rank.
    assert [layout.kv_start for layout, _ in results] == [
        layout.rank * layout.q_heads // GQA_GROUP for layout, _ in results
    ]
    assert not _mismatches(reference, results)


@pytest.mark.parametrize("subgroup", [False, True], ids=["tp", "subgroup"])
def test_bf16_rounded_roots_are_detected(cpu_kernels, subgroup):
    # A BF16 store of each rank's partial root must break the TP1 bytes. This shows the
    # comparison above is sensitive to the FP32 replica reduction it protects.
    inputs = _inputs(LENGTHS["packed"], torch.device("cpu"))
    reference = _attend(inputs, None, "cuda", False)
    cpu_kernels.round_roots = True
    bad = _mismatches(reference, _run_threads(8, subgroup, inputs, False))
    assert {name for _, name in bad} == {"dk", "dv"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU required")
@pytest.mark.parametrize("local", [False, True], ids=["global", "local"])
@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("backend", ["triton", "cuda"])
def test_kernel_head_paths_match_tp1_on_gpu(monkeypatch, backend, tp, local):
    """Real 16-, 8- and 4-head kernels, one process. Ranks run in turn: the first pass records
    each rank's FP32 roots, then the production ``finish_dkv`` folds the recorded replicas."""
    try:
        ga._triton() if backend == "triton" else ga._cuda()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    monkeypatch.delenv("RL_KERNEL_STRICT_CANONICAL_TP", raising=False)
    device = torch.device("cuda", torch.cuda.current_device())
    inputs = _inputs(LENGTHS["packed"], device)
    reference = _attend(inputs, None, backend, local)
    roots = {}

    class Recording(KVHeadLayout):
        def finish_dkv(self, dk, dv):
            roots[self.rank] = torch.stack((dk, dv))
            return dk, dv

    def comm(rank, gather):
        return SimpleNamespace(
            backend_id=BALANCED_TREE, world_size=tp, rank=rank, device=device, all_gather=gather
        )

    # Every rank is valid, so its TP header equals its peers'.
    first = [
        _attend(inputs, Recording(comm(rank, lambda t: t.repeat(tp))), backend, local)
        for rank in range(tp)
    ]
    peers = torch.stack([roots[rank] for rank in range(tp)])
    results = []
    for rank, (y, dq, _, _, dgate) in enumerate(first):
        layout = KVHeadLayout(comm(rank, lambda t: peers))
        dk, dv = layout.finish_dkv(*roots[rank])
        results.append((layout, (y, dq, dk, dv, dgate)))
    assert not _mismatches(reference, results)
