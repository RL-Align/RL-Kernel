# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Decode in CUDA graphs for the ARITH ``v5`` rollout seams.

A graph replays fixed shapes at fixed addresses and never returns to Python, so everything the
eager seams of :mod:`.full_seams` read back to the host has a fixed-size form here:

* MLA: the per-request caches have a fixed width (:func:`graph_width`, set by
  ``RL_KERNEL_KIMI_K31_GRAPH_CTX``) and are not reallocated once a graph points at them; scores and
  top-k run over that width, with each row's end as data;
* experts: one group slot per possible (adapter, expert), filled on the device
  (:func:`experts_partials`); empty slots are skipped by the kernels;
* LoRA: one adapter per batch, its slot, scale and rows read from SGLang's static batch info;
* dequantized experts: one buffer outside the graph pool (:meth:`DecodeGraph.scratch`);
* checks: device flags, copied to pinned host memory by the graph and read before the next forward
  (:meth:`DecodeGraph.check`), so a violation stops the run a step or two later.

None of this is arithmetic: every row is a pure function of its own inputs, so a replayed step has
the bits of the eager step and the contract profiles do not change. What cannot be served (a
request past the width, two adapters, a scale that is not a power of two) raises before the replay.
Only decode is captured: prefill stays eager (``--disable-prefill-cuda-graph``).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import math
import os
from typing import Any, Callable, Iterator, Optional

import torch

from rl_engine.integrations.common import kimi_k31_strict_env as contract
from rl_engine.integrations.common import kimi_k31_strict_math as sm

GRAPH_CTX = contract.PREFIX + "GRAPH_CTX"
DEFAULT_GRAPH_CTX = 4096
GRAPH_EXPERT_GIB = contract.PREFIX + "GRAPH_EXPERT_GIB"
#: enough for all 224 (adapter, expert) slots of an EP8 rank in one pass (9.9 GB)
DEFAULT_GRAPH_EXPERT_GIB = 10


def graph_width(table_width: int) -> int:
    """Positions per request a decode graph serves (prompt + response)."""
    raw = os.environ.get(GRAPH_CTX) or str(DEFAULT_GRAPH_CTX)
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"{GRAPH_CTX} must be a positive integer, got {raw!r}")
    return min(int(raw), int(table_width))


def expert_bytes() -> int:
    """Bound on the dequantized BF16 experts of one pass of :func:`experts_partials`. It changes no
    bit, only the number of passes. A graph runs all of its passes in every step, with or without
    live experts, so more than one costs time; lower it only if the capture runs out of memory."""
    raw = os.environ.get(GRAPH_EXPERT_GIB) or str(DEFAULT_GRAPH_EXPERT_GIB)
    if not raw.isdigit() or int(raw) < 1:
        raise ValueError(f"{GRAPH_EXPERT_GIB} must be a positive integer, got {raw!r}")
    return int(raw) * 1024**3


@dataclasses.dataclass
class Adapter:
    """The batch's one adapter, as device data: ``slot [1]``, ``scale []``, ``mask [T]``."""

    slot: torch.Tensor
    scale: torch.Tensor
    mask: torch.Tensor


class DecodeGraph:
    """State of the decode graphs of this process."""

    FLAGS = ("mxfp4_bytes", "position")
    COUNTERS = ("mla_rows", "mla_padding_rows", "expert_pairs")

    def __init__(self) -> None:
        self.active = False  # inside a warm-up or capture forward of the decode runner
        self.width: Optional[int] = None  # set once a graph points at the MLA caches
        self.replays = 0
        #: batch size -> LoRA sites its graph holds: [dense, moe, moe without adapter buffers]
        self.sites: dict[int, list[int]] = {}
        self._site: list[int] = [0, 0, 0]
        self.lora_rank: Optional[int] = None
        self._flags: Optional[torch.Tensor] = None
        self._host: Optional[torch.Tensor] = None
        self._counts: Optional[torch.Tensor] = None
        self._adapters: dict[Any, Adapter] = {}
        self._scratch: Optional[torch.Tensor] = None
        self._outgrown: list[torch.Tensor] = []  # graphs captured earlier still write to them
        #: where the scratch is allocated: the memory saver's region without a host copy
        self.scratch_region: Callable[[], Any] = contextlib.nullcontext

    @contextlib.contextmanager
    def capture_scope(self, device: torch.device, size: int = 0) -> Iterator[None]:
        """Warm-up and capture of one batch size. The state lives outside the graph pool."""
        if self._flags is None:
            self._flags = torch.zeros(len(self.FLAGS), dtype=torch.int64, device=device)
            self._counts = torch.zeros(len(self.COUNTERS), dtype=torch.int64, device=device)
            self._host = torch.zeros(
                len(self.FLAGS), dtype=torch.int64, pin_memory=device.type == "cuda"
            )
        self._site = [0, 0, 0]
        self.active = True
        try:
            yield
            self.sites[size] = self._site
        finally:
            self.active = False
            self._adapters.clear()

    def begin_forward(self) -> None:
        # tensors of a warm-up forward must not reach the capture
        self._adapters.clear()

    def scratch(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        """BF16 memory whose content is dead between two uses: every user writes what it reads.

        A weight release copies the graph pool to the host, because a replay may read state the
        capture left there, and the dequantized experts were 10 GB of it per GPU and step. This
        buffer is released with the graphs but not copied, and comes back at the same address with
        undefined content. The warm-up forwards allocate it, so a capture only finds it."""
        n = math.prod(shape)
        if self._scratch is None or self._scratch.numel() < n:
            if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                raise RuntimeError("strict decode graph: the scratch would grow inside a capture")
            if self._scratch is not None:
                self._outgrown.append(self._scratch)
            with self.scratch_region():
                self._scratch = torch.empty(n, dtype=torch.bfloat16, device=device)
        return self._scratch[:n].view(shape)

    # ---------------------------------------------------------------- in the graph
    def flag(self, name: str, bad: torch.Tensor) -> None:
        assert self._flags is not None
        self._flags[self.FLAGS.index(name)].add_(bad)

    def count(self, name: str, n: torch.Tensor | int) -> None:
        assert self._counts is not None
        self._counts[self.COUNTERS.index(name)].add_(n)

    def publish_flags(self) -> None:
        """Last node of the forward: the flags reach the host without a sync."""
        assert self._flags is not None and self._host is not None
        self._host.copy_(self._flags, non_blocking=True)

    def note_moe_without_lora(self) -> None:
        if self.active:
            self._site[2] += 1

    def note_lora(self, site: int, rank: int) -> None:
        self._site[site] += 1
        if self.lora_rank not in (None, rank):
            raise RuntimeError(f"strict decode graph: LoRA ranks {self.lora_rank} and {rank}")
        self.lora_rank = rank

    def adapter(self, key: Any, build: Any) -> Adapter:
        if key not in self._adapters:
            self._adapters[key] = build()
        return self._adapters[key]

    # ------------------------------------------------------------------ on the host
    def check(self, sync: bool = False) -> None:
        """Raise if a finished replay set a flag. Host memory only, no device sync (a replay still
        running is seen by a later check), unless ``sync``."""
        flags = self._flags if sync else self._host
        if flags is None:
            return
        bad = [n for n, v in zip(self.FLAGS, flags.tolist()) if v]
        if not bad:
            return
        raise RuntimeError(
            f"strict decode graph: {bad} failed in an earlier step "
            "(mxfp4_bytes: weights released without CPU backup or reloaded, keep "
            "--lora-base-cpu-backup on; position: a request passed "
            f"{GRAPH_CTX}={self.width})"
        )

    def layout(self) -> dict[str, int]:
        """Counters of the replayed steps (one device read; for the readback)."""
        if self._counts is None:
            return dict.fromkeys(self.COUNTERS, 0)
        return dict(zip(self.COUNTERS, self._counts.tolist()))

    def check_batch(self, forward_batch: Any) -> None:
        """Before a replay: every request fits the captured width."""
        if self.width is None or not forward_batch.batch_size:
            return
        longest = getattr(forward_batch, "max_seq_len_host", None)
        if longest is None:
            lens = forward_batch.seq_lens_cpu
            if lens is None:
                raise RuntimeError("strict decode graph: the batch has no host sequence lengths")
            longest = int(lens[: forward_batch.batch_size].max())
        if longest > self.width:
            raise RuntimeError(
                f"strict decode graph: a request of {longest} tokens is past {GRAPH_CTX}="
                f"{self.width}; raise it (it bounds prompt + response) or decode eagerly with "
                "--disable-cuda-graph"
            )

    def check_lora(self, ranks: list[int], scalings: list[float]) -> None:
        """Before a replay: the graph's one-adapter LoRA path can serve this batch."""
        active = [i for i, r in enumerate(ranks) if r > 0]
        if not active:
            return
        if len(active) > 1:
            raise RuntimeError(
                f"strict decode graph: {len(active)} adapters in one batch, the graph serves one; "
                "decode eagerly with --disable-cuda-graph"
            )
        rank, scale = ranks[active[0]], float(scalings[active[0]])
        if not sm.is_pow2(scale):
            raise RuntimeError(f"strict decode graph: LoRA scale {scale} is not a power of two")
        if any(missing or not dense + moe for dense, moe, missing in self.sites.values()):
            raise RuntimeError("strict decode graph: captured before the LoRA buffers existed")
        if rank != self.lora_rank:
            raise RuntimeError(
                f"strict decode graph: adapter rank {rank} != captured buffer rank {self.lora_rank}"
            )


GRAPH = DecodeGraph()


# --------------------------------------------------------------------------- LoRA


def _one_adapter(bi: Any, token_slots: torch.Tensor) -> Adapter:
    ranks = bi.lora_ranks
    slot = (ranks > 0).to(torch.int32).argmax().view(1)  # at most one (check_lora)
    on = ranks.index_select(0, slot) > 0
    return Adapter(slot, bi.scalings.index_select(0, slot)[0], (token_slots == slot) & on)


def dense_adapter(bi: Any, t: int, r: int) -> Adapter:
    """The adapter rows of a dense host: one token per request (plain decode)."""
    if getattr(bi, "permutation", None) is not None:
        raise RuntimeError("strict v5 LoRA: permuted LoRA batches are not supported")
    if not bi.use_cuda_graph:
        raise RuntimeError("strict decode graph: SGLang's LoRA batch info is not graph-static")
    if bi.bs != t or bi.weight_indices.shape[0] < t:
        raise RuntimeError(f"strict decode graph: LoRA batch info covers {bi.bs} of {t} tokens")
    GRAPH.note_lora(0, r)
    return GRAPH.adapter(("dense", id(bi), t), lambda: _one_adapter(bi, bi.weight_indices[:t]))


def moe_adapter(bi: Any, t: int, r: int) -> Adapter:
    if not bi.use_cuda_graph:
        raise RuntimeError("strict decode graph: SGLang's MoE LoRA batch info is not graph-static")
    mapping = bi.moe_lora_info.token_lora_mapping
    if mapping.shape[0] < t:
        raise RuntimeError(f"strict decode graph: MoE LoRA mapping is shorter than {t} tokens")
    GRAPH.note_lora(1, r)
    return GRAPH.adapter(("moe", id(bi), t), lambda: _one_adapter(bi, mapping[:t]))


def pick(buf: torch.Tensor, slot: int | torch.Tensor) -> torch.Tensor:
    """``buf[slot]`` for a host int or a device index."""
    return buf.index_select(0, slot)[0] if isinstance(slot, torch.Tensor) else buf[slot]


# ------------------------------------------------------------------------ experts


@sm.traced("experts")
def experts_partials(
    x: torch.Tensor,
    ids: torch.Tensor,
    raw: tuple[torch.Tensor, ...],
    experts: Any,
    adapter: Optional[Adapter],
    slices: int = 1,
) -> tuple[torch.Tensor, Optional[torch.Tensor], int]:
    """:func:`.full_seams._experts_partials` with shapes that do not depend on the routing.

    The ``T * k`` pairs are sorted by (adapter, expert); every distinct key gets the next of ``G``
    group slots (``G`` = the most there can be) and the rest stay empty (expert ``-1``: the dequant
    kernel skips it). A pass takes a fixed range of slots; its rows sit at a data-dependent offset,
    so they are gathered to the front, and the remaining rows go to one extra group whose output is
    dropped. Rows never mix in a grouped GEMM, so each pair has the bits of the eager path.

    The adapter GEMMs read SGLang's buffers in place: their groups are the buffers' own
    ``(slot, expert)`` rows, and rows without an adapter (all behind the adapter's) go to the last
    one, whose output is dropped. SGLang keeps ``B`` times the scale; the scale is a power of two
    (``check_lora``), so ``(s B) a`` has the bits of ``s (B a)`` and nothing is divided."""
    w13, s13, w2, s2 = raw
    t, k = ids.shape
    p, n_local, latent, inter = t * k, w13.shape[0], x.shape[1], w2.shape[2] * 2
    dev = x.device
    at = torch.arange(p, device=dev)
    e_pair = ids.reshape(-1)
    valid = (e_pair >= 0) & (e_pair < n_local)
    if adapter is None:
        lora_pair = torch.zeros_like(valid)
    else:
        lora_pair = adapter.mask[:, None].expand(t, k).reshape(-1)
    none = 2 * n_local
    key = torch.where(valid, e_pair + torch.where(lora_pair, 0, n_local), none)
    order = torch.argsort(key * p + at)  # by group, then (token, slot)
    key, lora_row, tok = key[order], lora_pair[order], torch.div(order, k, rounding_mode="floor")
    live = key < none
    n_slots = min(p, n_local if adapter is None else none)
    fresh = torch.ones_like(live)
    fresh[1:] = key[1:] != key[:-1]
    gid = torch.where(live, fresh.long().cumsum(0) - 1, n_slots)
    g_expert = torch.full((n_slots + 1,), -1, dtype=torch.long, device=dev)
    g_expert.scatter_(0, gid, torch.where(live, key % n_local, -1))
    starts = torch.zeros(n_slots + 2, dtype=torch.long, device=dev)
    starts.scatter_add_(0, gid + 1, torch.ones_like(gid))
    starts = starts.cumsum(0)  # starts[g] = rows of the slots before g
    GRAPH.count("expert_pairs", live.sum())

    rows_x = x.index_select(0, tok)
    r_max, inner, joint = 0, None, None
    if adapter is not None:
        a13 = experts.gate_up_lora_a_weights
        if a13.shape[1] != 1:
            raise RuntimeError("strict v5 moe: per-expert gate/up LoRA A needs shared-outer LoRAs")
        joint = sm.strict_linear(x, pick(a13, adapter.slot)[0]).index_select(0, tok)
        if getattr(experts, "down_lora_a_weights", None) is not None:
            r_max = experts.down_lora_a_weights.shape[2]
            inner = x.new_zeros((p + 1, r_max))  # the last row takes what is dropped
    out = x.new_zeros((p + 1, w2.shape[1]))

    e_row = torch.where(live, key % n_local, 0)

    def adapter_rows(x_rows, buf, which, has, slices=1):
        """``x_rows @ buf[slot, expert]^T`` for the rows in ``has``;
        ``buf [slots, E or 1, N, K]``."""
        assert adapter is not None
        slots, per_slot = buf.shape[:2]
        row = adapter.slot[0] * per_slot + (which if per_slot > 1 else 0)
        rg = torch.where(has, row, slots * per_slot - 1).to(torch.int32)
        return sm.det_grouped_linear(x_rows, _bf16(buf).flatten(0, 1), rg, slices)

    # gate/up is used up before down is dequantized into the same memory, so the larger one counts;
    # one more for the group of dropped rows
    per_expert = 2 * max(w13.shape[1] * latent, w2.shape[1] * inter)
    step = max(1, min(n_slots, expert_bytes() // per_expert - 1))

    def dense(packed, scale, e, cols):
        shape = (e.shape[0], packed.shape[1], cols)
        return sm.dequant_mxfp4_experts(packed, scale, e, cols, GRAPH.scratch(shape, dev))

    for c0 in range(0, n_slots, step):
        c1 = min(c0 + step, n_slots)
        mine = at < starts[c1] - starts[c0]
        src = torch.where(mine, at + starts[c0], 0)
        dst = torch.where(mine, at + starts[c0], p)
        rg = torch.where(mine, gid[src] - c0, c1 - c0).to(torch.int32)
        e = torch.cat([g_expert[c0:c1], g_expert.new_full((1,), -1)])
        gu = sm.det_grouped_linear(rows_x.index_select(0, src), dense(w13, s13, e, latent), rg)
        has = mine & lora_row[src]
        if adapter is not None:
            assert joint is not None
            r = joint.shape[1] // 2
            jc = joint.index_select(0, src)
            b = experts.gate_up_lora_b_weights
            half = b.shape[2] // 2
            d = torch.cat(
                [adapter_rows(jc[:, :r], b[:, :, :half], e_row[src], has),
                 adapter_rows(jc[:, r:], b[:, :, half:], e_row[src], has)],
                dim=-1,
            )  # fmt: skip
            gu = torch.where(has[:, None], sm.lora_add(gu, d, 1.0), gu)
        act = sm.situ(gu, sm.SITU_BETA, sm.SITU_LINEAR_BETA)
        y = sm.det_grouped_linear(act, dense(w2, s2, e, inter), rg, slices)
        out.index_copy_(0, dst, y)
        if inner is not None:
            ip = adapter_rows(act, experts.down_lora_a_weights, e_row[src], has, slices)
            inner.index_copy_(0, dst, torch.where(has[:, None], ip, torch.zeros_like(ip)))

    def back(rows: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(rows[:p]).index_copy_(0, order, rows[:p]).view(t, k, -1)

    return back(out), None if inner is None else back(inner), r_max


def _bf16(t: torch.Tensor) -> torch.Tensor:
    return t if t.dtype == torch.bfloat16 else t.to(torch.bfloat16)


# -------------------------------------------------------------------------- hooks


def _region_without_host_copy(backend: Any) -> Callable[[], Any]:
    """The memory saver region that is released and resumed with the backend's graphs, minus the
    host copy; plain allocation if this server does not release graph memory."""
    adapter = getattr(backend, "_memory_saver_adapter", None)
    if adapter is None or not adapter.enabled:
        return contextlib.nullcontext
    from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH

    return functools.partial(adapter.region, GPU_MEMORY_TYPE_CUDA_GRAPH, enable_cpu_backup=False)


def install(patch: Any, before_capture: Any) -> None:
    """Hook SGLang's decode runner (warm-up, capture, replay) and its LoRA staging."""
    from sglang.srt.lora.backend.triton_backend import TritonLoRABackend
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner

    def make_capture(native):
        @functools.wraps(native)
        def capture_one_shape(self, size, *args, **kwargs):
            if sm.gemm_impl() != "quack":
                # det_gemm's grouped tile kernel needs padded groups, whose number is data
                raise RuntimeError("strict decode graphs need ARITH v5; use --disable-cuda-graph")
            if self.captured_req_width != 1 or self.record_nolora_graph:
                raise RuntimeError("strict decode graph: plain one-token decode only")
            lora = self.model_runner.lora_manager
            if lora is not None and not isinstance(lora.lora_backend, TritonLoRABackend):
                raise RuntimeError("strict decode graph: needs SGLang's triton LoRA backend")
            before_capture()
            GRAPH.scratch_region = _region_without_host_copy(self.backend)
            with GRAPH.capture_scope(torch.device(self.device), size):
                return native(self, size, *args, **kwargs)

        return capture_one_shape

    def make_execute(native):
        @functools.wraps(native)
        def execute(self, forward_batch, *args, **kwargs):
            GRAPH.check()
            GRAPH.check_batch(forward_batch)
            GRAPH.replays += 1
            return native(self, forward_batch, *args, **kwargs)

        return execute

    def make_prepare(native):
        @functools.wraps(native)
        def prepare_lora_batch(
            self, forward_batch, weight_indices, lora_ranks, scalings, use_cuda_graph, **kwargs
        ):
            if use_cuda_graph and not GRAPH.active:
                GRAPH.check_lora(lora_ranks, scalings)
            return native(
                self, forward_batch, weight_indices, lora_ranks, scalings, use_cuda_graph, **kwargs
            )

        return prepare_lora_batch

    patch(DecodeCudaGraphRunner, "capture_one_shape", make_capture)
    patch(DecodeCudaGraphRunner, "execute", make_execute)
    patch(TritonLoRABackend, "prepare_lora_batch", make_prepare)


__all__ = [
    "DEFAULT_GRAPH_CTX",
    "DEFAULT_GRAPH_EXPERT_GIB",
    "GRAPH",
    "GRAPH_CTX",
    "GRAPH_EXPERT_GIB",
    "Adapter",
    "DecodeGraph",
    "dense_adapter",
    "expert_bytes",
    "experts_partials",
    "graph_width",
    "install",
    "moe_adapter",
    "pick",
]
