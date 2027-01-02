# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""CUDA Graph capture of strict Vidu S3 blocks and streaming steps (RFC #1015 row 39).

The released Editing engine captures the whole network once and replays it. A
captured graph is only a faithful replacement of the eager launch if every
kernel in it is the one the eager path would launch, with the same arguments,
so this module adds *no* numerics: it records the existing eager function on
preallocated buffers and replays it.

What a graph fixes, and how this module deals with each item:

* **Shapes.** A graph is specialised to every tensor shape and to every Python
  decision (``step`` row of a table, which segments exist, which condition
  caches hit). A :class:`GraphCache` therefore keys graphs by an explicit
  signature (``key``) the caller builds from those stored lengths; a window
  boundary (eviction changes the history length) or a prompt/reference change
  is a new key, never a silent re-use.
* **Buffers.** Inputs are copied into static buffers owned by the graph before
  every replay (:meth:`CapturedCall.replay`); outputs are cloned out of the
  graph's pool so a later replay cannot overwrite a committed KV entry.
* **Host work.** Anything that touches the host (pageable H2D copies such as
  ``torch.tensor(..., device="cuda")`` in the RoPE phase builders, the CPU noise
  generator, ledger digests, plan sizes) stays *outside* the captured function.
  Position tables are a function of the key only, so they are built once per key
  and closed over.
* **Warm-up.** First-use JIT (FA4 CuTe, Triton autotune, cuBLAS handle and
  workspace creation) allocates and synchronises; :func:`capture` runs the
  function eagerly on a side stream first, as ``torch.cuda.graph`` requires.
* **Lifetime.** A graph bakes in device addresses of every tensor ``fn`` closes over
  (weights, tables, position phases). :class:`CapturedCall` keeps ``fn`` alive, so those
  tensors cannot be freed and re-used by the allocator while the graph exists; dropping
  this reference made a later replay read stale memory (found by the gate).
* **Pools.** All graphs of a cache share one memory pool. That is safe because
  replay outputs are cloned immediately and graphs never run concurrently.

The module is device-agnostic about numerics: eager and replay of the same
function must give the same bytes; the gate (``benchmarks/vidu_s3/cuda_graph_gate.py``)
proves it for the strict block and a full streaming rollout.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor
from torch.utils import _pytree as pytree


def _leaves(tree: Any) -> tuple[list[Any], Any]:
    return pytree.tree_flatten(tree)


@dataclass
class CapturedCall:
    """One captured function: static input buffers, a graph, static outputs."""

    graph: torch.cuda.CUDAGraph
    static_inputs: list[Any]
    static_outputs: list[Any]
    out_spec: Any
    in_spec: Any
    keepalive: Any = None  # the captured function: its closure owns the tensors the graph reads
    replays: int = 0

    def replay(self, args: Any) -> Any:
        leaves, spec = _leaves(args)
        if spec != self.in_spec:
            raise ValueError("graph replay: argument structure changed; the key must encode it")
        for static, new in zip(self.static_inputs, leaves, strict=True):
            if isinstance(static, Tensor):
                if not isinstance(new, Tensor) or static.shape != new.shape:
                    raise ValueError(
                        f"graph replay: input shape {tuple(getattr(new, 'shape', ()))} differs "
                        f"from the captured {tuple(static.shape)}; the key must encode it"
                    )
                if static.dtype != new.dtype:  # copy_ would cast it silently
                    raise ValueError(
                        f"graph replay: input dtype {new.dtype} differs from the captured "
                        f"{static.dtype}; the key must encode it"
                    )
                static.copy_(new)
            elif static != new:
                raise ValueError(
                    "graph replay: a non-tensor argument changed; encode it in the key"
                )
        self.graph.replay()
        self.replays += 1
        return pytree.tree_unflatten(
            [o.clone() if isinstance(o, Tensor) else o for o in self.static_outputs], self.out_spec
        )


def capture(
    fn: Callable[[Any], Any],
    args: Any,
    *,
    pool: Any = None,
    warmup: int = 3,
) -> CapturedCall:
    """Capture ``fn(args)`` on static copies of ``args``.

    ``fn`` must be a pure function of ``args`` (plus closed-over, long-lived
    tensors) with no host synchronisation. Autograd is not recorded: callers run
    it under ``torch.no_grad()``.
    """
    leaves, spec = _leaves(args)
    static = [x.detach().clone() if isinstance(x, Tensor) else x for x in leaves]
    static_args = pytree.tree_unflatten(static, spec)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), torch.no_grad():
        for _ in range(warmup):
            fn(static_args)
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(graph, pool=pool):
        out = fn(static_args)
    out_leaves, out_spec = _leaves(out)
    return CapturedCall(graph, static, out_leaves, out_spec, spec, keepalive=fn)


@dataclass
class GraphCache:
    """Graphs keyed by an explicit signature (the stored sequence lengths and flags)."""

    warmup: int = 3
    calls: dict[Hashable, CapturedCall] = field(default_factory=dict)
    captures: int = 0
    replays: int = 0
    shared_pool: bool = True
    pool: Any = None

    def __post_init__(self) -> None:
        if self.shared_pool and self.pool is None:
            self.pool = torch.cuda.graph_pool_handle()

    def run(self, key: Hashable, fn: Callable[[Any], Any], args: Any) -> Any:
        """Replay the graph of ``key`` on ``args``, capturing it on first use."""
        call = self.calls.get(key)
        if call is None:
            call = capture(fn, args, pool=self.pool, warmup=self.warmup)
            self.calls[key] = call
            self.captures += 1
        self.replays += 1
        return call.replay(args)


def probe_capture(fn: Callable[[Any], Any], args: Any) -> dict[str, Any]:
    """Try to capture ``fn(args)`` and compare the replay with eager, byte for byte.

    Returns ``{"capturable": bool, "bitwise": bool | None, "error": str | None}``;
    used by the gate to list what is (not) capturable instead of aborting.
    """
    with torch.no_grad():
        eager = fn(args)
    torch.cuda.synchronize()
    try:
        call = capture(fn, args)
        out = call.replay(args)
    except Exception as exc:  # noqa: BLE001 - the point is to report any failure
        torch.cuda.synchronize()
        return {"capturable": False, "bitwise": None, "error": f"{type(exc).__name__}: {exc}"[:300]}
    return {"capturable": True, "bitwise": trees_equal(eager, out), "error": None}


def _bytes(t: Tensor) -> Tensor:
    # a one-element tensor counts as contiguous with any stride, but a byte view needs stride 1
    return t.contiguous().reshape(-1).as_strided((t.numel(),), (1,)).view(torch.uint8)


def trees_equal(a: Any, b: Any) -> bool:
    """Bytewise equality of two pytrees of tensors (dtype, shape and bits)."""
    la, sa = _leaves(a)
    lb, sb = _leaves(b)
    if sa != sb or len(la) != len(lb):
        return False
    for x, y in zip(la, lb, strict=True):
        if isinstance(x, Tensor) != isinstance(y, Tensor):
            return False
        if not isinstance(x, Tensor):
            if x != y:
                return False
            continue
        if x.dtype != y.dtype or x.shape != y.shape:
            return False
        if x.numel():
            if not torch.equal(_bytes(x), _bytes(y)):
                return False
    return True
