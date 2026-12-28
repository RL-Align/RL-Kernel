# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""One real MiniMax-H3 transformer block, node by node (RFC #420 ``ws1_one_h3_block``).

The block is a fixed graph of 17 nodes (``NODES``), from the AdaLN projection
through attention and the FFN to the second gated residual, on block 0's
pinned weights and a packed FL2VA layout. Every node runs three ways:

* provider: the diffusers op sequence (``h3_provider``), fed provider inputs;
* candidate: the RL-Kernel binding of the node, fed candidate inputs
  (chained) and, separately, provider inputs (isolated);
* golden: the FP32 reference (``rl_engine.reference.minimax_h3.block``).

Each node also names the RFC row that owns its arithmetic and how it is bound
today (``Binding.status``):

* ``row`` -- that row's operator, in this PR stack;
* ``interim`` -- an existing deterministic RL-Kernel operator standing in
  until the owning row lands (its arithmetic, speed and rounding are that
  operator's, not the row's);
* ``reference`` -- no kernel exists yet; the node runs the provider replay
  itself, so it is trivially bitwise and contributes no RL-Kernel evidence.

The report gives, per node: repeat and batch-row bitwise checks, chained and
isolated agreement with the provider, error against the golden for both the
candidate and the provider, and the backend that ran. ``first_*_drift`` name
the first node (graph order) where a comparison stops being bitwise; the
backward report does the same for the gradients reaching each node's output,
in reverse graph order.
"""

from __future__ import annotations

import hashlib
import math
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import torch

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.reference.minimax_h3 import block as gold
from rl_engine.reference.rope.h3_mm_rope import NativeH3MMRoPEOp
from rl_engine.runtime.registry import KernelRegistry
from rl_engine.validation.models import h3_provider as prov
from rl_engine.validation.models.h3_cases import H3_BLOCK_LAYOUTS, h3_fl2va_layout, h3_timesteps

HIDDEN = 5376
HEADS = 56
HEAD_DIM = 128
BLOCK = "transformer_blocks.0"
NUM_TIMESTEPS = 2
_INT_BY_ELEMENT_SIZE = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


@dataclass(frozen=True)
class Binding:
    rfc_row: str
    status: str  # "row" | "interim" | "reference"
    backend: str


@dataclass(frozen=True)
class Node:
    name: str
    inputs: tuple[str, ...]
    binding: Binding
    # (ops, ctx, *inputs) -> output
    candidate: Callable[..., Any]
    # (ctx, *inputs) -> output
    provider: Callable[..., Any]
    golden: Callable[..., Any]
    # Promise checked by the tests: the isolated candidate equals the provider bitwise.
    provider_bitwise_isolated: bool


# The three GEMM rows of the block and the refiner: node -> RFC row, and the row's operator
# (#554 for the attention output and the gate/up projection, #535 for the down projection).
GEMM_ROWS = {
    "o_proj": "h3_attention_o_gemm",
    "ffn_gate_up": "h3_ffn_gate_up_gemm",
    "ffn_down": "h3_ffn_down_gemm",
}
GEMM_ROW_OPS = {
    "h3_attention_o_gemm": "rl_engine.ops.gemm.h3_projections.H3AttentionOGemmOp",
    "h3_ffn_gate_up_gemm": "rl_engine.ops.gemm.h3_projections.H3FFNGateUpGemmOp",
    "h3_ffn_down_gemm": "rl_engine.ops.gemm.h3_ffn_down.H3FFNDownGemmOp",
}
_GEMM_ATTRS = {
    "h3_attention_o_gemm": "o_gemm",
    "h3_ffn_gate_up_gemm": "gate_up_gemm",
    "h3_ffn_down_gemm": "down_gemm",
}
INTERIM_GEMM = "triton _det_gemm_fp32_kernel (FP32 K loop, one BF16 rounding)"
INTERIM_ATTENTION = "DeterministicAttentionOp(causal=False)"
# Nodes run by ``ops.qk_norm`` (block and refiner alike).
HEAD_NORM_NODES = ("q_norm", "k_norm")


def gemm_rows_supported(device: torch.device | None = None) -> bool:
    """Whether the GEMM rows' operators run here.

    They declare SM90 (H100) only, and both of their backends (``FixedFP32Backend`` in
    ``h3_projection_fp32`` and ``h3_down_fp32_backend``) launch the Triton
    ``_det_gemm_fp32_kernel``, so Triton must be importable as well.
    """

    if device is not None and device.type != "cuda":
        return False  # e.g. weights on the CPU: the rows have no CPU path
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(device) != (9, 0):
        return False
    try:
        from rl_engine.backends.shared.triton.gemm import det_gemm
    except ImportError:
        return False
    return bool(det_gemm._TRITON_AVAILABLE)


def _gemm_row_op(row: str):
    import importlib

    module, _, name = GEMM_ROW_OPS[row].rpartition(".")
    return getattr(importlib.import_module(module), name)()


class CandidateOps:
    """The operators bound to the block's nodes, resolved once per run.

    The registry resolves the norm, gate, AdaLN-projection, QKV and MM-RoPE operators.
    Both RoPE nodes use the same instance resolved for the execution device. The replay
    names its interim operators explicitly to select deterministic backends available on
    the device.

    ``gemm_rows`` binds ``o_proj`` / ``ffn_gate_up`` / ``ffn_down``: ``"row"`` to their rows'
    operators (``GEMM_ROW_OPS``; SM90 with Triton, raises elsewhere), ``"interim"`` to the interim
    FP32-K-loop GEMM, ``"auto"`` (the default) to the rows where they run and to the interim
    GEMM otherwise. ``device`` is the device the ops will run on (the probe needs its capability;
    ``None`` is the current one). ``bindings(ops)`` states which one ran, per node.
    """

    def __init__(
        self,
        registry: KernelRegistry | None = None,
        attention: str = "auto",
        gemm_rows: str = "auto",
        device: torch.device | None = None,
    ) -> None:
        if gemm_rows not in ("auto", "row", "interim"):
            raise ValueError(f"gemm_rows must be 'auto', 'row' or 'interim', not {gemm_rows!r}")

        from rl_engine.backends.cuda.activation.swiglu import SwiGLUCudaOp
        from rl_engine.backends.cuda.attention.deterministic_attn import DeterministicAttentionOp
        from rl_engine.backends.shared.triton.gemm.det_gemm import TritonDetGemmOp

        registry = registry or KernelRegistry()
        self.projection = registry.get_op("adaln_projection_3mod", device="cuda")
        self.norm = registry.get_op("h3_rmsnorm", device="cuda")
        self.qk_norm = registry.get_op("h3_qk_rmsnorm_d128", device="cuda")
        self.gate = registry.get_op("adaln_gate_residual", device="cuda")
        self.rope = registry.get_op("h3_mm_rope_3axis_partial", device=device or "cuda")
        self.gemm = TritonDetGemmOp()
        self.qkv = registry.get_op("h3_qkv_gemm", device="cuda")
        self.attention = DeterministicAttentionOp()
        self.attention_h3 = None
        if attention != "interim":
            # h3_full_attention (#553): query-chunked, bounded workspace, same #240 arithmetic
            try:
                from rl_engine.backends.cuda.attention.h3_full_attention import (
                    H3FullAttentionOp,
                    _extension,
                )

                _extension()
                self.attention_h3 = H3FullAttentionOp()
            except (ImportError, RuntimeError):
                if attention == "h3_full":
                    raise
        self.swiglu = SwiGLUCudaOp()
        self.o_gemm = self.gate_up_gemm = self.down_gemm = None
        if gemm_rows == "row" and not gemm_rows_supported(device):
            raise RuntimeError("the H3 GEMM rows (#535, #554) need SM90 and Triton")
        if gemm_rows == "row" or (gemm_rows == "auto" and gemm_rows_supported(device)):
            for row, attr in _GEMM_ATTRS.items():
                setattr(self, attr, _gemm_row_op(row))

    def gemm_op(self, row: str):
        """The operator bound to GEMM row ``row``, or ``None`` for the interim GEMM."""

        return getattr(self, _GEMM_ATTRS[row], None)

    def backends(self) -> dict[str, str]:
        return {
            name: f"{type(op).__module__}.{type(op).__name__}"
            for name, op in vars(self).items()
            if op is not None
        }


def _w(ctx: dict[str, Any], name: str) -> torch.Tensor:
    return ctx["weights"][f"{ctx.get('prefix', BLOCK)}.{name}"]


def _parameter_prefix(ctx: dict[str, Any]) -> str:
    """The module a GEMM row's gradients belong to; a block's weights keep block 0's names."""

    return ctx.get("parameter_prefix", ctx.get("prefix", BLOCK))


def _heads(x: torch.Tensor) -> torch.Tensor:
    return x.unflatten(-1, (HEADS, HEAD_DIM))


class _InterimLinear(torch.autograd.Function):
    """``y = x @ W^T`` on the Triton FP32-accumulate kernel, rounded to BF16 once.

    Interim binding for the block's GEMM rows. ``TritonDetGemmOp.__call__``
    reduces K as a tree with BF16 nodes (about 3x cuBLAS's error at these
    shapes); ``_triton_gemm_fp32`` runs one fixed-order FP32 K loop (no
    split-K), so each output row depends only on its own input row. The
    backward uses the same kernel for ``dX`` (reduction over the output
    features, row-local) and ``dW`` (reduction over tokens).
    """

    @staticmethod
    def forward(ctx, x2, weight):
        from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm_fp32

        ctx.save_for_backward(x2, weight)
        return _triton_gemm_fp32(x2, weight.t()).to(x2.dtype)

    @staticmethod
    def backward(ctx, grad):
        from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_gemm_fp32

        x2, weight = ctx.saved_tensors
        grad = grad.contiguous()
        dx = _triton_gemm_fp32(grad, weight).to(x2.dtype)
        dw = _triton_gemm_fp32(grad.t(), x2).to(weight.dtype)
        return dx, dw


def _cand_linear(ops: CandidateOps, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    flat = x.reshape(-1, x.shape[-1])
    return _InterimLinear.apply(flat, weight).view(*x.shape[:-1], weight.shape[0])


def cand_gemm(
    ops: CandidateOps, row: str, x: torch.Tensor, weight: torch.Tensor, parameter_id: str
) -> torch.Tensor:
    """GEMM row ``row`` on ``x``: its operator with the rows' logical keys, or the interim GEMM.

    The row operators reduce the weight gradient over the logical ``(batch row, position)`` keys
    in a ``canonical_backward_session`` (``gemm_session``), one parameter per ``parameter_id``.
    """

    op = ops.gemm_op(row) if hasattr(ops, "gemm_op") else None
    if op is None:
        return _cand_linear(ops, x, weight)
    flat = x.reshape(-1, x.shape[-1])
    out = op(flat, weight, logical_keys=_row_keys(x), parameter_id=parameter_id)
    return out.view(*x.shape[:-1], weight.shape[0])


def binds_gemm_rows(ops: Any) -> bool:
    return hasattr(ops, "gemm_op") and any(ops.gemm_op(row) is not None for row in GEMM_ROW_OPS)


@contextmanager
def canonical_session(needed: bool):
    """The canonical backward session the keyed rows need, unless the caller already opened one.

    One session holds one forward and one backward of the keyed rows: a second forward of a
    trainable weight registers the same logical rows again (refused as duplicate keys), and a
    forward after backward started is refused by the session. Run each step in its own context.
    If the body raises, the error propagates as it is; the session is validated only when the
    body completed and its backward started.
    """

    from rl_engine.ops.autograd.canonical_backward import active_session, canonical_backward_session

    if not needed or active_session() is not None:
        yield
        return
    with canonical_backward_session() as session:
        yield
        if session.backward_started:
            session.validate_complete()


def gemm_session(ops: Any):
    """The canonical session for the GEMM rows' weight gradients, when ``ops`` binds the rows."""

    return canonical_session(binds_gemm_rows(ops))


def bindings(ops: Any, nodes=None) -> dict[str, Binding]:
    """Each node's binding as ``ops`` runs it: RoPE, the GEMM rows, attention and the per-head Q/K
    norm say which operator ran (a norm the registry resolved to its PyTorch reference is
    ``reference``).

    ``nodes`` defaults to the block's ``NODES`` (the refiner passes its own). Without ``ops`` the
    static bindings are returned.
    """

    out = {}
    for node in NODES if nodes is None else nodes:
        binding = node.binding
        if ops is not None and node.name in ("rope_q", "rope_k"):
            # The registry can select Native for both nodes. Record its name in fallback runs.
            rope = getattr(ops, "rope", None)
            if rope is not None:
                binding = Binding(binding.rfc_row, binding.status, type(rope).__name__)
        if ops is not None and node.name in GEMM_ROWS:
            # ops without ``gemm_op`` run the interim GEMM (``cand_gemm``), so report that
            accessor = getattr(ops, "gemm_op", None)
            op = accessor(GEMM_ROWS[node.name]) if accessor is not None else None
            if op is None:
                binding = Binding(binding.rfc_row, "interim", INTERIM_GEMM)
        if ops is not None and node.name == "attention" and hasattr(ops, "attention_h3"):
            if ops.attention_h3 is None:
                binding = Binding(binding.rfc_row, "interim", INTERIM_ATTENTION)
        if ops is not None and node.name in HEAD_NORM_NODES and hasattr(ops, "qk_norm"):
            # the registry falls back to NativeH3QKRMSNormOp when the CUDA row does not load
            ran = type(ops.qk_norm).__name__
            if ran != binding.backend.split(".", 1)[0]:
                binding = Binding(binding.rfc_row, "reference", f"{ran}.forward")
        out[node.name] = binding
    return out


def _cand_attention(ops: CandidateOps, q, k, v) -> torch.Tensor:
    if ops.attention_h3 is not None:  # BSHD, bounded workspace
        q, k, v = (t.contiguous() for t in (q, k, _heads(v)))
        return ops.attention_h3(q, k, v).flatten(2, 3)
    q, k, v = (t.transpose(1, 2).contiguous() for t in (q, k, _heads(v)))
    out = ops.attention(q, k, v, causal=False)
    return out.transpose(1, 2).flatten(2, 3)


def _cand_swiglu(ops: CandidateOps, projected: torch.Tensor) -> torch.Tensor:
    hidden, gate = projected.chunk(2, dim=-1)
    return ops.swiglu(gate.contiguous(), hidden.contiguous())


def _linear_node(name: str, source: str, weight: str, row: str) -> Node:
    """A GEMM row node; ``bindings(ops)`` reports ``interim`` when the interim GEMM ran."""

    return Node(
        name=name,
        inputs=(source,),
        binding=Binding(row, "row", GEMM_ROW_OPS[row]),
        candidate=lambda ops, ctx, x: cand_gemm(
            ops, row, x, _w(ctx, weight), f"{_parameter_prefix(ctx)}.{weight}"
        ),
        provider=lambda ctx, x: prov.provider_linear(x, _w(ctx, weight)),
        golden=lambda ctx, x: gold.golden_linear(x, _w(ctx, weight)),
        provider_bitwise_isolated=False,  # tree reduction vs cuBLAS
    )


def _row_keys(x: torch.Tensor) -> torch.Tensor:
    """Logical identity ``(batch row, token position)`` of every flattened row of ``[B, S, C]``.

    The parameter-gradient reduction of a projection sorts its rows by this key, so dW does not
    depend on the physical order the rows reach the GEMM in.
    """

    batch, seq = x.shape[0], x.shape[1]
    rows = torch.arange(batch, device=x.device).repeat_interleave(seq)
    positions = torch.arange(seq, device=x.device).repeat(batch)
    return torch.stack([rows, positions], dim=1)


QKV_WEIGHTS = ("attn.to_q.weight", "attn.to_k.weight", "attn.to_v.weight")
FUSED_QKV_CACHE = "_fused_qkv"


def evaluation_ctx(ctx: dict[str, Any]) -> dict[str, Any]:
    """``ctx`` for one evaluation of a graph: a shallow copy with its own fused-QKV cache.

    The three projection nodes of that evaluation share one combined call; a repeated
    evaluation of the same ``ctx`` (a repeat or determinism check), or one with other ops,
    always recomputes and never reads an earlier evaluation's outputs.
    """

    return {**ctx, FUSED_QKV_CACHE: {}}


def fused_qkv(
    ctx: dict[str, Any], x: torch.Tensor, weights: tuple[torch.Tensor, ...], ops: Any
) -> Any:
    """``(q, k, v)`` of one combined ``h3_qkv_gemm`` call, shared by the three projection nodes.

    The first node to run on ``x`` makes the call (``ops.qkv(x2d, wq, wk, wv)``, with the rows'
    logical keys); the others read its outputs. The cache lives for one graph evaluation
    (``evaluation_ctx``, used by ``run_graph`` / ``run_isolated``) and is keyed on the identity of
    ``ops``, ``x`` and the three weights, so other ops, inputs or weights always recompute.

    A ``ctx`` that ``evaluation_ctx`` did not make is refused: a cache added to a caller's own,
    reused ``ctx`` would let a later evaluation read an earlier one's outputs.
    """

    key = (ops, x, *weights)
    cache = ctx.get(FUSED_QKV_CACHE)
    if cache is None:
        raise ValueError("fused_qkv needs the ctx of one graph evaluation (evaluation_ctx)")
    cached = cache.get("key")
    if cached is None or any(a is not b for a, b in zip(cached, key, strict=True)):
        flat = x.reshape(-1, x.shape[-1])
        cache.update(key=key, outputs=ops.qkv(flat, *weights, logical_keys=_row_keys(x)))
    return cache["outputs"]


def _qkv_node(name: str, weight: str) -> Node:
    """Q, K or V projection: the ``h3_qkv_gemm`` row (fixed-order Triton GEMM, BF16).

    The three nodes share one call of the row's combined operator, so the input gradient is the
    fused ``[Q; K; V]`` backward (FP32 over all three, one rounding) the row promises, not three
    separately rounded gradients added by autograd. The forward bytes are those of each
    projection alone.
    """

    index = QKV_WEIGHTS.index(weight)

    def candidate(ops, ctx, x):
        """This node's slice of the one fused ``[Q; K; V]`` call, shaped like ``x``."""
        weights = tuple(_w(ctx, w) for w in QKV_WEIGHTS)
        return fused_qkv(ctx, x, weights, ops)[index].view(*x.shape[:-1], -1)

    return Node(
        name=name,
        inputs=("norm1",),
        binding=Binding("h3_qkv_gemm", "row", "H3QKVGemmCudaOp.forward"),
        candidate=candidate,
        provider=lambda ctx, x: prov.provider_linear(x, _w(ctx, weight)),
        golden=lambda ctx, x: gold.golden_linear(x, _w(ctx, weight)),
        provider_bitwise_isolated=False,  # fixed-order K loop vs cuBLAS
    )


def _norm_modulate_node(name: str, source: str, weight: str, shift: int, scale: int) -> Node:
    return Node(
        name=name,
        inputs=(source, "adaln_projection"),
        binding=Binding("h3_rmsnorm", "row", "H3RMSNormCudaOp.forward_modulated"),
        candidate=lambda ops, ctx, x, t: ops.norm.forward_modulated(
            x, _w(ctx, weight), t[shift], t[scale], ctx["index"]
        ),
        provider=lambda ctx, x, t: prov.provider_norm_modulate(
            x, _w(ctx, weight), t[shift], t[scale], ctx["index"]
        ),
        golden=lambda ctx, x, t: gold.golden_norm_modulate(
            x, _w(ctx, weight), t[shift], t[scale], ctx["index"]
        ),
        provider_bitwise_isolated=True,
    )


def _head_norm_node(name: str, source: str, weight: str) -> Node:
    return Node(
        name=name,
        inputs=(source,),
        binding=Binding("h3_qk_rmsnorm_d128", "row", "H3QKRMSNormCudaOp.forward"),
        candidate=lambda ops, ctx, x: ops.qk_norm(_heads(x), _w(ctx, weight)),
        provider=lambda ctx, x: prov.provider_head_rmsnorm(_heads(x), _w(ctx, weight)),
        golden=lambda ctx, x: gold.golden_rmsnorm(_heads(x), _w(ctx, weight)),
        provider_bitwise_isolated=True,
    )


def _rope_node(name: str, source: str) -> Node:
    return Node(
        name=name,
        inputs=(source,),
        binding=Binding("h3_mm_rope_3axis_partial", "row", "TritonH3MMRoPEOp"),
        candidate=lambda ops, ctx, x: ops.rope(x, *ctx["rope"]),
        provider=lambda ctx, x: prov.provider_apply_rotary(x, *ctx["rope"]),
        golden=lambda ctx, x: gold.golden_apply_rotary(x, *ctx["rope_fp32"]),
        provider_bitwise_isolated=True,
    )


def _gate_node(name: str, residual: str, sublayer: str, gate: int) -> Node:
    return Node(
        name=name,
        inputs=(residual, sublayer, "adaln_projection"),
        binding=Binding("adaln_gate_residual", "row", "H3GateResidualCudaOp"),
        candidate=lambda ops, ctx, r, y, t: ops.gate(r, y, t[gate], ctx["index"]),
        provider=lambda ctx, r, y, t: prov.provider_gate_residual(r, t[gate], ctx["index"], y),
        golden=lambda ctx, r, y, t: gold.golden_gate_residual(r, t[gate], ctx["index"], y),
        provider_bitwise_isolated=True,
    )


def _adaln_params(ctx):
    return _w(ctx, "adaln_proj.linear.weight"), _w(ctx, "adaln_proj.linear.bias")


NODES: list[Node] = [
    Node(
        name="adaln_projection",
        inputs=("temb",),
        binding=Binding("adaln_projection_3mod", "row", "H3AdaLNProjectionCudaOp"),
        candidate=lambda ops, ctx, temb: ops.projection(temb, *_adaln_params(ctx)),
        provider=lambda ctx, temb: prov.provider_adaln_modulation(temb, *_adaln_params(ctx)),
        golden=lambda ctx, temb: gold.golden_adaln_tables(temb, *_adaln_params(ctx)),
        provider_bitwise_isolated=False,  # tensor-core tree vs cuBLAS
    ),
    _norm_modulate_node("norm1", "hidden", "norm1.weight", shift=0, scale=1),
    _qkv_node("q_proj", "attn.to_q.weight"),
    _qkv_node("k_proj", "attn.to_k.weight"),
    _qkv_node("v_proj", "attn.to_v.weight"),
    _head_norm_node("q_norm", "q_proj", "attn.norm_q.weight"),
    _head_norm_node("k_norm", "k_proj", "attn.norm_k.weight"),
    _rope_node("rope_q", "q_norm"),
    _rope_node("rope_k", "k_norm"),
    Node(
        name="attention",
        inputs=("rope_q", "rope_k", "v_proj"),
        # ``bindings(ops)`` reports ``interim`` when H3FullAttentionOp could not be loaded
        binding=Binding(
            "h3_full_attention",
            "row",
            "rl_engine.backends.cuda.attention.h3_full_attention.H3FullAttentionOp",
        ),
        candidate=lambda ops, ctx, q, k, v: _cand_attention(ops, q, k, v),
        provider=lambda ctx, q, k, v: prov.provider_attention(q, k, _heads(v)),
        golden=lambda ctx, q, k, v: gold.golden_attention(q, k, _heads(v)),
        provider_bitwise_isolated=False,
    ),
    _linear_node("o_proj", "attention", "attn.to_out.0.weight", "h3_attention_o_gemm"),
    _gate_node("residual_attn", "hidden", "o_proj", gate=2),
    _norm_modulate_node("norm2", "residual_attn", "norm2.weight", shift=3, scale=4),
    _linear_node("ffn_gate_up", "norm2", "ff.net.0.proj.weight", "h3_ffn_gate_up_gemm"),
    Node(
        name="swiglu",
        inputs=("ffn_gate_up",),
        binding=Binding("h3_swiglu", "interim", "SwiGLUCudaOp"),
        candidate=lambda ops, ctx, x: _cand_swiglu(ops, x),
        provider=lambda ctx, x: prov.provider_swiglu(x),
        golden=lambda ctx, x: gold.golden_swiglu(x),
        provider_bitwise_isolated=False,  # one FP32 rounding vs the eager two
    ),
    _linear_node("ffn_down", "swiglu", "ff.net.2.weight", "h3_ffn_down_gemm"),
    _gate_node("residual_mlp", "residual_attn", "ffn_down", gate=5),
]
NODE_NAMES = tuple(node.name for node in NODES)
OUTPUT = NODES[-1].name

# Gradient leaves of the backward replay: the block input, temb and every block parameter.
PARAM_LEAVES = (
    "adaln_proj.linear.weight",
    "adaln_proj.linear.bias",
    "norm1.weight",
    "attn.to_q.weight",
    "attn.to_k.weight",
    "attn.to_v.weight",
    "attn.norm_q.weight",
    "attn.norm_k.weight",
    "attn.to_out.0.weight",
    "norm2.weight",
    "ff.net.0.proj.weight",
    "ff.net.2.weight",
)


# --- Inputs ---------------------------------------------------------------------------------


def make_block_context(
    weights: dict[str, torch.Tensor], *, layout: str, seed: int = 0, batch: int = 1
) -> dict[str, Any]:
    """Block-0 weights, a packed FL2VA layout, the timestep embedding and a seeded input.

    ``temb`` comes from the provider's conditioning path (``h3_chain`` covers
    those rows); the block input is a seeded BF16 stand-in for the packed
    projections, which are other rows. Batch rows ``b > 0`` get their own
    seeded inputs; row 0 is the same tensor at every ``batch``.
    """

    spec = H3_BLOCK_LAYOUTS[layout]
    packed = h3_fl2va_layout(
        num_text_tokens=spec["num_text_tokens"],
        num_latent_frames=spec["num_latent_frames"],
        latent_height=spec["latent_height"],
        latent_width=spec["latent_width"],
        num_audio_latents=spec["num_audio_latents"],
        device=weights["time_embedder.linear_1.weight"].device,
    )
    seq_len = packed["position_ids"].shape[0]
    w = weights
    device = w["time_embedder.linear_1.weight"].device  # every tensor of the context lives here
    timestep = h3_timesteps(NUM_TIMESTEPS, seed=seed, device=device)
    with torch.no_grad():
        features = prov.provider_time_proj(timestep)
        temb = prov.provider_time_embedder(
            features,
            w["time_embedder.linear_1.weight"],
            w["time_embedder.linear_1.bias"],
            w["time_embedder.linear_2.weight"],
            w["time_embedder.linear_2.bias"],
        )
    rows = [
        torch.randn((1, seq_len, HIDDEN), generator=torch.Generator().manual_seed(seed + 2 + b))
        for b in range(batch)
    ]
    hidden = torch.cat(rows).to(torch.bfloat16).to(device)
    return {
        "layout": layout,
        "seq_len": seq_len,
        "batch": batch,
        "weights": weights,
        "temb": temb,
        "hidden": hidden,
        "index": packed["timestep_indices"] * 3 + packed["token_tags"],
        "position_ids": packed["position_ids"],
        "rope": prov.provider_rope(packed["position_ids"]),
        "rope_fp32": gold.golden_rope_tables(packed["position_ids"]),
    }


@contextmanager
def strict_fp32_matmul():
    """Golden matmuls in full FP32: no TF32, no reduced-precision reductions."""

    saved = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = saved


# --- Graph execution ------------------------------------------------------------------------


def run_graph(
    mode: str, ctx: dict[str, Any], ops: CandidateOps | None = None, nodes: list[Node] | None = None
) -> dict[str, Any]:
    """Every node's output for one mode ("candidate", "provider" or "golden").

    ``nodes`` defaults to the block's ``NODES`` (the refiner passes its own).
    """

    ctx = evaluation_ctx(ctx)
    values: dict[str, Any] = {name: ctx[name] for name in ("hidden", "temb") if name in ctx}
    # Diagnostic hybrids only: these candidate nodes run their provider replay instead.
    provider_nodes = ctx.get("provider_nodes", ())
    with strict_fp32_matmul():
        for node in NODES if nodes is None else nodes:
            args = [values[name] for name in node.inputs]
            if mode == "candidate" and node.name in provider_nodes:
                values[node.name] = node.provider(ctx, *args)
            elif mode == "candidate":
                values[node.name] = node.candidate(ops, ctx, *args)
            elif mode == "provider":
                values[node.name] = node.provider(ctx, *args)
            else:
                values[node.name] = node.golden(ctx, *args)
            observer = ctx.get("node_observer")
            if observer is not None:
                observer(node.name)
    return values


def _weights_device(weights: Mapping[str, torch.Tensor]) -> torch.device:
    """The device the block's weights (and so its ops) live on."""

    return next(iter(weights.values())).device


def run_isolated(
    ctx: dict[str, Any],
    ops: CandidateOps,
    provider: dict[str, Any],
    nodes: list[Node] | None = None,
) -> dict[str, Any]:
    """Each candidate node fed the provider's inputs to that node (forward only).

    The nodes are evaluated one by one on the provider's values, so there is no graph to run a
    backward through. Without ``no_grad`` a weight that requires grad would make the GEMM rows ask
    for a canonical backward session.
    """

    ctx = evaluation_ctx(ctx)
    # as in ``run_graph``: the GEMM rows refuse TF32, which a caller may have enabled
    with torch.no_grad(), strict_fp32_matmul():
        return {
            node.name: node.candidate(ops, ctx, *[provider[name] for name in node.inputs])
            for node in (NODES if nodes is None else nodes)
        }


def _flat(value: Any) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    return [t for item in value for t in _flat(item)]


def _batch_row(value: Any, row: int, batch: int) -> Any:
    """Row ``row`` of a batched activation; AdaLN tables have no batch axis."""

    if isinstance(value, torch.Tensor):
        return value[row : row + 1] if value.dim() >= 3 and value.shape[0] == batch else value
    return tuple(_batch_row(v, row, batch) for v in value)


def _element_bits(tensor: torch.Tensor) -> torch.Tensor:
    """View each real H3 activation or gradient as a same-width integer without copying."""
    return tensor.view(_INT_BY_ELEMENT_SIZE[tensor.element_size()])


def bitwise(lhs: Any, rhs: Any) -> bool:
    return all(
        a.dtype == b.dtype and torch.equal(_element_bits(a), _element_bits(b))
        for a, b in zip(_flat(lhs), _flat(rhs), strict=True)
    )


def max_abs(lhs: Any, rhs: Any) -> float:
    maximum = 0.0
    for a, b in zip(_flat(lhs), _flat(rhs), strict=True):
        if a.numel():
            error = float((a.float() - b.float()).abs().max())
            if math.isnan(error):
                return error
            maximum = max(maximum, error)
    return maximum


def first_differing_row(lhs: Any, rhs: Any) -> int | None:
    """Earliest differing packed position, or -1 for a table or metadata mismatch."""

    first_row = None
    for a, b in zip(_flat(lhs), _flat(rhs), strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            return -1
        a, b = _element_bits(a), _element_bits(b)
        if a.dim() < 3:
            if not torch.equal(a, b):
                return -1  # a table row, not a sequence position
            continue
        diff = (a != b).flatten(start_dim=2).any(dim=-1).any(dim=0)
        rows = diff.nonzero()
        if rows.numel():
            row = int(rows[0, 0])
            first_row = row if first_row is None else min(first_row, row)
    return first_row


def rel_err(value: Any, golden: Any) -> float:
    """``max|value - golden| / max|golden|`` over a node's tensors."""

    num = den = 0.0
    for a, g in zip(_flat(value), _flat(golden), strict=True):
        g32 = g.float()
        error = float((a.float() - g32).abs().max())
        if not math.isfinite(error):
            return error
        num = max(num, error)
        den = max(den, float(g32.abs().max()))
    return num / max(den, 1e-30)


def ulp_err(value: torch.Tensor, golden: torch.Tensor) -> float:
    """``max|value - golden|`` in units of ``value.dtype``'s ulp at ``max|golden|``.

    ``rel_err`` of a stored gradient moves in steps of this ulp: its worst
    element is a single rounded number, so two equally valid reduction orders
    can differ by whole ulps there while every other element agrees.
    """

    g32 = golden.float()
    top = float(g32.abs().max())
    if top == 0.0:
        return 0.0
    ulp = torch.finfo(value.dtype).eps * 2.0 ** torch.floor(torch.log2(torch.tensor(top))).item()
    return float((value.float() - g32).abs().max()) / ulp


def digest(value: Any) -> str:
    """sha256 over a node's tensors' bytes, for comparing runs across processes or hosts."""

    h = hashlib.sha256()
    for t in _flat(value):
        h.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()


def _time_ms(fn: Callable[[], Any], repeats: int) -> float:
    fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1e3)
    return sorted(samples)[len(samples) // 2]


# --- Forward report -------------------------------------------------------------------------

FIRST_DRIFTS = ("first_drift", "first_isolated_drift", "first_repeat_drift", "first_batch_drift")
FORWARD_RUNS = ("provider", "golden", "chained", "repeat", "batched", "isolated")


def forward_runs(
    ctx: dict[str, Any], ctx2: dict[str, Any], ops: CandidateOps, nodes: list[Node] | None = None
) -> dict[str, dict[str, Any]]:
    """The ``FORWARD_RUNS`` a report compares; ``ctx2`` is ``ctx`` with a second batch row."""

    with torch.no_grad():
        provider = run_graph("provider", ctx, nodes=nodes)
        return {
            "provider": provider,
            "golden": run_graph("golden", ctx, nodes=nodes),
            "chained": run_graph("candidate", ctx, ops, nodes),
            "repeat": run_graph("candidate", ctx, ops, nodes),
            "batched": run_graph("candidate", ctx2, ops, nodes),
            "isolated": run_isolated(ctx, ops, provider, nodes),
        }


def node_entry(
    node: Node, bound: Binding, runs: dict[str, dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, bool]]:
    """``node``'s report entry and whether each ``FIRST_DRIFTS`` comparison was bitwise."""

    provider, golden, chained, repeat, batched, isolated = (
        runs[k][node.name] for k in FORWARD_RUNS
    )
    entry: dict[str, Any] = {
        "node": node.name,
        "rfc_row": bound.rfc_row,
        "status": bound.status,
        "backend": bound.backend,
        "provider_bitwise_isolated_promised": node.provider_bitwise_isolated,
        "repeat_bitwise_equal": bitwise(repeat, chained),
        "batch_row_bitwise_equal": bitwise(_batch_row(batched, 0, 2), chained),
        "chained_vs_provider": {
            "bitwise_equal": bitwise(chained, provider),
            "max_abs": max_abs(chained, provider),
        },
        "isolated_vs_provider": {
            "bitwise_equal": bitwise(isolated, provider),
            "max_abs": max_abs(isolated, provider),
        },
        "candidate_rel_err_vs_golden": rel_err(chained, golden),
        "provider_rel_err_vs_golden": rel_err(provider, golden),
        "candidate_sha256": digest(chained),
    }
    checks = (
        entry["chained_vs_provider"]["bitwise_equal"],
        entry["isolated_vs_provider"]["bitwise_equal"],
        entry["repeat_bitwise_equal"],
        entry["batch_row_bitwise_equal"],
    )
    return entry, dict(zip(FIRST_DRIFTS, checks, strict=True))


def add_node_entry(report, firsts, entry, checks) -> None:
    """Append ``entry`` and name it in ``firsts`` for every check that fails here first."""

    for key, ok in checks.items():
        if firsts[key] is None and not ok:
            firsts[key] = entry["node"]
    report["nodes"].append(entry)


def output_errors(runs: dict[str, dict[str, Any]], output: str) -> dict[str, float]:
    chained, provider, golden = (runs[k][output] for k in ("chained", "provider", "golden"))
    return {
        "candidate_rel_err_vs_golden": rel_err(chained, golden),
        "provider_rel_err_vs_golden": rel_err(provider, golden),
        "candidate_vs_provider_max_abs": max_abs(chained, provider),
    }


def run_block_case(
    weights: dict[str, torch.Tensor],
    *,
    layout: str,
    seed: int = 0,
    ops: CandidateOps | None = None,
    timing_repeats: int = 0,
) -> dict[str, Any]:
    """Forward replay of block 0: per-node agreement, invariance, accuracy and first drift."""

    ops = ops or CandidateOps(device=_weights_device(weights))
    ctx = make_block_context(weights, layout=layout, seed=seed, batch=1)
    ctx2 = make_block_context(weights, layout=layout, seed=seed, batch=2)
    runs = forward_runs(ctx, ctx2, ops)
    provider, golden, chained, isolated = (
        runs[k] for k in ("provider", "golden", "chained", "isolated")
    )

    report: dict[str, Any] = {
        "layout": layout,
        "seq_len": ctx["seq_len"],
        "seed": seed,
        "backends": ops.backends(),
        "golden_role": "block_mathematical_error_reference",
        "rope_acceptance_reference": "forward_fp32",
        "nodes": [],
    }
    bound = bindings(ops)
    rope_reference = NativeH3MMRoPEOp()
    firsts: dict[str, str | None] = dict.fromkeys((*FIRST_DRIFTS, "first_rope_acceptance_failure"))
    for node in NODES:
        name = node.name
        entry, checks = node_entry(node, bound[name], runs)
        entry["chained_vs_provider"]["first_differing_row"] = first_differing_row(
            chained[name], provider[name]
        )
        if name in ("rope_q", "rope_k"):
            # The provider input's dtype selects the coefficient and product rounding for H3.
            x = provider[node.inputs[0]]
            reference = rope_reference.forward_fp32(x, *ctx["rope"])
            tolerance = resolve_tolerance(
                load_contract(), judgment="forward_accuracy", op_class="elementwise", dtype=x.dtype
            )
            error = (isolated[name].float() - reference).abs()
            outside = error > tolerance.atol + tolerance.rtol * reference.abs()
            outside = outside | ~torch.isfinite(error)
            outside_count = int(outside.sum())
            entry["isolated_model_boundary_accuracy"] = {
                "passed": outside_count == 0,
                "outside_tolerance": outside_count,
                "max_abs_error": float(error.max()),
                "atol": tolerance.atol,
                "rtol": tolerance.rtol,
            }
            checks["first_rope_acceptance_failure"] = outside_count == 0
        add_node_entry(report, firsts, entry, checks)
    report.update(firsts)
    report["output"] = output_errors(runs, OUTPUT)
    report["permutation_probe"] = permutation_probe(ctx, ops, chained[OUTPUT], seed)
    if timing_repeats:
        with torch.no_grad():
            report["timing_ms"] = {
                "candidate_forward": _time_ms(
                    lambda: run_graph("candidate", ctx, ops), timing_repeats
                ),
                "provider_forward": _time_ms(lambda: run_graph("provider", ctx), timing_repeats),
            }
    return report


def permutation_probe(
    ctx: dict[str, Any], ops: CandidateOps, base_output: torch.Tensor, seed: int
) -> dict[str, Any]:
    """RFC #420 control H-C3, reported and not promised.

    Permute the packed rows together with every per-row tensor (positions,
    AdaLN indices); the block output should be the same permutation of the
    original. Row-local nodes keep each row's bytes, but attention sums over
    keys in packed order, so a different key order may round differently.
    """

    perm = torch.randperm(ctx["seq_len"], generator=torch.Generator().manual_seed(seed + 7))
    perm = perm.to(ctx["hidden"].device)
    permuted = {
        **ctx,
        "hidden": ctx["hidden"][:, perm],
        "index": ctx["index"][perm],
        "position_ids": ctx["position_ids"][perm],
        "rope": tuple(t[perm] for t in ctx["rope"]),
        "rope_fp32": tuple(t[perm] for t in ctx["rope_fp32"]),
    }
    with torch.no_grad():
        out = run_graph("candidate", permuted, ops)[OUTPUT]
    expected = base_output[:, perm]
    return {
        "bitwise_equal_after_permutation": bitwise(out, expected),
        "max_abs": max_abs(out, expected),
        "differing_rows": int(
            (_element_bits(out) != _element_bits(expected))
            .reshape(out.shape[1], -1)
            .any(dim=-1)
            .sum()
        ),
    }


# --- Backward report ------------------------------------------------------------------------


def _backward(
    mode: str, ctx: dict[str, Any], ops: CandidateOps | None, upstream: torch.Tensor
) -> tuple[dict[str, torch.Tensor], dict[str, list[torch.Tensor]]]:
    """Gradients of every leaf, and the gradient reaching each node's output, for one mode.

    The golden runs on FP32 copies of the leaves, so its gradients are not
    rounded to the BF16 parameter dtype. For the same reason the AdaLN input cast of the golden
    forward (``silu(temb)`` rounded to the weight dtype) is a no-op here: the golden gradient is the
    FP32 reference gradient, evaluated at the unrounded activation. On block 0's real weights
    keeping the cast moves the golden gradients by 1e-3 to 3e-3 relative, against the 1e-2
    candidate-to-golden error of the same leaves.
    """

    def leaf(t: torch.Tensor) -> torch.Tensor:
        t = t.detach().float() if mode == "golden" else t.detach()
        return t.clone().requires_grad_(True)

    leaves = {name: leaf(ctx["weights"][f"{BLOCK}.{name}"]) for name in PARAM_LEAVES}
    leaves["hidden"] = leaf(ctx["hidden"])
    leaves["temb"] = leaf(ctx["temb"])
    weights = {**ctx["weights"], **{f"{BLOCK}.{k}": leaves[k] for k in PARAM_LEAVES}}
    run_ctx = {**ctx, "weights": weights, "hidden": leaves["hidden"], "temb": leaves["temb"]}
    # ``run_graph`` makes the forward strict FP32, but the backward runs after it returns: without
    # this the golden gradients use TF32 matmuls whenever the caller enabled TF32.
    with strict_fp32_matmul(), gemm_session(ops if mode == "candidate" else None):
        values = run_graph(mode, run_ctx, ops)
        for node in NODES:
            for t in _flat(values[node.name]):
                if t.requires_grad:
                    t.retain_grad()
        out = values[OUTPUT]
        torch.autograd.backward(out, upstream.to(out.dtype))
    node_grads = {
        node.name: [
            t.grad if t.grad is not None else torch.zeros_like(t) for t in _flat(values[node.name])
        ]
        for node in NODES
    }
    return {name: t.grad for name, t in leaves.items()}, node_grads


def run_block_backward(
    weights: dict[str, torch.Tensor],
    *,
    layout: str,
    seed: int = 0,
    ops: CandidateOps | None = None,
    timing_repeats: int = 0,
) -> dict[str, Any]:
    """Backward replay of block 0.

    Per leaf (block input, ``temb`` and the 12 block parameters): repeat
    bitwise, and the candidate's and provider's error against the FP32
    golden. Per node, in reverse graph order: whether the gradient reaching
    the node's output repeats bitwise, and whether batch row 0 of a two-row
    batch gets the same bytes as the batch of one (rows are separate packed
    documents, so every activation gradient is row-local). Parameter
    gradients sum over the batch and are not part of the batch check.
    """

    ops = ops or CandidateOps(device=_weights_device(weights))
    ctx = make_block_context(weights, layout=layout, seed=seed, batch=1)
    ctx2 = make_block_context(weights, layout=layout, seed=seed, batch=2)
    generator = torch.Generator().manual_seed(seed + 11)
    up_row0 = torch.randn((1, ctx["seq_len"], HIDDEN), generator=generator)
    up_row1 = torch.randn((1, ctx["seq_len"], HIDDEN), generator=generator)
    device = ctx["hidden"].device
    upstream = up_row0.bfloat16().to(device)
    upstream2 = torch.cat([up_row0, up_row1]).bfloat16().to(device)

    golden, _ = _backward("golden", ctx, None, upstream)
    provider, _ = _backward("provider", ctx, None, upstream)
    first, first_nodes = _backward("candidate", ctx, ops, upstream)
    second, second_nodes = _backward("candidate", ctx, ops, upstream)
    batched, batched_nodes = _backward("candidate", ctx2, ops, upstream2)

    report: dict[str, Any] = {
        "layout": layout,
        "seq_len": ctx["seq_len"],
        "seed": seed,
        "leaves": {},
        "nodes": [],
    }
    for name in (*PARAM_LEAVES, "hidden", "temb"):
        report["leaves"][name] = {
            "repeat_bitwise_equal": bitwise(first[name], second[name]),
            "candidate_rel_err_vs_golden": rel_err(first[name], golden[name]),
            "provider_rel_err_vs_golden": rel_err(provider[name], golden[name]),
            "storage_dtype": str(first[name].dtype).removeprefix("torch."),
            "candidate_ulps_vs_golden": ulp_err(first[name], golden[name]),
            "provider_ulps_vs_golden": ulp_err(provider[name], golden[name]),
        }
    report["leaves"]["hidden"]["batch_row_bitwise_equal"] = bitwise(
        batched["hidden"][:1], first["hidden"]
    )
    first_repeat = first_batch = None
    for node in reversed(NODES):
        name = node.name
        row0 = [_batch_row(g, 0, 2) for g in batched_nodes[name]]
        entry: dict[str, Any] = {
            "node": name,
            "grad_repeat_bitwise_equal": bitwise(first_nodes[name], second_nodes[name]),
            "grad_batch_row_bitwise_equal": (
                bitwise(row0, first_nodes[name]) if node.name != "adaln_projection" else None
            ),
        }
        if first_repeat is None and not entry["grad_repeat_bitwise_equal"]:
            first_repeat = name
        if first_batch is None and entry["grad_batch_row_bitwise_equal"] is False:
            first_batch = name
        report["nodes"].append(entry)
    report["first_grad_repeat_drift"] = first_repeat
    report["first_grad_batch_drift"] = first_batch
    if timing_repeats:
        report["timing_ms"] = {
            "candidate_forward_backward": _time_ms(
                lambda: _backward("candidate", ctx, ops, upstream), timing_repeats
            ),
            "provider_forward_backward": _time_ms(
                lambda: _backward("provider", ctx, None, upstream), timing_repeats
            ),
        }
    return report
