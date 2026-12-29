# SPDX-License-Identifier: Apache-2.0
"""Strict packed-text binding for Megatron Bridge's native Muse Glimmer model."""

from __future__ import annotations

import os
from types import MethodType, SimpleNamespace

import torch
import torch.nn.functional as F

from rl_engine.models.muse_glimmer.workload import FULL_ATTENTION
from rl_engine.models.muse_glimmer.workload import OFFICIAL_FINGERPRINT as CFG
from rl_engine.models.muse_glimmer.workload import expected_layer_types
from rl_engine.reference.norm.rms_norm import shape_invariant_meansq

from .muse_weights import PADDED, separate_projections


def packed_rows(input_ids, packed_seq_params, position_ids=None):
    """Resolve token-local positions and the next-token targets for CP1 THD."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or not input_ids.numel():
        raise ValueError("expected one packed [1,T] token stream")
    ids = input_ids.flatten()
    if ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("expected integer token IDs")
    if ((ids < 0) | (ids >= CFG["vocab_size"]) | (ids == 200091) | (ids == 200092)).any().item():
        raise ValueError("expected text tokens in the real Muse vocabulary")
    if packed_seq_params is None:
        cu = ids.new_tensor([0, len(ids)], dtype=torch.int32)
    else:
        if getattr(packed_seq_params, "qkv_format", "thd") != "thd":
            raise ValueError("expected THD packed rows")
        cu = packed_seq_params.cu_seqlens_q
        if cu is None or cu.ndim != 1 or cu.dtype != torch.int32 or cu.device != ids.device:
            raise ValueError("expected int32 cumulative sequence lengths on the input device")
        for key in ("cu_seqlens_kv", "cu_seqlens_q_padded", "cu_seqlens_kv_padded"):
            other = getattr(packed_seq_params, key, None)
            if other is not None and not torch.equal(cu, other):
                raise ValueError("asymmetric or internally padded packed rows are unsupported")
    offsets = cu.tolist()
    lengths = [b - a for a, b in zip(offsets, offsets[1:])]
    if not lengths or offsets[0] != 0 or offsets[-1] != len(ids) or min(lengths) <= 0:
        raise ValueError("invalid packed sequence boundaries")
    if max(lengths) > CFG["max_position_embeddings"]:
        raise ValueError("sequence exceeds Muse context")
    rows = torch.arange(len(ids), device=ids.device)
    pos = rows - torch.repeat_interleave(cu[:-1], cu.diff(), output_size=len(ids))
    if position_ids is not None and not torch.equal(pos, position_ids.flatten()):
        raise ValueError("expected absolute positions within each packed sequence")
    targets = ids.long().roll(-1)
    targets[cu[1:].long() - 1] = 0
    return cu, max(lengths), pos, targets


class _GatherEmbedding(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, collective):
        return collective.all_reduce(x)

    @staticmethod
    def backward(ctx, grad):
        # Each global token row has exactly one owner and the loss is replicated.
        return grad, None


def _norm(x, weight=None, *, final=False, eps=1e-5):
    xf = x.float()
    var = shape_invariant_meansq(xf).unsqueeze(-1) + eps
    if weight is None:
        return (xf * var.pow(-0.5)).bfloat16()
    if final:
        return (xf * var.pow(-0.5) * weight.float()).bfloat16()
    return (xf * var.rsqrt() * (1 + weight.float())).bfloat16()


class MuseRuntime:
    """One per model, never installed on global Megatron classes."""

    def __init__(self, group, backend, device):
        from rl_engine.distributed.algorithms.collectives import collective_for_group
        from rl_engine.models.muse_glimmer.kv_head_replication import KVHeadLayout
        from rl_engine.models.muse_glimmer.tp_canonical_tree import fixed_leaf_tree_linear
        from rl_engine.ops.rope.rope_table import build_shared_rope_table, table_identity

        if os.getenv("RL_KERNEL_STRICT_CANONICAL_TP", "8") != "8":
            raise ValueError("canonical TP must be 8")
        if backend == "cuda":
            if torch.version.hip or torch.cuda.get_device_capability(device)[0] != 9:
                raise ValueError("CUDA Muse requires SM90")
            from rl_engine.backends.cuda.activation.swiglu import SwiGLUCudaOp
            from rl_engine.backends.cuda.norm.fused_add_norm import CudaFusedAddNormOp

            self.add_norm, self.swiglu = CudaFusedAddNormOp(), SwiGLUCudaOp()
        elif backend == "triton":
            from rl_engine.backends.shared.triton.activation.swiglu import TritonSwiGLUOp
            from rl_engine.backends.shared.triton.norm.fused_add_norm import TritonFusedAddNormOp

            self.add_norm, self.swiglu = TritonFusedAddNormOp(), TritonSwiGLUOp()
        else:
            raise ValueError("unsupported Muse backend")
        self.backend = backend
        self.group = group
        self.comm = (
            collective_for_group(group, device=device)
            if group is not None and group.size() > 1
            else None
        )
        if self.comm and self.comm.backend_id not in (
            "cuda_ipc_fixed_tree",
            "rocm_ipc_fixed_tree",
            "torch_distributed_balanced_tree",
        ):
            raise ValueError("Muse requires a deterministic TP collective")
        self.layout = KVHeadLayout(self.comm)
        self.tp, self.rank = self.layout.tp, self.layout.rank
        self.linear = fixed_leaf_tree_linear(backend)
        self.checkpoint = None
        self.rope = build_shared_rope_table(CFG["max_position_embeddings"], device=device)
        self.rope_hash = table_identity(*self.rope).sha256
        if self.comm is not None:
            digest = torch.tensor(
                list(bytes.fromhex(self.rope_hash)), device=device, dtype=torch.int32
            )
            if not (self.comm.all_gather(digest.view(1, -1)) == digest).all().item():
                raise ValueError("RoPE identity differs across TP ranks")

    def _reserve_rows(self, rows):
        # Gate/up dX stacks two BF16 lanes over the entire padded THD stream.
        required = 2 * rows * CFG["hidden_size"] * torch.bfloat16.itemsize
        if required <= self.comm.max_size_bytes:
            return
        from dataclasses import replace

        from rl_engine.distributed.algorithms.collectives import collective_for_group

        comm = collective_for_group(self.group, device=self.comm.device, min_size_bytes=required)
        # Old autograd contexts may still own the previous layout and collective.
        self.layout = replace(self.layout, collective=comm)
        self.comm = comm

    def prepare(self, ids, packed, positions, *, valid):
        from rl_engine.ops.rope.rope_table import table_identity

        error = None
        try:
            if not valid or self.checkpoint is None:
                raise ValueError("expected loaded, packed text with VIME-owned targets and loss")
            if table_identity(*self.rope).sha256 != self.rope_hash:
                raise ValueError("changed RoPE identity")
            cu, length, pos, targets = packed_rows(ids, packed, positions)
            if ids.device != self.rope[0].device:
                raise ValueError("expected tokens on the model device")
        except (ValueError, TypeError, RuntimeError, AttributeError) as exc:
            error = exc
        if self.comm is not None:
            # A bad rank must reject the batch before peers enter the embedding reduction.
            header = torch.tensor(
                [
                    error is None,
                    ids.numel() if not error else 0,
                    len(cu) if not error else 0,
                    torch.is_grad_enabled(),
                    self.backend == "cuda",
                ],
                device=self.comm.device,
                dtype=torch.int32,
            )
            peers = self.comm.all_gather(header).view(self.tp, -1)
            if error or not torch.equal(peers, header.expand_as(peers)):
                raise ValueError("invalid or inconsistent TP batch") from error
            # Every rank has agreed on the row count before entering IPC setup.
            self._reserve_rows(ids.numel())
            rows = torch.cat((cu, ids.flatten().int())).view(1, -1)
            if not (self.comm.all_gather(rows) == rows).all().item():
                raise ValueError("inconsistent TP token stream or row boundaries")
        if error:
            raise error
        return cu, length, pos, targets

    def embedding(self, ids, weight):
        local = ids.flatten().long() - self.rank * len(weight)
        valid = (local >= 0) & (local < len(weight))
        x = F.embedding(local.masked_fill(~valid, 0), weight).masked_fill(~valid[:, None], 0)
        if self.comm is not None:
            x = _GatherEmbedding.apply(x.contiguous(), self.comm)
        return _norm(x)

    def decode_layers(self, layers, x, cu, length, pos):
        from rl_engine.models.muse_glimmer.kv_head_replication import project_qkvg
        from rl_engine.models.muse_glimmer.tp_canonical_tree import (
            canonical_column_parallel_group,
            canonical_row_parallel_linear,
        )
        from rl_engine.ops.attention.gated_attention import global_gated_attention
        from rl_engine.ops.attention.local_gated_attention import local_gated_attention
        from rl_engine.ops.rope.qknorm_scaled_rope import qknorm_scaled_rope

        opts = dict(collective=self.comm, linear=self.linear)
        attention = dict(layout=self.layout, backend=self.backend)
        u = _norm(x, layers[0].input_layernorm.weight)
        for i, (layer, kind) in enumerate(
            zip(layers, expected_layer_types(len(layers)), strict=True)
        ):
            a, m = layer.self_attention, layer.mlp
            weights = (a.q_proj.weight, a.k_proj.weight, a.v_proj.weight, a.gate_proj.weight)
            q, k, v, gate = project_qkvg(u, weights, kv_storage="kv_replicated", **attention)
            local = kind != FULL_ATTENTION
            tables = (pos, *self.rope) if local else ()
            q, k = qknorm_scaled_rope(q, k, *tables, is_local=local, backend=self.backend)
            op = local_gated_attention if local else global_gated_attention
            result = op(q, k, v, gate, cu, length, **attention)
            out = canonical_row_parallel_linear(
                result, a.linear_proj.weight, "self_attn.o_proj", **opts
            )
            x, u = self.add_norm(out, x, a.post_layernorm.weight, layer.pre_mlp_layernorm.weight)
            gate, up = canonical_column_parallel_group(
                u, (m.gate_proj.weight, m.up_proj.weight), ("mlp.gate_proj", "mlp.up_proj"), **opts
            )
            down = canonical_row_parallel_linear(
                self.swiglu(gate, up), m.linear_fc2.weight, "mlp.down_proj", **opts
            )
            if i + 1 < len(layers):
                x, u = self.add_norm(
                    down, x, m.post_layernorm.weight, layers[i + 1].input_layernorm.weight
                )
            else:
                x = x + _norm(down, m.post_layernorm.weight, eps=CFG["post_norm_eps"])
        return x


class _Head(torch.autograd.Function):
    """Keep VIME's local logits and WS2 scores from *one* LM-head projection."""

    @staticmethod
    def forward(ctx, x, w, target, runtime):
        from rl_engine.models.muse_glimmer import vocab_parallel_softcap_logp as ws2

        shard = ws2._layout(runtime.tp)[runtime.rank]
        projections = []
        with torch.cuda.device(x.device):
            value, lse = ws2._forward(
                x, w, target, shard, runtime.backend, runtime.comm, projections
            )
        ctx.save_for_backward(x, w, target, value, lse)
        ctx.comm = runtime.comm
        logits = ws2.softcap_transform(torch.cat(projections), ws2.CAP, ws2.MULT)
        # WS2 already excludes padding from LSE. Keep padding finite because
        # VIME attaches 0 * logits.sum() to batches without response tokens.
        logits = F.pad(logits, (0, len(w) - logits.size(1)), value=0.0)
        ctx.mark_non_differentiable(logits, lse)
        ctx.set_materialize_grads(False)
        return logits, value, lse

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, _logits, grad, _lse):
        from rl_engine.models.muse_glimmer.vocab_parallel_softcap_logp import _backward

        x, w, ids, value, lse = ctx.saved_tensors
        with torch.cuda.device(x.device):
            dx, dw = _backward(
                x, w, ids, grad.float(), value, lse, ctx.comm, *ctx.needs_input_grad[:2]
            )
        return dx, dw, None, None


def _output(head, hidden, targets, runtime):
    return _Head.apply(hidden.contiguous(), head.weight, targets, runtime)


def _forward(
    model,
    input_ids,
    position_ids=None,
    attention_mask=None,
    labels=None,
    packed_seq_params=None,
    loss_mask=None,
):
    """VIME computes the loss and masking. Only packed causal text is accepted."""
    rt = model._muse_runtime
    cu, length, pos, targets = rt.prepare(
        input_ids, packed_seq_params, position_ids, valid=labels is None and attention_mask is None
    )
    x = rt.embedding(input_ids, model.embedding.word_embeddings.weight)
    x = rt.decode_layers(model.decoder.layers, x, cu, length, pos)
    x = _norm(x, model.decoder.final_norm.weight, final=True)
    # VIME's output_layer pre-hook captures the exact input and weight.
    model._vime_linear_logp_context = None
    logits, logp, lse = model.output_layer(x, targets, rt)
    captured = model._vime_linear_logp_context
    if (
        captured is None
        or captured.hidden is not x
        or captured.projection.weight is not model.output_layer.weight
    ):
        raise RuntimeError("VIME did not capture the Muse output projection")
    model._vime_linear_logp_context = SimpleNamespace(
        hidden=x,
        projection=captured.projection,
        vocab_partition=captured.vocab_partition,
        runtime=rt,
        logits=logits,
        targets=targets,
        logp=logp,
        lse=lse,
    )
    return logits.unsqueeze(0)


def bind_muse(model, group, backend):
    from megatron.bridge.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerModel

    if not isinstance(model, MuseGlimmerModel) or len(model.decoder.layers) != 52:
        raise ValueError("expected the complete Bridge MuseGlimmerModel")
    if (
        model.output_layer.weight is None
        or model.output_layer.weight.size(0) * group.size() != PADDED
    ):
        raise ValueError("incorrect padded vocabulary")
    runtime = MuseRuntime(group, backend, torch.device("cuda", torch.cuda.current_device()))
    separate_projections(model, runtime.rank, runtime.tp)
    model._muse_runtime = runtime
    model.forward = MethodType(_forward, model)
    model.output_layer.forward = MethodType(_output, model.output_layer)
    return model
