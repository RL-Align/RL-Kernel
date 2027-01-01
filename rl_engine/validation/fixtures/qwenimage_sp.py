# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Real-width row-wise path of one Qwen-Image block, on one GPU or on a token shard."""

from contextlib import nullcontext

import torch

from rl_engine.backends.cuda.model_specific.qwenimage.final_adaln_out import (
    QwenImageFinalAdaLNOutCudaOp,
)
from rl_engine.backends.cuda.model_specific.qwenimage.replicated_modules import (
    replicated_linear,
    replicated_qk_rmsnorm,
    replicated_silu_projection,
)
from rl_engine.backends.cuda.model_specific.qwenimage.tp_attn_out_bias_gemm import (
    QwenImageTPAttnOutBiasGemmCudaOp,
)
from rl_engine.backends.cuda.model_specific.qwenimage.tp_mlp_gemm_gelu import (
    QwenImageTPMlpGemmGeluCudaOp,
)
from rl_engine.backends.cuda.model_specific.qwenimage.tp_qkv_bias_gemm import (
    QwenImageTPQKVBiasGemmCudaOp,
)
from rl_engine.backends.cuda.norm.adaln_modulation import CudaAdaLNModulationOp
from rl_engine.backends.cuda.rope.multi_axis_rope import MultiAxisRoPECudaOp
from rl_engine.distributed.algorithms.sequence_parallel import sequence_sharded
from rl_engine.ops.autograd.canonical_backward import canonical_backward_session
from rl_engine.ops.norm.canonical_rmsnorm import canonical_cuda_rmsnorm
from rl_engine.ops.rope.multi_axis_rope import build_multi_axis_cos_sin, qwen_image_positions

HIDDEN, HEADS = 3072, 24
GRIDS = {4096: (64, 64), 6032: (104, 58), 6889: (83, 83)}
TEXT_ROWS = 37
# Linear layers: name -> (output width, input width)
_LINEARS = {
    "img_in": (HIDDEN, 64),
    "img_mod": (6 * HIDDEN, HIDDEN),
    "img_qkv": (3 * HIDDEN, HIDDEN),
    "img_attn_out": (HIDDEN, HIDDEN),
    "img_mlp_up": (4 * HIDDEN, HIDDEN),
    "img_mlp_down": (HIDDEN, 4 * HIDDEN),
    "norm_out": (2 * HIDDEN, HIDDEN),
    "proj_out": (64, HIDDEN),
    "txt_in": (HIDDEN, 3584),
}


def make_image_block(tokens, device, *, batch=1, seed=386):
    """Seeded BF16 inputs, parameters and upstream gradients; equal on GPUs of one type."""
    generator = torch.Generator(device).manual_seed(seed)

    def rand(shape, scale):
        value = torch.randn(shape, generator=generator, device=device)
        return (value * scale).to(torch.bfloat16)

    case = {
        "image": rand((batch, tokens, 64), 1.0),
        "grad": rand((batch, tokens, 64), 0.125),
        "temb": rand((batch, HIDDEN), 0.3),
        "text": rand((TEXT_ROWS, 3584), 1.0),
        "text_grad": rand((TEXT_ROWS, HIDDEN), HIDDEN**-0.5),
        "txt_norm.weight": rand((3584,), 0.1) + 1,
        "img_q_norm.weight": rand((HIDDEN // HEADS,), 0.1) + 1,
        "img_k_norm.weight": rand((HIDDEN // HEADS,), 0.1) + 1,
    }
    for name, (out, width) in _LINEARS.items():
        case[name + ".weight"] = rand((out, width), width**-0.5)
        case[name + ".bias"] = rand((out,), 0.02)
    return case


def _gate_residual(residual, y, gate):
    # Plain PyTorch; the strict adaln_gate_residual operator is another row of the RFC.
    return residual + gate * y


def run_image_block(case, positions, shard=None, *, mark_shard=True):
    """Run forward and backward on the whole sequence or on one rank's tokens.

    Returns ``(rows, complete)``. ``rows`` are ``[B, tokens, -1]`` node outputs and their
    gradients (``d_`` names); ``complete`` holds replicated nodes and parameter gradients.
    The case and the RoPE ``positions`` hold this rank's tokens. Attention is replaced by an
    elementwise product, so that every node works on single tokens.
    """
    leaves = {
        name: value.detach().clone().requires_grad_()
        for name, value in case.items()
        if not name.endswith("grad")
    }
    batch, tokens = case["image"].shape[:2]
    device = case["image"].device
    if shard is None:
        keys = torch.cartesian_prod(
            torch.arange(batch, device=device), torch.arange(tokens, device=device)
        )
    else:
        keys = shard.logical_keys(batch, device)
    cos, sin = build_multi_axis_cos_sin(positions, device=device)
    nodes = {}

    def node(name, value):
        value.retain_grad()
        nodes[name] = value
        return value

    def linear(name, op, x, row_keys=keys):
        weight, bias = leaves[name + ".weight"], leaves[name + ".bias"]
        return node(name, op(x, weight, bias, logical_keys=row_keys, parameter_id=name))

    def per_sample(op, rows, shared):
        if shard is None:
            return op(*rows, *shared)
        return sequence_sharded(op, rows, shared, shard=shard)

    def sequence(x):
        return x.reshape(batch, tokens, -1)

    def flat(x):
        return x.reshape(batch * tokens, -1)

    def request_keys(rows):
        row = torch.arange(rows, device=device)
        return torch.stack((torch.zeros_like(row), row), 1)

    with canonical_backward_session() as session:
        # Replicated rows stay outside the shard: each rank has all of them.
        table = linear(
            "img_mod", replicated_silu_projection, leaves["temb"], row_keys=request_keys(batch)
        )
        modulation = table.chunk(2, -1)
        text_keys = request_keys(TEXT_ROWS)
        text = canonical_cuda_rmsnorm(
            leaves["text"],
            leaves["txt_norm.weight"],
            eps=1e-6,
            logical_keys=text_keys,
            parameter_id="txt_norm.weight",
        )
        text = linear("txt_in", replicated_linear, text, row_keys=text_keys)

        with session.sequence_shard(shard) if shard and mark_shard else nullcontext():
            hidden = sequence(linear("img_in", replicated_linear, flat(leaves["image"])))
            y, gate = per_sample(CudaAdaLNModulationOp(), (hidden,), (modulation[0],))
            node("img_norm1", y)
            qkv = linear("img_qkv", QwenImageTPQKVBiasGemmCudaOp(), flat(y))
            q, k, v = (part.reshape(-1, HEADS, HIDDEN // HEADS) for part in qkv.chunk(3, -1))
            heads = []
            for name, x in (("q", q), ("k", k)):
                x = replicated_qk_rmsnorm(
                    x,
                    leaves[f"img_{name}_norm.weight"],
                    logical_keys=keys,
                    parameter_id=f"img_{name}_norm.weight",
                )
                node(f"img_{name}_norm", x)
                x = MultiAxisRoPECudaOp()(
                    x.reshape(batch, tokens, HEADS, -1).contiguous(), cos, sin
                )
                heads.append(node(f"img_{name}_rope", x))
            mixed = flat(heads[0] * heads[1]) + flat(v)
            out = linear("img_attn_out", QwenImageTPAttnOutBiasGemmCudaOp(), mixed)
            hidden = per_sample(_gate_residual, (hidden, sequence(out)), (gate,))
            y, gate = per_sample(CudaAdaLNModulationOp(), (hidden,), (modulation[1],))
            node("img_norm2", y)
            mlp = QwenImageTPMlpGemmGeluCudaOp()(
                flat(y),
                *(leaves[f"img_mlp_{p}"] for p in ("up.weight", "up.bias")),
                *(leaves[f"img_mlp_{p}"] for p in ("down.weight", "down.bias")),
                logical_keys=keys,
                parameter_id="img_mlp",
            )
            node("img_mlp", mlp)
            hidden = per_sample(_gate_residual, (hidden, sequence(mlp)), (gate,))
            final = (leaves["temb"], leaves["norm_out.weight"], leaves["norm_out.bias"])
            hidden = node("norm_out", per_sample(QwenImageFinalAdaLNOutCudaOp(), (hidden,), final))
            output = linear("proj_out", replicated_linear, flat(hidden))
        torch.autograd.backward((output, text), (flat(case["grad"]), case["text_grad"]))
    session.validate_complete()
    rows, complete = {"d_image": leaves.pop("image").grad}, {}
    for name, value in nodes.items():
        replicated = name in ("img_mod", "txt_in")
        for key, tensor in ((name, value.detach()), ("d_" + name, value.grad)):
            if replicated:
                complete[key] = tensor
            else:
                rows[key] = tensor.reshape(batch, tokens, -1)
    complete |= {"d_" + name: leaf.grad for name, leaf in leaves.items()}
    return rows, complete


def image_positions(tokens):
    return qwen_image_positions(*GRIDS[tokens], 0)[0]
