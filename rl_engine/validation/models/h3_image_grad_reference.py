# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""An independent reference for the gradients of ``h3-image-grad-v1``: eager autograd of the
Diffusers transformer in a wide dtype.

``h3_image_lora_gate`` compares every grid with the strict transformer on ``Grid(1, 1)``, so a
wrong VJP shared by both would still pass. This module computes the same step with nothing of
the strict path: ``MiniMaxH3ImageTransformer2DModel`` cast to ``dtype`` (FP64 for toy weights,
FP32 where FP64 does not fit), the gate's LoRA added by forward hooks
(``y + scale * (x A^T) B^T`` on the six targets of every block), and ``torch.autograd`` for the
gradients. Gradients come back under the gate's names (``block.<i>.lora.<target>.A`` ...,
``block.<i>.ff.hidden`` ...), so ``errors`` compares them tensor by tensor with
``||g - g_ref|| / ||g_ref||``.

``directional_check`` checks the reference itself against a central difference of the loss along
a random direction, so the bound rests on the forward only.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from typing import Any

import torch

from rl_engine.backends.cuda.model_specific.minimax_h3 import parallel_lora as pl
from rl_engine.validation.models import h3_image_lora_gate as gate
from rl_engine.validation.models import h3_image_step as hs

# gate block-shard leaf -> (Diffusers parameter under ``transformer_blocks.<i>.``, row half)
SHARD_SOURCE = {
    "attn.to_q.weight": ("attn.to_q.weight", None),
    "attn.to_k.weight": ("attn.to_k.weight", None),
    "attn.to_v.weight": ("attn.to_v.weight", None),
    "attn.to_out.0.weight": ("attn.to_out.0.weight", None),
    "ff.hidden": ("ff.net.0.proj.weight", 0),
    "ff.gate": ("ff.net.0.proj.weight", 1),
    "ff.net.2.weight": ("ff.net.2.weight", None),
}
assert set(SHARD_SOURCE) == set(gate.BLOCK_SHARDS)


def _half(t: torch.Tensor, which: int | None) -> torch.Tensor:
    if which is None:
        return t
    half = t.shape[0] // 2
    return t[:half] if which == 0 else t[half:]


@contextmanager
def _lora_hooks(model: Any, lora: list[dict] | None, scale: float, dtype: torch.dtype):
    """LoRA leaves in ``dtype`` and forward hooks that add ``scale * (x A^T) B^T``."""

    leaves: dict[str, torch.Tensor] = {}
    handles = []
    device = next(model.parameters()).device
    try:
        for i, block in enumerate(lora or []):
            module_block = model.transformer_blocks[i]
            for target in pl.TARGETS:
                a = block[target]["A"].to(device, dtype).clone().requires_grad_()
                b = block[target]["B"].to(device, dtype).clone().requires_grad_()
                leaves[f"block.{i}.lora.{target}.A"] = a
                leaves[f"block.{i}.lora.{target}.B"] = b
                module = module_block.get_submodule(target)

                def hook(_m, args, out, a=a, b=b):
                    # the low-rank path in the LoRA's dtype, added to the base output once
                    low = torch.nn.functional.linear(
                        torch.nn.functional.linear(args[0].to(a), a), b
                    )
                    return out + (scale * low).to(out.dtype)

                handles.append(module.register_forward_hook(hook))
        yield leaves
    finally:
        for h in handles:
            h.remove()


def _lora_grads(leaves: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The LoRA gradients under the gate's names (``ff.net.0.proj``'s B as hidden / gate)."""

    out = {}
    for name, leaf in leaves.items():
        g = leaf.grad
        assert g is not None, f"{name} got no gradient"
        if name.endswith(".lora.ff.net.0.proj.B"):
            out[name + ".hidden"], out[name + ".gate"] = _half(g, 0), _half(g, 1)
        else:
            out[name] = g
    return out


def _velocity(model: Any, inputs: hs.StepInputs, rows, embeds) -> torch.Tensor:
    device = next(model.parameters()).device
    layout = inputs.layout
    return model(
        hidden_states=rows,
        encoder_hidden_states=embeds,
        timestep=inputs.unique_timesteps.to(device),
        timestep_indices=inputs.timestep_indices.to(device),
        token_tags=layout.token_tags.to(device),
        position_ids=layout.position_ids.to(device),
        image_indices=layout.image_indices.to(device),
        text_indices=layout.text_indices.to(device),
        pdd_step_index=inputs.step,
        return_dict=False,
    )[0]


def reference_step(
    model: Any,
    inputs: hs.StepInputs,
    spec: gate.TrainSpec,
    upstream: torch.Tensor,
    *,
    lora: list[dict] | None = None,
    directions: Mapping[str, torch.Tensor] | None = None,
    epsilon: float = 0.0,
) -> dict[str, Any]:
    """The velocity and every gradient ``gate.train_step`` returns, by eager autograd of ``model``.

    ``model`` is the Diffusers transformer in the reference dtype (every parameter, FP64 or
    FP32). ``directions`` and ``epsilon`` move every leaf by ``epsilon * direction`` (by gate
    name) before the forward: ``directional_check`` uses them; the gradients are then not wanted.
    ``model`` comes back as it was: every parameter's bytes, ``requires_grad`` and ``grad``.
    """

    param = next(model.parameters())
    dtype, device = param.dtype, param.device
    named = dict(model.named_parameters())
    train: dict[str, torch.Tensor] = {}  # Diffusers name -> parameter that trains
    for name in spec.trainable:
        if name not in gate.INPUTS:
            train[name] = named[name]
    for b in sorted(spec.train_blocks):
        for source, _ in SHARD_SOURCE.values():
            train[f"transformer_blocks.{b}.{source}"] = named[f"transformer_blocks.{b}.{source}"]
    rows = inputs.image_rows.to(device=device, dtype=dtype).clone().requires_grad_()
    embeds = inputs.prompt_embeds.to(device=device, dtype=dtype).clone().requires_grad_()
    moved: list[tuple[torch.Tensor, torch.Tensor]] = []
    state = [(p, p.requires_grad, p.grad) for p in named.values()]
    try:
        model.requires_grad_(False)
        for p in train.values():
            p.grad = None
            p.requires_grad_(True)
        with _lora_hooks(model, lora if spec.lora else None, spec.lora_scale, dtype) as leaves:
            if directions is not None:
                with torch.no_grad():
                    for name, tensor in _gate_views(spec, train, leaves, rows, embeds).items():
                        if name in directions:
                            moved.append((tensor, tensor.clone()))
                            tensor.add_(directions[name].to(tensor), alpha=epsilon)
            velocity = _velocity(model, inputs, rows, embeds)
            loss = (velocity * upstream.to(velocity)).sum()
            if directions is not None:
                return {"velocity": velocity.detach(), "loss": float(loss.detach().double())}
            loss.backward()
            grads = _lora_grads(leaves)
        for name in spec.trainable:
            if name in ("image_rows", "prompt_embeds"):
                grad = rows.grad if name == "image_rows" else embeds.grad
                assert grad is not None, f"{name} got no gradient"
                grads[name] = grad
            elif named[name].grad is not None:
                grads[name] = named[name].grad
        for b in sorted(spec.train_blocks):
            for leaf, (source, which) in SHARD_SOURCE.items():
                grads[f"block.{b}.{leaf}"] = _half(
                    named[f"transformer_blocks.{b}.{source}"].grad, which
                )
        return {
            "velocity": velocity.detach(),
            "loss": float(loss.detach().double()),
            "grads": grads,
        }
    finally:
        with torch.no_grad():
            for tensor, saved in moved:
                tensor.copy_(saved)  # parameters of ``model`` come back to their bytes
        for p, requires_grad, grad in state:
            p.requires_grad_(requires_grad)
            p.grad = grad


def _gate_views(spec, train, leaves, rows, embeds) -> dict[str, torch.Tensor]:
    """Every leaf of the step under its gate name (views of the tensors that move)."""

    out: dict[str, torch.Tensor] = {"image_rows": rows, "prompt_embeds": embeds}
    out.update({n: t for n, t in train.items() if not n.startswith("transformer_blocks.")})
    for b in sorted(spec.train_blocks):
        for leaf, (source, which) in SHARD_SOURCE.items():
            out[f"block.{b}.{leaf}"] = _half(train[f"transformer_blocks.{b}.{source}"], which)
    for name, t in leaves.items():
        if name.endswith(".lora.ff.net.0.proj.B"):
            out[name + ".hidden"], out[name + ".gate"] = _half(t, 0), _half(t, 1)
        else:
            out[name] = t
    return out


def errors(
    grads: Mapping[str, torch.Tensor], reference: Mapping[str, torch.Tensor]
) -> dict[str, float]:
    """``||g - g_ref|| / ||g_ref||`` per gradient, in FP64."""

    out = {}
    for name, ref in reference.items():
        r = ref.detach().double()
        g = grads[name].detach().to(r.device).double()
        out[name] = float((g - r).norm() / r.norm().clamp_min(torch.finfo(torch.float64).tiny))
    return out


def group_errors(
    grads: Mapping[str, torch.Tensor],
    reference: Mapping[str, torch.Tensor],
    group: Callable[[str], str],
) -> dict[str, dict[str, float]]:
    """Per family: the reference norm, the candidate norm and the normalized error.

    A family that is zero on both sides (LoRA A under ``lora_b_zero``) has error 0; one that is
    zero in the reference only has error ``inf``.
    """

    sums: dict[str, list[float]] = {}
    for name, ref in reference.items():
        r = ref.detach().double()
        g = grads[name].detach().to(r.device).double()
        s = sums.setdefault(group(name), [0.0, 0.0, 0.0, 0.0])
        s[0] += float(r.pow(2).sum())
        s[1] += float(g.pow(2).sum())
        s[2] += float((g - r).pow(2).sum())
        s[3] += float((g * r).sum())
    return {
        k: {
            "reference_norm": a**0.5,
            "norm": b**0.5,
            "error": (c / a) ** 0.5 if a else (0.0 if b == 0 else float("inf")),
            "cosine": d / (a * b) ** 0.5 if a and b else 0.0,
        }
        for k, (a, b, c, d) in sorted(sums.items())
    }


def directional_check(
    model: Any,
    inputs: hs.StepInputs,
    spec: gate.TrainSpec,
    upstream: torch.Tensor,
    grads: Mapping[str, torch.Tensor],
    *,
    lora: list[dict] | None = None,
    epsilon: float = 1e-4,
    seed: int = 0,
    names: Iterable[str] | None = None,
) -> dict[str, float]:
    """``(L(x + e d) - L(x - e d)) / 2e`` against ``sum <grad, d>`` for a seeded random ``d``.

    ``d`` is normal on every leaf in ``names`` (default: every gradient), scaled per tensor to
    the tensor's own RMS so each leaf moves by about the same relative amount.
    """

    gen = torch.Generator().manual_seed(seed)
    views = _views_for_directions(model, inputs, spec, lora)
    directions = {}
    for name in names or grads:
        base = views[name]
        d = torch.randn(base.shape, generator=gen, dtype=torch.float64)
        rms = base.detach().double().pow(2).mean().sqrt().cpu()
        directions[name] = d * (rms if rms > 0 else 1.0)
    predicted = sum(
        float((grads[n].double() * directions[n].to(grads[n].device)).sum()) for n in directions
    )
    up = reference_step(
        model, inputs, spec, upstream, lora=lora, directions=directions, epsilon=epsilon
    )["loss"]
    down = reference_step(
        model, inputs, spec, upstream, lora=lora, directions=directions, epsilon=-epsilon
    )["loss"]
    measured = (up - down) / (2 * epsilon)
    return {
        "predicted": predicted,
        "central_difference": measured,
        "relative_error": abs(predicted - measured) / max(abs(measured), 1e-300),
    }


def _views_for_directions(model, inputs, spec, lora) -> dict[str, torch.Tensor]:
    """The current value of every leaf under its gate name (for the direction's scale)."""

    param = next(model.parameters())
    dtype = param.dtype
    named = dict(model.named_parameters())
    out: dict[str, torch.Tensor] = {
        "image_rows": inputs.image_rows.to(dtype),
        "prompt_embeds": inputs.prompt_embeds.to(dtype),
    }
    for name in spec.trainable:
        if name not in gate.INPUTS:
            out[name] = named[name]
    for b in sorted(spec.train_blocks):
        for leaf, (source, which) in SHARD_SOURCE.items():
            out[f"block.{b}.{leaf}"] = _half(named[f"transformer_blocks.{b}.{source}"], which)
    for i, block in enumerate((lora or []) if spec.lora else []):
        for target in pl.TARGETS:
            out[f"block.{i}.lora.{target}.A"] = block[target]["A"].to(dtype)
            b = block[target]["B"].to(dtype)
            if target == "ff.net.0.proj":
                out[f"block.{i}.lora.{target}.B.hidden"] = _half(b, 0)
                out[f"block.{i}.lora.{target}.B.gate"] = _half(b, 1)
            else:
                out[f"block.{i}.lora.{target}.B"] = b
    return out


__all__ = ["SHARD_SOURCE", "directional_check", "errors", "group_errors", "reference_step"]
