# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Gradient-enabled companion to QW4-29 for an unsharded VeOmni text decoder."""

from __future__ import annotations

from contextlib import ExitStack
from functools import partial

import torch
from torch import nn

from rl_engine.models.qwen4.spec import LAYER_TYPES, OFFICIAL_FINGERPRINT
from rl_engine.validation.models.qwen4_ws1_backward_chain import (
    backward_boundaries,
    check_backward_chain,
)


class VeOmniBackward(nn.Module):
    """Observe live autograd edges without importing VeOmni or modifying its arithmetic."""

    def __init__(self, text_model, lm_head):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = text_model
        self.lm_head = lm_head
        self.depth = len(text_model.layers)
        backward_boundaries(self.depth)
        cfg = text_model.config
        if (
            cfg.num_hidden_layers != self.depth
            or tuple(cfg.layer_types) != LAYER_TYPES[: self.depth]
            or cfg.hc_count != OFFICIAL_FINGERPRINT["hc_count"]
        ):
            raise ValueError("invalid VeOmni text schedule or HC count")
        if (
            cfg.split_ngram_parts < 1
            or cfg.indexer_compress_ratio < 1
            or cfg.indexer_budget < 1
            or cfg.indexer_budget % cfg.indexer_compress_ratio
        ):
            raise ValueError("invalid PLE shard count or QSA budget")
        self.frozen_ple = tuple(
            f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
            for i in range(cfg.split_ngram_parts)
        )
        self.unused = tuple(
            f"model.language_model.layers.{i}.self_attn.indexer.{key}.weight"
            for i, kind in enumerate(cfg.layer_types)
            if kind == "full_attention"
            for key in ("index_qk_proj", "q_layernorm", "k_layernorm")
        )
        self.decisions = {}
        self.provenance = []

    def forward(self, tokens):
        self.provenance = []
        text = self.model.language_model
        cfg = text.config
        if any(m.training for root in (text, self.lm_head) for m in root.modules()):
            raise ValueError("expected decoder and head in eval mode")
        if (
            self.lm_head.weight.untyped_storage().data_ptr()
            == text.embed_tokens.weight.untyped_storage().data_ptr()
        ):
            raise ValueError("expected an untied LM head")
        if not torch.is_grad_enabled() or tokens.ndim != 1 or tokens.dtype != torch.long:
            raise ValueError("expected a gradient-enabled flat int64 text request")
        n = tokens.numel()
        trace = {}
        prior_calls = {}
        self.decisions = {}

        def save(name, value, shape):
            if name in trace or not isinstance(value, torch.Tensor) or value.shape != shape:
                raise ValueError(f"{name}: duplicate or invalid activation")
            # A slice made inside a hook is not an ancestor of the loss.
            trace[name] = value
            _, layer_id, edge = name.split(".", 2)
            self.provenance[int(layer_id)]["activation_dtypes"][edge] = str(value.dtype)

        def observe(name, arity, module, args, output):
            if arity:
                if not isinstance(output, tuple) or len(output) != arity:
                    raise ValueError(f"{name}: expected a {arity}-tuple")
                output = output[0]
            save(name, output, (1, n, cfg.hidden_size))

        def residual(name, module, args):
            save(name, args[0], (1, n, cfg.hc_count * cfg.hidden_size))

        def kv(name, module, args, kwargs, output):
            if (
                len(args) != 2
                or not isinstance(output, tuple)
                or len(output) != 2
                or kwargs.get("stage") != "post_qk_norm_post_rope"
            ):
                raise ValueError(f"{name}: expected a post-RoPE QW4-07 call")
            info = getattr(module, "last_provenance", None)
            requested = args[0].is_cuda or getattr(module, "require_cuda_backend", False)
            backend = getattr(info, "backend", None)
            record = self.provenance[int(name.split(".")[1])]
            calls = getattr(module, "call_count", None)
            record["kv"] = {
                "call_count": calls,
                "requested_backend": "qw4_21_cuda" if requested else None,
                "actual_backend": backend,
                "fallback_state": backend != "qw4_21_cuda" if requested and backend else None,
                "stage": kwargs["stage"],
                "quant_scale_rounding_id": getattr(info, "kv_recipe_id", None),
                "scale_dtype": getattr(info, "scale_dtype", None),
                "block_size": getattr(info, "block_size", None),
                "scale_hash": getattr(info, "kv_fp4_scale_hash", None),
                "ste": getattr(info, "ste_mode", None),
            }
            if (
                info is None
                or not info.kv_fp4_enabled
                or info.ste_mode != "identity"
                or not info.kv_fp4_scale_hash
                or (requested and backend != "qw4_21_cuda")
                or (requested and (calls is None or calls != prior_calls[name] + 1))
            ):
                raise ValueError(f"{name}: unexpected K/V profile or backend")
            for side, x, y in zip(("k", "v"), args, output, strict=True):
                shape = (1, cfg.num_key_value_heads, n, cfg.head_dim)
                save(f"{name}.{side}_in", x, shape)
                save(f"{name}.{side}_out", y, shape)

        def decision(name, ids):
            if name in self.decisions:
                raise ValueError(f"{name}: duplicate decision")
            self.decisions[name] = ids.detach().to(device="cpu", dtype=torch.int32, copy=True)

        def selection(name, module, args, output):
            self.provenance[int(name.split(".")[1])]["indexer_weight_dtype"] = str(
                module.index_qk_proj.weight.dtype
            )
            width = cfg.indexer_budget + cfg.indexer_compress_ratio - 1
            if output.shape != (1, n, width) or output.dtype != torch.int32:
                raise ValueError(f"{name}: invalid QSA selection")
            valid = output >= 0
            positions = torch.arange(n, device=output.device)[None, :, None]
            if (output < -1).any() or (output > positions).any() or not valid.any(-1).all():
                raise ValueError(f"{name}: invalid causal QSA selection")
            # For short requests all causal positions must be present exactly once.
            count = positions.squeeze(-1) + 1
            ratio = cfg.indexer_compress_ratio
            expected = (count // ratio * ratio).clamp_max(cfg.indexer_budget) + count % ratio
            ordered = output.sort(-1).values
            if (
                not torch.equal(valid.sum(-1), expected)
                or ((ordered[..., 1:] == ordered[..., :-1]) & (ordered[..., 1:] >= 0)).any()
            ):
                raise ValueError(f"{name}: missing or duplicate QSA position")
            decision(name, output)

        def route(name, module, args):
            if len(args) != 3:
                raise ValueError(f"{name}: expected positional expert dispatch")
            hidden, ids, weights = args
            if (
                hidden.shape != (n, cfg.hidden_size)
                or ids.shape != (n, cfg.num_experts_per_tok)
                or weights.shape != ids.shape
                or ids.dtype not in (torch.int32, torch.int64)
                or (ids < 0).any()
                or (ids >= cfg.num_experts).any()
                or not weights.is_floating_point()
                or not torch.isfinite(weights).all()
                or (weights < 0).any()
                or (ids.sort(-1).values.diff(dim=-1) == 0).any()
            ):
                raise ValueError(f"{name}: invalid expert dispatch")
            decision(name, ids)

        with ExitStack() as hooks:

            def watch(module, name, arity=0):
                hooks.callback(module.register_forward_hook(partial(observe, name, arity)).remove)

            for i, layer in enumerate(text.layers):
                prefix = f"layers.{i}."
                attention = (
                    layer.linear_attn if LAYER_TYPES[i] == "linear_attention" else layer.self_attn
                )
                self.provenance.append(
                    {
                        "layer_id": i,
                        "layer_type": LAYER_TYPES[i],
                        "attention_module": type(attention).__qualname__,
                        "activation_dtypes": {},
                    }
                )
                if (layer.ple is not None) != (i + 1 in OFFICIAL_FINGERPRINT["ple_layer_ids"]):
                    raise ValueError(f"{prefix}unexpected PLE placement")
                if layer.ple is not None:
                    # The input to HC includes the PLE delta and residual addition.
                    hooks.callback(
                        layer.attn_hyper_connection.register_forward_pre_hook(
                            partial(residual, prefix + "ple")
                        ).remove
                    )
                watch(layer.attn_hyper_connection, prefix + "hc_attention", 3)
                if LAYER_TYPES[i] == "linear_attention":
                    watch(layer.linear_attn, prefix + "gdn")
                else:
                    attn = layer.self_attn
                    if not isinstance(getattr(attn, "kv_fp4_fake_quant", None), nn.Module):
                        raise ValueError(f"{prefix}missing QW4-07 K/V hook")
                    prior_calls[prefix + "qsa"] = getattr(attn.kv_fp4_fake_quant, "call_count", 0)
                    hooks.callback(
                        attn.indexer.register_forward_hook(
                            partial(selection, prefix + "selection")
                        ).remove
                    )
                    hooks.callback(
                        attn.kv_fp4_fake_quant.register_forward_hook(
                            partial(kv, prefix + "qsa"), with_kwargs=True
                        ).remove
                    )
                    watch(attn, prefix + "qsa", 2)
                watch(layer.mlp_hyper_connection, prefix + "hc_moe", 3)
                hooks.callback(
                    layer.mlp.experts.register_forward_pre_hook(
                        partial(route, prefix + "routes")
                    ).remove
                )
                watch(layer.mlp, prefix + "moe")
            output = text(input_ids=tokens[None], use_cache=False)
            logits = self.lm_head(output.last_hidden_state)
        if logits.shape != (1, n, cfg.vocab_size):
            raise ValueError("expected full LM head logits")
        if len(self.decisions) != self.depth + self.depth // 4:
            raise ValueError("missing expert dispatch or QSA selection")
        return logits[0], trace


def check_veomni_backward(golden, candidate, tokens, seed, *, exact=False, scratch_dir=None):
    """Score the same T-1 next tokens as QW4-29."""
    if tokens.ndim != 1 or tokens.numel() < 2 or seed.shape != tokens[:-1].shape:
        raise ValueError("expected T tokens and T-1 cotangents")
    if (golden.depth, golden.frozen_ple, golden.unused) != (
        candidate.depth,
        candidate.frozen_ple,
        candidate.unused,
    ):
        raise ValueError("different VeOmni inventories")
    for key in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
        name = "model.language_model.layers.1.ple.ple_embedding." + key
        a, b = golden.get_buffer(name), candidate.get_buffer(name)
        if a.dtype != torch.long or b.dtype != torch.long or not torch.equal(a.cpu(), b.cpu()):
            raise ValueError(f"{name}: incompatible PLE lookup metadata")

    # Check discrete choices before comparing gradients, including single-model replay.
    first = {}

    def compare_choices(module, args, output):
        if not first:
            first.update(module.decisions)
        else:
            if first.keys() != module.decisions.keys():
                raise ValueError("decision inventory differs")
            for name, ids in first.items():
                if not torch.equal(ids, module.decisions[name]):
                    raise ValueError(f"{name}: replay decisions differ")

    with ExitStack() as hooks:
        for model in {golden, candidate}:
            hooks.callback(model.register_forward_hook(compare_choices).remove)
        return check_backward_chain(
            golden,
            candidate,
            tokens,
            tokens[1:],
            seed,
            num_layers=golden.depth,
            frozen_ple=golden.frozen_ple,
            unused_parameters=golden.unused,
            exact=exact,
            scratch_dir=scratch_dir,
        )
