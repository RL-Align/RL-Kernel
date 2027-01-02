# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""NVIDIA Megatron-Lite ``ModelProtocol`` for Hy4.1-flash (RFC #1408 row 23, I1).

Exposes the exact module interface expected by
``megatron.lite.runtime.backends.mlite.runtime.MegatronLiteRuntime``:
- :class:`ImplConfig`
- :func:`build_model_config`
- :func:`build_model` -> :class:`megatron.lite.primitive.bundle.ModelBundle`
- :func:`load_hf_weights`, :func:`export_hf_weights`, :func:`save_hf_weights`
- :func:`unpack_forward_output`, :func:`vocab_size`
- ``MODULE_MAP``, ``EXPERT_CLASSIFIER``, ``PLACEMENT_FN``

Imports cleanly even on CPU-only hosts without ``megatron.lite`` installed (``build_model``
requires ``megatron.lite`` at call time).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from rl_engine.integrations.hy41_flash.mlite_checkpoint import EXPERT_CLASSIFIER, PLACEMENT_FN
from rl_engine.integrations.hy41_flash.mlite_checkpoint import (
    export_hf_weights as _export_hf_weights,
)
from rl_engine.integrations.hy41_flash.mlite_checkpoint import load_hf_weights as _load_hf_weights
from rl_engine.integrations.hy41_flash.mlite_checkpoint import save_hf_weights as _save_hf_weights
from rl_engine.integrations.hy41_flash.mlite_config import Hy41FlashConfig, Hy41ModelProtocolError
from rl_engine.integrations.hy41_flash.mlite_model import Hy41FlashModel, Hy41ProviderSlots

CONTRACT = "hy41-i1-mlite-protocol-v1"

MODULE_MAP = {
    "attn": lambda layer: layer.self_attn,
    "core_attn": lambda layer: layer.self_attn,
    "moe": lambda layer: layer.mlp,
    "attn_norm": lambda layer: layer.input_layernorm,
    "ffn_norm": lambda layer: layer.post_attention_layernorm,
    "engram": lambda layer: layer.engram_layer,
}


@dataclass(frozen=True)
class ImplConfig:
    """Typed protocol configuration consumed by ``MegatronLiteRuntime._build_impl_cfg``."""

    parallel: Any = None
    optimizer: str | None = "adamw"
    optimizer_config: Any = None
    hf_path: str = ""
    recompute: list[str] = field(default_factory=list)
    use_thd: bool = True
    attention_backend_override: str | None = None
    deterministic: bool = True
    provider_mode: str = "eager"
    lora_targets: tuple[str, ...] = ()
    lora_rank: int = 8
    lora_alpha: float = 16.0
    freeze_base_and_engram: bool = False
    dtype: str = "bfloat16"


def is_expert_param(name: str) -> bool:
    return EXPERT_CLASSIFIER(name)


def build_model_config(source: str | Path | dict[str, Any], **overrides: Any) -> Hy41FlashConfig:
    """Parse HF release or fixture config into validated :class:`Hy41FlashConfig`."""
    cfg = Hy41FlashConfig.from_hf(source)
    for key, value in overrides.items():
        if not hasattr(cfg, key):
            raise Hy41ModelProtocolError(f"Unknown Hy41FlashConfig override {key!r}")
        setattr(cfg, key, value)
    cfg.__post_init__()
    return cfg


def _seq_lens_list(seq_lens: Sequence[int] | torch.Tensor) -> list[int]:
    raw = seq_lens.tolist() if isinstance(seq_lens, torch.Tensor) else list(seq_lens)
    return [int(x) for x in raw]


def _roll_labels_per_sequence(
    tokens: torch.Tensor, seq_lens: Sequence[int] | torch.Tensor
) -> torch.Tensor:
    """Roll unrolled packed token IDs left by 1 per sequence (last position = -100)."""
    out = torch.full_like(tokens, -100)
    offset = 0
    for length in _seq_lens_list(seq_lens):
        if length > 1:
            out[offset : offset + length - 1] = tokens[offset + 1 : offset + length]
        offset += length
    return out


def _roll_mask_per_sequence(
    mask: torch.Tensor, seq_lens: Sequence[int] | torch.Tensor
) -> torch.Tensor:
    """Roll packed loss mask left by 1 per sequence (last position = 0)."""
    out = torch.zeros_like(mask)
    offset = 0
    for length in _seq_lens_list(seq_lens):
        if length > 1:
            out[offset : offset + length - 1] = mask[offset + 1 : offset + length]
        offset += length
    return out


def _should_roll_labels(labels: torch.Tensor, input_ids: torch.Tensor, batch: Any) -> bool:
    explicit = getattr(batch, "labels_shifted", None)
    if explicit is not None:
        return not bool(explicit)
    if labels.shape != input_ids.shape:
        return False
    if torch.equal(labels, input_ids):
        return True
    valid = labels != -100
    return bool(valid.any().item()) and torch.equal(labels[valid], input_ids[valid])


def _normalize_packed_position_ids(
    position_ids: torch.Tensor | None, seq_len: int
) -> torch.Tensor | None:
    if position_ids is None:
        return None
    if position_ids.ndim == 1:
        return position_ids.unsqueeze(0)
    if position_ids.ndim == 2 and position_ids.shape[0] == 3 and position_ids.shape[1] == seq_len:
        return position_ids.unsqueeze(1)
    return position_ids


def _forward_step(model: nn.Module, batch: Any) -> dict[str, Any]:
    """Megatron-Lite ``forward_step`` handling dense ``[B, S]`` and THD ``PackedBatch``."""
    from megatron.lite.runtime.contracts.loss import get_loss_context

    loss_ctx = get_loss_context()
    temperature = float(getattr(loss_ctx, "temperature", 1.0)) if loss_ctx is not None else 1.0
    calc_entropy = (
        bool(getattr(loss_ctx, "calculate_entropy", False)) if loss_ctx is not None else False
    )

    input_ids = batch.input_ids
    seq_lens = getattr(batch, "seq_lens", None)
    labels = getattr(batch, "labels", None)
    loss_mask = getattr(batch, "loss_mask", None)
    position_ids = getattr(batch, "position_ids", None)

    is_packed_1d = input_ids.ndim == 1
    is_packed_2d = input_ids.ndim == 2 and input_ids.shape[0] == 1 and seq_lens is not None
    if is_packed_1d or is_packed_2d:
        flat_ids = input_ids if is_packed_1d else input_ids.squeeze(0)
        seq_len = int(flat_ids.numel())
        if seq_lens is None:
            seq_lens = torch.tensor([seq_len], device=flat_ids.device, dtype=torch.int64)
        flat_labels = None
        if labels is not None:
            flat_labels = labels.reshape(-1) if labels.numel() == seq_len else labels
        flat_mask = None
        if loss_mask is not None:
            flat_mask = loss_mask.reshape(-1) if loss_mask.numel() == seq_len else loss_mask
        if flat_labels is not None and _should_roll_labels(flat_labels, flat_ids, batch):
            flat_labels = _roll_labels_per_sequence(flat_labels, seq_lens)
            if flat_mask is not None and flat_mask.ndim == 1 and flat_mask.numel() == seq_len:
                flat_mask = _roll_mask_per_sequence(flat_mask, seq_lens)
        position_ids = _normalize_packed_position_ids(position_ids, seq_len)
        return model(
            flat_ids.unsqueeze(0),
            position_ids=position_ids,
            labels=None if flat_labels is None else flat_labels.unsqueeze(0),
            loss_mask=None if flat_mask is None else flat_mask.unsqueeze(0),
            temperature=temperature,
            calculate_entropy=calc_entropy,
            seq_lens=seq_lens,
        )

    # Dense [B, S] batch: roll unshifted labels (including prompt-masked SFT labels).
    if labels is not None and _should_roll_labels(labels, input_ids, batch):
        rolled = torch.full_like(labels, -100)
        if labels.shape[1] > 1:
            rolled[:, :-1] = labels[:, 1:]
        labels = rolled
        if loss_mask is not None and loss_mask.shape == input_ids.shape:
            rolled_mask = torch.zeros_like(loss_mask)
            if loss_mask.shape[1] > 1:
                rolled_mask[:, :-1] = loss_mask[:, 1:]
            loss_mask = rolled_mask
    return model(
        input_ids,
        position_ids=position_ids,
        labels=labels,
        loss_mask=loss_mask,
        temperature=temperature,
        calculate_entropy=calc_entropy,
        seq_lens=None,
    )


def unpack_forward_output(model: nn.Module, batch: Any, output: torch.Tensor) -> torch.Tensor:
    """Reverse THD packing into a jagged nested tensor matching ``verl_mlite``."""
    del model
    flat = output.squeeze(0) if output.ndim >= 2 and output.shape[0] == 1 else output
    seq_lens = getattr(batch, "seq_lens", None)
    if seq_lens is not None and flat.ndim >= 1:
        lens = _seq_lens_list(seq_lens)
        if sum(lens) != int(flat.shape[0]):
            raise Hy41ModelProtocolError(
                f"unpack_forward_output sum(seq_lens)={sum(lens)} != output dim 0 ({flat.shape[0]})"
            )
        splits = list(torch.split(flat, lens, dim=0))
        return torch.nested.as_nested_tensor(splits, layout=torch.jagged)
    return output


def _validate_parallel(parallel: Any) -> None:
    if parallel is None:
        return
    tp = int(getattr(parallel, "tp", 1) or 1)
    etp = int(getattr(parallel, "etp", 1) or 1)
    pp = int(getattr(parallel, "pp", 1) or 1)
    ep = int(getattr(parallel, "ep", 1) or 1)
    cp = int(getattr(parallel, "cp", 1) or 1)
    vpp = int(getattr(parallel, "vpp", 1) or 1)
    if tp > 1 or etp > 1 or pp > 1 or ep > 1 or cp > 1 or vpp > 1:
        raise NotImplementedError(
            f"Hy4.1-flash I1 native protocol currently supports single-rank/DP parallel "
            f"(tp=etp=pp=ep=cp=vpp=1); got tp={tp}, etp={etp}, pp={pp}, ep={ep}, "
            f"cp={cp}, vpp={vpp}. WS2 EP/CP wiring follows in separate PRs."
        )


class _MegatronLiteAdamW:
    """Thin AdamW adapter satisfying MegatronLiteRuntime's 3-tuple ``step()`` contract."""

    def __init__(
        self,
        params: list[nn.Parameter],
        *,
        lr: float,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float,
        clip_grad: float = 0.0,
    ) -> None:
        self._inner = torch.optim.AdamW(
            params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
        )
        self._params = list(params)
        self._clip_grad = float(clip_grad)
        self.grad_sync_enabled = False

    @property
    def param_groups(self) -> list[dict[str, Any]]:
        return self._inner.param_groups

    @property
    def state(self) -> Any:
        return self._inner.state

    def zero_grad(self, set_to_none: bool = True) -> None:
        self._inner.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict[str, Any]:
        return self._inner.state_dict()

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._inner.load_state_dict(state_dict)

    def offload_state_to_cpu(self) -> None:
        for state in self._inner.state.values():
            for key, val in list(state.items()):
                if isinstance(val, torch.Tensor):
                    state[key] = val.to("cpu", non_blocking=False)

    def load_state_to_device(self) -> None:
        for param, state in self._inner.state.items():
            for key, val in list(state.items()):
                if key == "step":
                    continue
                if isinstance(val, torch.Tensor):
                    state[key] = val.to(param.device, non_blocking=False)

    def step(self) -> tuple[bool, float, int]:
        grads = [p.grad for p in self._params if p.grad is not None]
        if not grads:
            return True, 0.0, 0
        nonfinite = 0
        norms_sq: list[float] = []
        for g in grads:
            finite_mask = torch.isfinite(g)
            if not bool(finite_mask.all().item()):
                nonfinite += int((~finite_mask).sum().item())
            else:
                g_norm = float(torch.linalg.vector_norm(g.detach().to(torch.float64)).item())
                norms_sq.append(g_norm)
        if nonfinite > 0:
            return False, float("inf"), nonfinite
        grad_norm = float(math.hypot(*norms_sq)) if norms_sq else 0.0
        if not math.isfinite(grad_norm):
            return False, float("inf"), 1
        if self._clip_grad > 0.0:
            torch.nn.utils.clip_grad_norm_(self._params, self._clip_grad)
        self._inner.step()
        return True, grad_norm, 0


def _build_optimizer(
    chunks: list[nn.Module], impl_cfg: ImplConfig
) -> tuple[_MegatronLiteAdamW | None, str]:
    opt_name = impl_cfg.optimizer
    if opt_name is None or opt_name == "none":
        return None, "none"
    if isinstance(opt_name, str) and opt_name.lower() in ("adam", "adamw", "dist_opt"):
        params = [p for c in chunks for p in c.parameters() if p.requires_grad]
        if not params:
            return None, "none"
        opt_cfg = impl_cfg.optimizer_config
        raw_lr = getattr(opt_cfg, "lr", None) if opt_cfg is not None else None
        raw_wd = getattr(opt_cfg, "weight_decay", None) if opt_cfg is not None else None
        raw_b1 = getattr(opt_cfg, "adam_beta1", None) if opt_cfg is not None else None
        raw_b2 = getattr(opt_cfg, "adam_beta2", None) if opt_cfg is not None else None
        raw_eps = getattr(opt_cfg, "adam_eps", None) if opt_cfg is not None else None
        raw_clip = getattr(opt_cfg, "clip_grad", None) if opt_cfg is not None else None
        lr = 1e-4 if raw_lr is None else float(raw_lr)
        wd = 0.0 if raw_wd is None else float(raw_wd)
        b1 = 0.9 if raw_b1 is None else float(raw_b1)
        b2 = 0.999 if raw_b2 is None else float(raw_b2)
        eps_val = 1e-8 if raw_eps is None else float(raw_eps)
        clip_grad = 0.0 if raw_clip is None else float(raw_clip)
        return (
            _MegatronLiteAdamW(
                params,
                lr=lr,
                betas=(b1, b2),
                eps=eps_val,
                weight_decay=wd,
                clip_grad=clip_grad,
            ),
            "adamw",
        )
    raise Hy41ModelProtocolError(f"Unsupported Hy4.1-flash lite optimizer: {opt_name!r}")


def _parse_recompute_enabled(spec: Any) -> bool:
    if spec is None:
        return False
    if isinstance(spec, str):
        return spec.strip().lower() not in ("", "none", "false", "0")
    if isinstance(spec, Sequence):
        items = [str(x).strip().lower() for x in spec if str(x).strip()]
        return bool(items) and any(x not in ("none", "false", "0") for x in items)
    return bool(spec)


def _make_dp_finalize_grads(chunks: list[nn.Module], dp_group: Any, dp_size: int):
    def _finalize_grads() -> None:
        if dp_size <= 1 or not (dist.is_available() and dist.is_initialized()):
            return
        for chunk in chunks:
            for p in chunk.parameters():
                if p.requires_grad and p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, group=dp_group)

    return _finalize_grads


def build_model(model_cfg: Hy41FlashConfig, *, impl_cfg: ImplConfig) -> Any:
    """Construct a real Megatron-Lite :class:`ModelBundle` for Hy4.1-flash."""
    from megatron.lite.primitive.bundle import ModelBundle
    from megatron.lite.primitive.parallel import init_parallel
    from megatron.lite.runtime.contracts import ParallelConfig

    if impl_cfg.dtype not in ("bfloat16", "float32"):
        raise Hy41ModelProtocolError(
            f"Unsupported ImplConfig.dtype={impl_cfg.dtype!r}; expected 'bfloat16' or 'float32'"
        )

    parallel = impl_cfg.parallel if impl_cfg.parallel is not None else ParallelConfig()
    _validate_parallel(parallel)
    ps = init_parallel(parallel)

    providers = Hy41ProviderSlots(mode=impl_cfg.provider_mode)
    recompute_enabled = _parse_recompute_enabled(impl_cfg.recompute)
    model = Hy41FlashModel(
        model_cfg,
        providers=providers,
        deterministic=bool(impl_cfg.deterministic),
        recompute_layers=recompute_enabled,
    )
    target_dtype = torch.bfloat16 if impl_cfg.dtype == "bfloat16" else torch.float32
    model = model.to(dtype=target_dtype)
    # Keep mandatory FP32 buffers/params in FP32 after module-wide dtype conversion.
    with torch.no_grad():
        model.model.hc_head.to(torch.float32)
        for layer in model.model.layers:
            layer.hc_attn_layer.to(torch.float32)
            layer.hc_mlp_layer.to(torch.float32)
            layer.self_attn.learnable_sink_param.data = (
                layer.self_attn.learnable_sink_param.data.float()
            )
            if layer.self_attn.compressed_indexer is not None:
                ci = layer.self_attn.compressed_indexer
                ci.key_value_projection.to(torch.float32)
                ci.key_gate_projection.to(torch.float32)
                ci.key_norm.to(torch.float32)
                ci.intra_group_ape.data = ci.intra_group_ape.data.float()
            if hasattr(layer.mlp, "gate"):
                layer.mlp.gate.to(torch.float32)
            if layer.engram_layer is not None:
                layer.engram_layer.lookup_table.data = layer.engram_layer.lookup_table.data.to(
                    torch.int32
                )

    if torch.cuda.is_available():
        model = model.cuda()

    if impl_cfg.lora_targets:
        model.attach_unmerged_lora(
            impl_cfg.lora_targets,
            rank=impl_cfg.lora_rank,
            alpha=impl_cfg.lora_alpha,
            dtype=torch.float32,
        )
    if impl_cfg.freeze_base_and_engram:
        model.freeze_base_and_engram()

    chunks: list[nn.Module] = [model]
    optimizer, opt_backend = _build_optimizer(chunks, impl_cfg)
    dp_group = getattr(ps, "dp_group", None)
    dp_size = int(getattr(ps, "dp_size", 1) or 1)
    if dp_size <= 1 and dp_group is not None and dist.is_available() and dist.is_initialized():
        dp_size = dist.get_world_size(dp_group)
    finalize_grads = _make_dp_finalize_grads(chunks, dp_group, dp_size) if dp_size > 1 else None

    return ModelBundle(
        chunks=chunks,
        parallel_state=ps,
        optimizer=optimizer,
        finalize_grads=finalize_grads,
        forward_step=_forward_step,
        extras={
            "model_cfg": model_cfg,
            "optimizer_backend": opt_backend,
            "provider_mode": providers.mode,
            "deterministic": bool(impl_cfg.deterministic),
        },
    )


def load_hf_weights(
    chunk: nn.Module,
    hf_path: str,
    model_cfg: Hy41FlashConfig,
    ps: Any = None,
) -> None:
    if not hf_path:
        return
    _load_hf_weights(chunk, hf_path, model_cfg, ps)


def export_hf_weights(
    chunks: list[nn.Module],
    model_cfg: Hy41FlashConfig,
    ps: Any = None,
    **kwargs: Any,
):
    yield from _export_hf_weights(chunks, model_cfg, ps, **kwargs)


def save_hf_weights(
    chunks: list[nn.Module],
    path: str,
    model_cfg: Hy41FlashConfig,
    ps: Any = None,
    **kwargs: Any,
) -> None:
    _save_hf_weights(chunks, path, model_cfg, ps, **kwargs)


def vocab_size(model_cfg: Hy41FlashConfig) -> int:
    return int(model_cfg.vocab_size)


__all__ = [
    "CONTRACT",
    "EXPERT_CLASSIFIER",
    "MODULE_MAP",
    "PLACEMENT_FN",
    "ImplConfig",
    "build_model",
    "build_model_config",
    "export_hf_weights",
    "is_expert_param",
    "load_hf_weights",
    "save_hf_weights",
    "unpack_forward_output",
    "vocab_size",
]
