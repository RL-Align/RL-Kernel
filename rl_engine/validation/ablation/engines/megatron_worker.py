# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Subprocess worker executing real Megatron-Core forward + logp scoring."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import math
import os
import socket
import sys
import types
from types import SimpleNamespace
from typing import Any, Optional, Sequence

import torch
import torch.nn.functional as F

from rl_engine.validation.ablation.dumper import verify_checkpoint_weights
from rl_engine.validation.ablation.engines.worker_io import (
    build_base_worker_parser,
    extract_sequence_slices,
    load_worker_inputs,
    observe_worker_environment,
    parse_score_dtype,
    persist_integration_readback,
    reverify_checkpoint_weights,
    save_worker_output,
    validate_worker_batch_contract,
)
from rl_engine.validation.ablation.fixed_input import FixedInputManifest, VocabContract

__all__ = [
    "main",
    "maybe_install_linear_ce_compat",
    "maybe_isolate_flash_attn_cute",
    "resolve_make_vocab_size_divisible_by",
    "resolve_output_projection",
    "score_megatron_native_logits",
    "validate_megatron_request",
]


def _build_parser() -> argparse.ArgumentParser:
    parser = build_base_worker_parser("Run Megatron training scoring for one fixed-input case.")
    parser.add_argument("--dtype", default="bfloat16", help="Megatron model dtype")
    parser.add_argument("--make-vocab-size-divisible-by", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser


def maybe_isolate_flash_attn_cute(attention_impl: str) -> bool:
    """Isolate broken flash_attn.cute import only when attention is native."""

    if attention_impl != "native":
        return False
    if "flash_attn.cute" in sys.modules:
        return False
    try:
        importlib.import_module("flash_attn.cute")
        return False
    except AttributeError:
        stub = types.ModuleType("flash_attn.cute")
        setattr(stub, "flash_attn_varlen_func", None)
        sys.modules["flash_attn.cute"] = stub
        return True


def maybe_install_linear_ce_compat() -> bool:
    """Provide a minimal LinearCrossEntropyModule shim only when the module is absent."""

    if "megatron.core.transformer.linear_cross_entropy" in sys.modules:
        return False
    try:
        importlib.import_module("megatron.core.transformer.linear_cross_entropy")
        return False
    except ModuleNotFoundError:
        module = types.ModuleType("megatron.core.transformer.linear_cross_entropy")

        class LinearCrossEntropyModule:
            def forward(self, *args: Any, **kwargs: Any) -> Any:
                raise NotImplementedError(
                    "megatron.core.transformer.linear_cross_entropy is unavailable"
                )

        setattr(module, "LinearCrossEntropyModule", LinearCrossEntropyModule)
        sys.modules["megatron.core.transformer.linear_cross_entropy"] = module
        return True


def validate_megatron_request(manifest: FixedInputManifest) -> str:
    """Validate Megatron parallel layout, vocab contract, and checkpoint path."""

    if int(manifest.parallel.cp) > 1:
        raise ValueError(
            "Megatron ablation worker does not support context parallelism "
            f"(cp={manifest.parallel.cp})"
        )
    if bool(manifest.parallel.sequence_parallel):
        raise ValueError("Megatron ablation worker does not support sequence_parallel=True")

    tp_size = manifest.parallel.tp_size
    if tp_size > 1:
        raise ValueError(
            "Megatron ablation worker requires tp_size == 1: Megatron pads the embedding "
            "to make_vocab_size_divisible_by * tp_size per TP rank, and the harness cannot "
            "yet align that per-rank boundary with vocab_contract "
            f"(got tp_size={tp_size}); see 'Known harness boundaries' in "
            "docs/validation/fixed-input-ablation.md"
        )
    vocab_contract = manifest.model.vocab_contract
    if vocab_contract is not None and vocab_contract.padded_vocab_size % tp_size != 0:
        raise ValueError(
            f"vocab_contract.padded_vocab_size ({vocab_contract.padded_vocab_size}) "
            f"must be divisible by tp_size ({tp_size})"
        )
    model_path = manifest.model.checkpoint_path
    if not model_path:
        raise ValueError("MegatronTrainingScorer requires manifest.model.checkpoint_path")
    return model_path


def resolve_make_vocab_size_divisible_by(
    vocab_contract: Optional[VocabContract],
    *,
    requested_divisible_by: int,
) -> int:
    """Resolve mbridge make_vocab_size_divisible_by so padded vocab matches vocab_contract."""

    base = max(1, int(requested_divisible_by))
    if vocab_contract is None:
        return base
    real = vocab_contract.real_vocab_size
    padded = vocab_contract.padded_vocab_size
    if math.ceil(real / base) * base == padded:
        return base

    candidate = base
    while candidate <= padded:
        if padded % candidate == 0 and math.ceil(real / candidate) * candidate == padded:
            return candidate
        candidate += base
    if math.ceil(real / padded) * padded == padded:
        return padded
    raise ValueError(
        f"cannot align mbridge make_vocab_size_divisible_by to vocab_contract "
        f"(real={real}, padded={padded})"
    )


def _init_distributed(tp_size: int, cp_size: int, seed: int) -> None:
    if not torch.distributed.is_initialized():
        if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(local_rank)
            torch.distributed.init_process_group(backend="nccl")
        else:
            torch.cuda.set_device(0)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.bind(("127.0.0.1", 0))
                free_port = sock.getsockname()[1]
            torch.distributed.init_process_group(
                backend="nccl",
                init_method=f"tcp://127.0.0.1:{free_port}",
                rank=0,
                world_size=1,
            )

    from megatron.core import parallel_state as mpu
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    if not mpu.model_parallel_is_initialized():
        mpu.initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            pipeline_model_parallel_size=1,
            context_parallel_size=cp_size,
        )
    model_parallel_cuda_manual_seed(seed)


def _attach_norm_dtype_hooks(model: torch.nn.Module, target_dtype: torch.dtype) -> None:
    norm_types: list[type[torch.nn.Module]] = [torch.nn.LayerNorm]
    rms_norm_cls = getattr(torch.nn, "RMSNorm", None)
    if isinstance(rms_norm_cls, type):
        norm_types.append(rms_norm_cls)
    norm_tuple = tuple(norm_types)

    def _cast_output(_module: Any, _inputs: Any, output: Any) -> Any:
        if isinstance(output, torch.Tensor) and output.dtype != target_dtype:
            return output.to(dtype=target_dtype)
        return output

    for mod in model.modules():
        if isinstance(mod, norm_tuple):
            mod.register_forward_hook(_cast_output)


def _build_mbridge_model(
    model_path: str,
    *,
    model_dtype: torch.dtype,
    trust_remote_code: bool,
    make_vocab_size_divisible_by: int,
    sequence_parallel: bool,
) -> tuple[Any, Any, bool]:
    from mbridge import AutoBridge

    has_te = importlib.util.find_spec("transformer_engine") is not None
    bridge = AutoBridge.from_pretrained(
        model_path,
        trust_remote_code=trust_remote_code,
        dtype=model_dtype,
        make_vocab_size_divisible_by=make_vocab_size_divisible_by,
    )
    bridge.set_extra_args(sequence_parallel=sequence_parallel)

    if not has_te:
        from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_local_spec

        other_mapping = dict(getattr(bridge, "_OTHER_MAPPING", {}))
        other_mapping["input_layernorm.weight"] = [
            "model.layers.{layer_number}.input_layernorm.weight"
        ]
        bridge._OTHER_MAPPING = other_mapping

        mlp_mapping = dict(getattr(bridge, "_MLP_MAPPING", {}))
        mlp_mapping["pre_mlp_layernorm.weight"] = [
            "model.layers.{layer_number}.post_attention_layernorm.weight"
        ]
        bridge._MLP_MAPPING = mlp_mapping

        def _local_spec(vp_stage: Optional[int] = None) -> Any:
            del vp_stage
            return get_gpt_layer_local_spec(
                num_experts=bridge.config.num_moe_experts,
                moe_grouped_gemm=False,
                qk_layernorm=getattr(bridge.config, "qk_layernorm", True),
                normalization=getattr(bridge.config, "normalization", "RMSNorm"),
            )

        bridge._get_transformer_layer_spec = _local_spec

    models = bridge.get_model(
        weight_path=model_path,
        wrap_with_ddp=False,
        fp16=(model_dtype is torch.float16),
        bf16=(model_dtype is torch.bfloat16),
    )
    m_gpt = models[0].module if hasattr(models[0], "module") else models[0]
    m_gpt.eval()
    if not has_te:
        _attach_norm_dtype_hooks(m_gpt, model_dtype)
    return bridge, m_gpt, has_te


def resolve_output_projection(m_gpt: Any) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Resolve the LM head weight and optional bias for tied or untied Megatron models."""

    output_layer = getattr(m_gpt, "output_layer", None)
    weight = getattr(output_layer, "weight", None)
    if weight is None:
        weight = m_gpt.shared_embedding_or_output_weight()
    if weight is None:
        raise RuntimeError("Megatron model did not expose output projection weights")
    bias = getattr(output_layer, "bias", None)
    return weight, bias


def score_megatron_native_logits(request: Any) -> SimpleNamespace:
    """Compute exact selected-token logp from real GPTModel logits sliced to real_vocab_size."""

    local_logits = getattr(request, "logits", None)
    if not isinstance(local_logits, torch.Tensor) or local_logits.ndim != 2:
        raise RuntimeError("Megatron native logp requires 2-D [tokens, vocab_local] logits")
    tp_group = request.tensor_parallel_group
    tp_world = int(request.metadata.get("tp_world_size", 1))
    temperature = float(request.temperature)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and positive, got {temperature}")

    if tp_world > 1 and tp_group is not None:
        gathered = [torch.empty_like(local_logits) for _ in range(tp_world)]
        torch.distributed.all_gather(gathered, local_logits.contiguous(), group=tp_group)
        full_logits = torch.cat(gathered, dim=-1)
    else:
        full_logits = local_logits

    real_vocab_size = int(request.metadata.get("real_vocab_size", full_logits.size(-1)))
    if not 0 < real_vocab_size <= full_logits.size(-1):
        raise ValueError(
            f"real_vocab_size ({real_vocab_size}) is out of range for full logits width "
            f"({full_logits.size(-1)})"
        )
    trimmed_logits = full_logits[..., :real_vocab_size].float()
    if temperature != 1.0:
        trimmed_logits = trimmed_logits / temperature
    log_probs = F.log_softmax(trimmed_logits, dim=-1)
    selected = log_probs.gather(-1, request.target_ids.reshape(-1, 1).to(torch.long)).squeeze(-1)
    return SimpleNamespace(logp=selected, backend_id="megatron.production.logp")


def _unexpected_native_logp(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("unexpected native fallback during strict RL-Kernel Megatron logp execution")


def _verify_loaded_megatron_vocab(
    bridge: Any,
    m_gpt: Any,
    manifest: FixedInputManifest,
    *,
    tp_size: int,
    logp_impl: str,
) -> tuple[int, int, dict[str, Any]]:
    lm_weight, _lm_bias = resolve_output_projection(m_gpt)
    local_vocab_size = int(lm_weight.size(0))
    actual_padded_vocab = local_vocab_size * tp_size
    vocab_contract = manifest.model.vocab_contract
    hf_vocab = getattr(getattr(bridge, "hf_config", None), "vocab_size", None)
    resolved_real_vocab = (
        vocab_contract.real_vocab_size
        if vocab_contract is not None
        else int(hf_vocab or actual_padded_vocab)
    )
    if vocab_contract is not None:
        if hf_vocab is not None and int(hf_vocab) != vocab_contract.real_vocab_size:
            raise ValueError(
                f"Megatron loaded hf_vocab_size ({hf_vocab}) != manifest real_vocab_size "
                f"({vocab_contract.real_vocab_size})"
            )
        if actual_padded_vocab < vocab_contract.real_vocab_size:
            raise ValueError(
                f"Megatron loaded output_layer rows ({actual_padded_vocab}) < real_vocab_size "
                f"({vocab_contract.real_vocab_size})"
            )
        if actual_padded_vocab != vocab_contract.padded_vocab_size:
            raise ValueError(
                f"Megatron loaded output_layer rows ({actual_padded_vocab}) != manifest "
                f"padded_vocab_size ({vocab_contract.padded_vocab_size}) for logp={logp_impl}"
            )
    elif actual_padded_vocab < resolved_real_vocab:
        raise ValueError(
            f"Megatron loaded output_layer rows ({actual_padded_vocab}) < real_vocab_size "
            f"({resolved_real_vocab})"
        )

    return (
        resolved_real_vocab,
        actual_padded_vocab,
        {
            "tp_size": tp_size,
            "local_vocab_size": local_vocab_size,
            "actual_padded_vocab": actual_padded_vocab,
            "real_vocab_size": resolved_real_vocab,
            "hf_vocab_size": None if hf_vocab is None else int(hf_vocab),
        },
    )


def _resolve_model_device(m_gpt: Any) -> torch.device:
    params = getattr(m_gpt, "parameters", None)
    if callable(params):
        first = next(iter(params()), None)
        if isinstance(first, torch.Tensor):
            return first.device
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _score_megatron(
    m_gpt: Any,
    integration: Any,
    *,
    tensors: dict[str, torch.Tensor],
    real_vocab_size: int,
    padded_vocab_size: int,
    temperature: float,
    score_dtype: torch.dtype,
    logp_impl: str,
    linear_ce_compat: bool = False,
) -> tuple[torch.Tensor, str]:
    from megatron.core import parallel_state as mpu

    device = _resolve_model_device(m_gpt)
    input_ids = tensors["input_ids"].to(device=device, dtype=torch.long)
    batch_size, seq_len = input_ids.shape
    if "position_ids" in tensors:
        position_ids = tensors["position_ids"].to(device=device, dtype=torch.long)
    else:
        position_ids = (
            torch.arange(seq_len, device=device, dtype=torch.long)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )
    valid_mask = tensors["attention_mask"].to(device=device, dtype=torch.bool)
    active_mask = tensors["active_mask"].to(device=device, dtype=torch.bool)
    target_ids = tensors["selected_token_ids"].to(device=device, dtype=torch.long)
    flat_targets = target_ids[valid_mask]

    tp_group = mpu.get_tensor_model_parallel_group()
    tp_rank = int(mpu.get_tensor_model_parallel_rank())
    tp_size = int(mpu.get_tensor_model_parallel_world_size())
    cp_rank = int(mpu.get_context_parallel_rank())
    cp_size = int(mpu.get_context_parallel_world_size())
    lm_weight, lm_bias = resolve_output_projection(m_gpt)
    local_vocab_size = int(lm_weight.size(0))

    if logp_impl == "rl_kernel":
        from rl_engine.integrations.engines.train.megatron.runtime import (
            G4,
            G5,
            strict_tp_lm_head_logits,
        )

        wire_lm_head_readback = (
            linear_ce_compat
            and integration.plan.uses_group_routing
            and integration.plan.group_enabled(G4)
        )
        captured: dict[str, torch.Tensor] = {}
        routed_logits: dict[str, torch.Tensor] = {}

        def _capture_hidden(_module: Any, hook_args: tuple[Any, ...]) -> None:
            captured["hidden"] = hook_args[0].detach()

        hook_handle = m_gpt.output_layer.register_forward_pre_hook(_capture_hidden)
        output_layer = getattr(m_gpt, "output_layer", None)
        original_output_forward = getattr(output_layer, "forward", None)
        if output_layer is None or not callable(original_output_forward):
            hook_handle.remove()
            raise RuntimeError("Megatron model did not expose output_layer.forward")

        def strict_output_forward(
            input_: torch.Tensor,
            weight: Optional[torch.Tensor] = None,
            runtime_gather_output: Optional[bool] = None,
            *args: Any,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
            if args or kwargs:
                raise RuntimeError("strict LM-head wrapper does not accept extra forward arguments")
            if weight is None:
                if getattr(output_layer, "weight", None) is not lm_weight:
                    raise RuntimeError("strict LM-head wrapper requires the resolved output weight")
            elif not isinstance(weight, torch.Tensor) or weight is not lm_weight:
                raise RuntimeError("strict LM-head wrapper requires the resolved output weight")
            if runtime_gather_output is not None and not isinstance(runtime_gather_output, bool):
                raise RuntimeError("strict LM-head wrapper requires a boolean gather override")
            gather_output = (
                bool(getattr(output_layer, "gather_output", False))
                if runtime_gather_output is None
                else runtime_gather_output
            )
            if gather_output:
                raise RuntimeError("strict LM-head wrapper does not support gathered output")
            if bool(getattr(output_layer, "sequence_parallel", False)):
                raise RuntimeError("strict LM-head wrapper does not support sequence parallel")
            if bool(getattr(output_layer, "skip_bias_add", False)):
                raise RuntimeError("strict LM-head wrapper does not support skip bias add")
            if input_.ndim != 3:
                raise RuntimeError(
                    f"strict LM-head wrapper expects [S, B, H], got {tuple(input_.shape)}"
                )
            hidden_bsh = input_.transpose(0, 1).contiguous()
            deterministic_collectives = bool(integration.plan.group_enabled(G5))
            model_logits_bsv = strict_tp_lm_head_logits(
                hidden_bsh,
                lm_weight,
                lm_bias,
                tp_group,
                deterministic_collectives=deterministic_collectives,
            )
            routed_logits["model_logits"] = model_logits_bsv
            return model_logits_bsv.transpose(0, 1).contiguous(), None

        try:
            if wire_lm_head_readback:

                def wrapped_output_forward(input_: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                    def native_output_layer() -> Any:
                        return original_output_forward(input_, *args, **kwargs)

                    def aligned_output_layer() -> Any:
                        return strict_output_forward(input_, *args, **kwargs)

                    return integration.execute_group(
                        G4,
                        "lm_head",
                        aligned_output_layer,
                        native_output_layer,
                        backend="rlkernel.det_gemm.lm_head.v1",
                    )

                output_layer.forward = wrapped_output_forward
            with torch.no_grad():
                _ = m_gpt(input_ids=input_ids, position_ids=position_ids, attention_mask=None)
        finally:
            if wire_lm_head_readback:
                output_layer.forward = original_output_forward
            hook_handle.remove()

        hidden_sbh = captured.get("hidden")
        if hidden_sbh is None:
            raise RuntimeError("Megatron forward did not invoke output_layer")
        hidden_bsh = hidden_sbh.transpose(0, 1).contiguous()
        flat_hidden = hidden_bsh[valid_mask]

        model_logits = routed_logits.get("model_logits")
        if wire_lm_head_readback:
            if model_logits is None:
                raise RuntimeError("strict LM-head wrapper did not produce local logits")
            local_logits = model_logits[valid_mask]
        else:
            local_logits = None

        request = SimpleNamespace(
            target_ids=flat_targets,
            temperature=temperature,
            token_layout=SimpleNamespace(
                world_size=cp_size,
                rank=cp_rank,
                layout="single" if cp_size == 1 else "packed",
            ),
            tensor_parallel_group=tp_group,
            metadata={"tp_world_size": tp_size, "tp_rank": tp_rank},
            context=SimpleNamespace(
                hidden=flat_hidden,
                projection=SimpleNamespace(weight=lm_weight, bias=lm_bias),
                vocab_partition=SimpleNamespace(
                    local_start=tp_rank * local_vocab_size,
                    local_size=local_vocab_size,
                    real_size=real_vocab_size,
                    padded_size=padded_vocab_size,
                ),
                reuse_local_logits=wire_lm_head_readback,
                local_logits=local_logits,
            ),
            with_entropy=False,
            log_prob_keep_mask=None,
            logits=local_logits,
        )
        result = integration.execute("logp", _unexpected_native_logp, request)
    else:
        with torch.no_grad():
            model_logits = m_gpt(
                input_ids=input_ids, position_ids=position_ids, attention_mask=None
            )
        if isinstance(model_logits, tuple):
            model_logits = model_logits[0]
        if not isinstance(model_logits, torch.Tensor) or model_logits.ndim != 3:
            raise RuntimeError(
                f"Megatron forward must return 3-D [B, S, V_local] logits, got {type(model_logits)}"
            )
        if model_logits.shape[:2] != (batch_size, seq_len):
            raise RuntimeError(
                f"Megatron logits batch/seq shape {tuple(model_logits.shape[:2])} != "
                f"{(batch_size, seq_len)}"
            )
        local_logits = model_logits[valid_mask]
        request = SimpleNamespace(
            target_ids=flat_targets,
            temperature=temperature,
            token_layout=SimpleNamespace(
                world_size=cp_size,
                rank=cp_rank,
                layout="single" if cp_size == 1 else "packed",
            ),
            tensor_parallel_group=tp_group,
            metadata={
                "tp_world_size": tp_size,
                "tp_rank": tp_rank,
                "real_vocab_size": real_vocab_size,
                "padded_vocab_size": padded_vocab_size,
            },
            context=None,
            with_entropy=False,
            log_prob_keep_mask=None,
            logits=local_logits,
        )
        result = integration.execute("logp", score_megatron_native_logits, request)

    flat_logp = getattr(result, "logp", getattr(result, "logprobs", result)).reshape(-1)
    selected_logprobs = torch.zeros((batch_size, seq_len), dtype=score_dtype, device="cpu")
    selected_logprobs[valid_mask.cpu()] = flat_logp.detach().to(dtype=score_dtype, device="cpu")
    selected_logprobs.masked_fill_(~active_mask.cpu(), 0.0)
    backend_id = str(getattr(result, "backend_id", "megatron.production.logp"))
    return selected_logprobs, backend_id


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    inputs = load_worker_inputs(args.request, batch_path=args.batch, output_path=args.output)
    validate_worker_batch_contract(
        inputs.batch,
        require_contiguous_zero_positions=False,
        require_causal_shift=False,
    )
    manifest = inputs.manifest
    selection = inputs.selection
    batch = inputs.batch
    tensors = batch.to_tensor_dict()
    extract_sequence_slices(tensors)

    model_path = validate_megatron_request(manifest)
    pre_verification = verify_checkpoint_weights(manifest)

    model_dtype = parse_score_dtype(args.dtype)
    score_dtype = parse_score_dtype(manifest.probability.score_dtype)
    summary_selection = selection.summary_unit_selection()
    attention_impl = summary_selection.implementation_for("attention")
    logp_impl = summary_selection.implementation_for("logp")

    divisible_by = resolve_make_vocab_size_divisible_by(
        manifest.model.vocab_contract,
        requested_divisible_by=args.make_vocab_size_divisible_by,
    )

    isolated_fa_cute = maybe_isolate_flash_attn_cute(attention_impl)
    linear_ce_compat = maybe_install_linear_ce_compat()

    _init_distributed(manifest.parallel.tp, manifest.parallel.cp, args.seed)
    try:
        from rl_engine.integrations.engines.train.megatron.runtime import (
            install_megatron_integration,
        )
        from rl_engine.runtime.plan import integration_plan_from_environment

        plan = integration_plan_from_environment()
        integration = install_megatron_integration(plan)

        bridge, m_gpt, has_te = _build_mbridge_model(
            model_path,
            model_dtype=model_dtype,
            trust_remote_code=args.trust_remote_code,
            make_vocab_size_divisible_by=divisible_by,
            sequence_parallel=manifest.parallel.sequence_parallel,
        )
        checkpoint_verification = reverify_checkpoint_weights(manifest, pre_verification)
        resolved_real_vocab, actual_padded_vocab, vocab_verification = (
            _verify_loaded_megatron_vocab(
                bridge,
                m_gpt,
                manifest,
                tp_size=manifest.parallel.tp_size,
                logp_impl=logp_impl,
            )
        )

        selected_logprobs, logp_backend = _score_megatron(
            m_gpt,
            integration,
            tensors=tensors,
            real_vocab_size=resolved_real_vocab,
            padded_vocab_size=actual_padded_vocab,
            temperature=float(manifest.probability.temperature),
            score_dtype=score_dtype,
            logp_impl=logp_impl,
            linear_ce_compat=linear_ce_compat,
        )
        persist_integration_readback(integration)

        if torch.distributed.get_rank() == 0:
            metadata = {
                "device": "cuda",
                "backend": "megatron",
                "model_path": model_path,
                "dtype": args.dtype,
                "make_vocab_size_divisible_by": divisible_by,
                "has_transformer_engine": has_te,
                "isolated_flash_attn_cute": isolated_fa_cute,
                "linear_ce_compat": linear_ce_compat,
                "logp_backend": logp_backend,
                "checkpoint_verification": checkpoint_verification,
                "vocab_verification": vocab_verification,
                "observed_selection": observe_worker_environment(os.environ),
                "temperature": float(manifest.probability.temperature),
                "num_samples": int(batch.input_ids.shape[0]),
                "seq_len": int(batch.input_ids.shape[1]),
            }
            save_worker_output(
                inputs.output_path,
                selected_logprobs=selected_logprobs,
                active_mask=batch.active_mask,
                metadata=metadata,
            )
    finally:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
