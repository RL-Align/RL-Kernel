# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Subprocess worker executing real vLLM rollout prompt-logprob scoring."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import math
import os
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Iterator, Mapping, Optional, Sequence

import torch

from rl_engine.validation.ablation.dumper import verify_checkpoint_weights
from rl_engine.validation.ablation.engines.worker_io import (
    SequenceSlice,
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
from rl_engine.validation.ablation.fixed_input import FixedInputManifest
from rl_engine.validation.ablation.selection import GroupSelection

__all__ = [
    "build_causal_tokens_prompts",
    "extract_prompt_logprobs_tensor",
    "install_prompt_logprobs_hook",
    "main",
    "validate_vllm_request",
    "verify_vllm_loaded_vocab",
]


def _build_parser() -> argparse.ArgumentParser:
    parser = build_base_worker_parser("Run vLLM rollout scoring for one fixed-input case.")
    parser.add_argument("--dtype", default="bfloat16", help="vLLM model dtype")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.7)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument(
        "--enforce-eager",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--enable-prefix-caching",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser


def validate_vllm_request(
    manifest: FixedInputManifest,
    *,
    selection: Optional[GroupSelection] = None,
    slices: Optional[Sequence[SequenceSlice]] = None,
    max_model_len: Optional[int] = None,
) -> str:
    """Validate vLLM-specific parallel, temperature, vocab, and length constraints."""

    if int(manifest.parallel.cp) > 1:
        raise ValueError(
            f"vLLM ablation worker does not support context parallelism (cp={manifest.parallel.cp})"
        )
    if bool(manifest.parallel.sequence_parallel):
        raise ValueError("vLLM ablation worker does not support sequence_parallel=True")

    temperature = float(manifest.probability.temperature)
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and positive, got {temperature}")

    tp_size = manifest.parallel.tp_size
    if tp_size > 1:
        raise ValueError(
            "vLLM ablation worker requires tp_size == 1: the prompt-logprobs hook is a "
            "driver-process-only patch, so tensor-parallel vLLM worker processes would "
            f"bypass it (got tp_size={tp_size}); see 'Known harness boundaries' in "
            "docs/validation/fixed-input-ablation.md"
        )
    vocab_contract = manifest.model.vocab_contract
    if vocab_contract is not None and vocab_contract.padded_vocab_size % tp_size != 0:
        raise ValueError(
            f"vocab_contract.padded_vocab_size ({vocab_contract.padded_vocab_size}) "
            f"must be divisible by tp_size ({tp_size})"
        )
    if (
        selection is not None
        and selection.summary_unit_selection().implementation_for("logp") == "rl_kernel"
    ):
        if vocab_contract is None:
            raise ValueError("rollout rl_kernel logp requires manifest.model.vocab_contract")
        if not vocab_contract.is_strict_rollout_compatible(tp_size):
            raise ValueError(
                "manifest.model.vocab_contract "
                f"(real={vocab_contract.real_vocab_size}, "
                f"padded={vocab_contract.padded_vocab_size}) "
                f"is not strict-rollout compatible with tp_size={tp_size}"
            )

    if slices is not None and max_model_len is not None:
        max_recovered_prompt_len = max(sl.valid_length + 1 for sl in slices)
        if int(max_model_len) < max_recovered_prompt_len + 1:
            raise ValueError(
                f"max_model_len ({max_model_len}) must be >= max_recovered_prompt_len + 1 "
                f"({max_recovered_prompt_len + 1})"
            )

    model_path = manifest.model.checkpoint_path or manifest.model.model_id
    if not model_path:
        raise ValueError("FixedInputModel must define checkpoint_path or model_id")
    return model_path


def build_causal_tokens_prompts(slices: Sequence[SequenceSlice]) -> list[list[int]]:
    """Build length L+1 causal prompt sequences ending with the last target token."""

    prompts: list[list[int]] = []
    for sl in slices:
        if sl.valid_length < 1:
            raise ValueError(f"sample {sl.batch_index} must have at least 1 valid token")
        prompt_ids = [int(tok) for tok in sl.input_ids.tolist()]
        prompt_ids.append(int(sl.selected_token_ids[sl.valid_length - 1].item()))
        prompts.append(prompt_ids)
    return prompts


def extract_prompt_logprobs_tensor(
    outputs: Sequence[Any],
    slices: Sequence[SequenceSlice],
    *,
    shape: tuple[int, int],
    score_dtype: torch.dtype,
    active_mask: torch.Tensor,
) -> torch.Tensor:
    """Extract [B, S] causal next-token logprobs from vLLM prompt_logprobs[1 : L + 1]."""

    if len(outputs) != len(slices):
        raise RuntimeError(
            f"vLLM returned {len(outputs)} outputs for {len(slices)} input sequences"
        )
    result = torch.zeros(shape, dtype=score_dtype)
    for output, sl in zip(outputs, slices, strict=True):
        prompt_logprobs = getattr(output, "prompt_logprobs", None)
        expected_len = sl.valid_length + 1
        if prompt_logprobs is None or len(prompt_logprobs) < expected_len:
            actual_len = 0 if prompt_logprobs is None else len(prompt_logprobs)
            raise RuntimeError(
                f"sample {sl.batch_index} prompt_logprobs length {actual_len} < {expected_len}"
            )
        for pos in range(sl.valid_length):
            if not bool(sl.active_mask[pos].item()):
                continue
            entry = prompt_logprobs[pos + 1]
            target_id = int(sl.selected_token_ids[pos].item())
            if entry is None or target_id not in entry:
                raise RuntimeError(
                    f"sample {sl.batch_index} position {pos} missing logprob for target token "
                    f"{target_id}"
                )
            raw_val = entry[target_id]
            logprob = float(raw_val.logprob if hasattr(raw_val, "logprob") else raw_val)
            result[sl.batch_index, pos] = logprob
    result.masked_fill_(~active_mask.to(dtype=torch.bool), 0.0)
    return result


def _inspect_loaded_model_vocab(model: Any) -> dict[str, Any]:
    config = getattr(model, "config", None)
    hf_vocab_size = getattr(config, "vocab_size", None)
    tie_word_embeddings = bool(getattr(config, "tie_word_embeddings", False))
    lm_head = getattr(model, "lm_head", None)
    inner_model = getattr(model, "model", None)
    embed_tokens = getattr(inner_model, "embed_tokens", None) if inner_model is not None else None
    lm_head_weight = getattr(lm_head, "weight", None)
    embed_weight = getattr(embed_tokens, "weight", None) if embed_tokens is not None else None
    return {
        "hf_vocab_size": None if hf_vocab_size is None else int(hf_vocab_size),
        "tie_word_embeddings": tie_word_embeddings,
        "is_tied": bool(
            (lm_head is not None and embed_tokens is not None and lm_head is embed_tokens)
            or tie_word_embeddings
        ),
        "lm_head_class": type(lm_head).__name__ if lm_head is not None else None,
        "local_lm_head_rows": (
            int(lm_head_weight.shape[0]) if isinstance(lm_head_weight, torch.Tensor) else None
        ),
        "local_embed_rows": (
            int(embed_weight.shape[0]) if isinstance(embed_weight, torch.Tensor) else None
        ),
        "num_embeddings_padded": getattr(lm_head, "num_embeddings_padded", None),
        "org_vocab_size": getattr(lm_head, "org_vocab_size", None),
    }


def verify_vllm_loaded_vocab(
    llm: Any,
    manifest: FixedInputManifest,
    *,
    logp_impl: str,
) -> dict[str, Any]:
    """Verify loaded physical lm_head/embed_tokens row layout against vocab_contract."""

    apply_model = getattr(llm, "apply_model", None)
    if not callable(apply_model):
        raise RuntimeError(
            "vLLM engine does not expose apply_model for post-load vocab verification"
        )
    infos = apply_model(_inspect_loaded_model_vocab)
    if not infos:
        raise RuntimeError("vLLM apply_model returned empty vocab inspection results")

    tp_size = manifest.parallel.tp_size
    vocab_contract = manifest.model.vocab_contract
    local_rows = [info.get("local_lm_head_rows") for info in infos]
    if any(row is None or int(row) <= 0 for row in local_rows):
        raise RuntimeError(f"vLLM loaded model did not expose valid lm_head weights: {infos}")

    actual_padded_vocab = sum(int(row) for row in local_rows)
    if any(int(row) * tp_size != actual_padded_vocab for row in local_rows):
        raise RuntimeError(
            f"vLLM lm_head shards are unequal across tp_size={tp_size}: {local_rows}"
        )

    hf_vocabs = [
        info.get("hf_vocab_size") for info in infos if info.get("hf_vocab_size") is not None
    ]
    if vocab_contract is not None:
        for hf_vocab in hf_vocabs:
            if int(hf_vocab) != vocab_contract.real_vocab_size:
                raise RuntimeError(
                    f"vLLM loaded hf_vocab_size ({hf_vocab}) != manifest real_vocab_size "
                    f"({vocab_contract.real_vocab_size})"
                )
        if actual_padded_vocab < vocab_contract.real_vocab_size:
            raise RuntimeError(
                f"vLLM loaded lm_head rows ({actual_padded_vocab}) < real_vocab_size "
                f"({vocab_contract.real_vocab_size})"
            )
        if logp_impl == "rl_kernel":
            is_tied = any(bool(info.get("is_tied", False)) for info in infos)
            if actual_padded_vocab <= vocab_contract.real_vocab_size:
                raise RuntimeError(
                    "strict vLLM rl_kernel logp requires padded lm_head rows > real_vocab_size, "
                    f"but loaded lm_head has {actual_padded_vocab} rows "
                    f"(real={vocab_contract.real_vocab_size}, is_tied={is_tied}, "
                    f"lm_head_class={infos[0].get('lm_head_class')})"
                )
            if actual_padded_vocab != vocab_contract.padded_vocab_size:
                raise RuntimeError(
                    f"vLLM loaded lm_head rows ({actual_padded_vocab}) != manifest "
                    f"padded_vocab_size ({vocab_contract.padded_vocab_size})"
                )

    return {
        "tp_size": tp_size,
        "actual_padded_vocab": actual_padded_vocab,
        "local_lm_head_rows": [int(row) for row in local_rows],
        "local_embed_rows": [info.get("local_embed_rows") for info in infos],
        "hf_vocab_sizes": hf_vocabs,
        "is_tied": any(bool(info.get("is_tied", False)) for info in infos),
        "lm_head_class": infos[0].get("lm_head_class"),
    }


def _resolve_prompt_logp_runner_cls(runner_cls: Optional[type[Any]] = None) -> type[Any]:
    if runner_cls is not None:
        return runner_cls
    module = importlib.import_module("vllm.v1.worker.gpu_model_runner")
    resolved = getattr(module, "GPUModelRunner", None)
    if resolved is None:
        raise RuntimeError("vllm.v1.worker.gpu_model_runner.GPUModelRunner does not exist")
    return resolved


def _validate_prompt_logprobs_method(runner_cls: type[Any]) -> Any:
    method = getattr(runner_cls, "_get_prompt_logprobs_dict", None)
    if not callable(method):
        raise RuntimeError(
            f"{runner_cls.__name__}._get_prompt_logprobs_dict is missing or not callable"
        )
    sig = inspect.signature(method)
    params = list(sig.parameters.values())
    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    if not has_varargs and len(positional) < 3:
        raise RuntimeError(
            f"{runner_cls.__name__}._get_prompt_logprobs_dict has incompatible signature: {sig}"
        )
    return method


def _unexpected_native_prompt_logp(*_args: Any, **_kwargs: Any) -> Any:
    raise RuntimeError("unexpected native fallback during strict RL-Kernel prompt logp execution")


@contextmanager
def install_prompt_logprobs_hook(
    *,
    integration: Any,
    logp_impl: str,
    temperature: float,
    expected_active_tokens: int,
    runner_cls: Optional[type[Any]] = None,
) -> Iterator[dict[str, Any]]:
    """Wrap GPUModelRunner._get_prompt_logprobs_dict to score prompt targets via integration."""

    resolved_cls = _resolve_prompt_logp_runner_cls(runner_cls)
    original_method = _validate_prompt_logprobs_method(resolved_cls)
    if logp_impl == "rl_kernel" and integration is None:
        raise RuntimeError("strict vLLM prompt logp requires an active VllmIntegration")

    state: dict[str, Any] = {
        "prompt_logp_route": (
            "rlkernel.prompt_selected_logp"
            if logp_impl == "rl_kernel"
            else "vllm.prompt_logprobs.native"
        ),
        "prompt_tokens_scored": 0,
        "expected_active_tokens": int(expected_active_tokens),
        "prompt_logp_calls": 0,
        "prompt_logp_backend": "vllm.native" if logp_impl == "native" else "",
        "prompt_logp_fallback": False,
    }

    def wrapped_get_prompt_logprobs_dict(
        runner: Any,
        hidden_states: torch.Tensor,
        num_scheduled_tokens: dict[str, int],
    ) -> Any:
        if not getattr(runner, "num_prompt_logprobs", None):
            return original_method(runner, hidden_states, num_scheduled_tokens)

        model_obj = getattr(runner, "model", None)
        sampler_obj = getattr(runner, "sampler", None)
        orig_compute_logits = getattr(model_obj, "compute_logits", None)
        orig_compute_logprobs = getattr(sampler_obj, "compute_logprobs", None)
        orig_gather_logprobs = getattr(sampler_obj, "gather_logprobs", None)
        if (
            model_obj is None
            or sampler_obj is None
            or not callable(orig_compute_logits)
            or not callable(orig_compute_logprobs)
            or not callable(orig_gather_logprobs)
        ):
            raise RuntimeError(
                "GPUModelRunner model.compute_logits / sampler.compute_logprobs / "
                "sampler.gather_logprobs are required for prompt logp instrumentation"
            )

        from rl_engine.integrations.common.linear_logp import take_rollout_linear_logp_context

        chunk_state: dict[str, Any] = {}

        def wrapped_compute_logits(prompt_hidden_states: torch.Tensor) -> Any:
            logits = orig_compute_logits(prompt_hidden_states)
            chunk_state["raw_logits"] = logits
            if logp_impl == "rl_kernel":
                chunk_state["context"] = take_rollout_linear_logp_context()
            return logits

        def wrapped_compute_logprobs(logits: torch.Tensor) -> Any:
            scaled_logits = logits
            if logp_impl == "native" and not math.isclose(
                float(temperature), 1.0, rel_tol=0.0, abs_tol=1e-9
            ):
                scaled_logits = logits.float() / float(temperature)
            return orig_compute_logprobs(scaled_logits)

        def wrapped_gather_logprobs(
            logprobs: torch.Tensor,
            num_logprobs: int,
            token_ids: torch.Tensor,
        ) -> Any:
            out_ids, out_logprobs, out_ranks, *extra = orig_gather_logprobs(
                logprobs, num_logprobs, token_ids
            )
            tgt_ids = token_ids.reshape(-1).to(torch.long)
            if logp_impl == "rl_kernel":
                raw_logits = chunk_state.pop("raw_logits", None)
                rollout_context = chunk_state.pop("context", None)
                if raw_logits is None or rollout_context is None:
                    raise RuntimeError(
                        "prompt chunk did not publish RolloutLinearLogpContext from compute_logits"
                    )
                prompt_sampling_meta = SimpleNamespace(
                    temperature=float(temperature),
                    top_p=None,
                    top_k=None,
                    all_random=False,
                )
                op_result = integration.execute(
                    "logp",
                    _unexpected_native_prompt_logp,
                    sampler_obj,
                    raw_logits,
                    prompt_sampling_meta,
                    target_token_ids=tgt_ids,
                    rollout_context=rollout_context,
                )
                selected = getattr(op_result, "selected_logprobs", op_result)
                if not isinstance(selected, torch.Tensor) or selected.numel() != tgt_ids.numel():
                    raise RuntimeError(
                        "RL-Kernel prompt logp returned unexpected tensor shape for target tokens"
                    )
                matches = out_ids == tgt_ids.to(device=out_ids.device).unsqueeze(1)
                if not bool(matches.any(dim=1).all().item()):
                    raise RuntimeError("prompt gather_logprobs output is missing target token ids")
                out_logprobs = torch.where(
                    matches,
                    selected.to(device=out_logprobs.device, dtype=out_logprobs.dtype).unsqueeze(1),
                    out_logprobs,
                )
                provenance = getattr(op_result, "provenance", {})
                if isinstance(provenance, Mapping) and bool(provenance.get("fallback", False)):
                    state["prompt_logp_fallback"] = True
                backend_id = str(getattr(op_result, "backend_id", "") or "").strip()
                if not backend_id:
                    readback_ops = integration.readback().get("operators", {})
                    logp_entry = readback_ops.get("logp", {})
                    backend_id = str(logp_entry.get("backend_id", "") or "").strip()
                if backend_id:
                    state["prompt_logp_backend"] = backend_id
            else:
                chunk_state.pop("raw_logits", None)
            state["prompt_logp_calls"] += 1
            state["prompt_tokens_scored"] += int(tgt_ids.numel())
            return out_ids, out_logprobs, out_ranks, *extra

        had_compute = "compute_logits" in getattr(model_obj, "__dict__", {})
        orig_compute_attr = model_obj.__dict__.get("compute_logits") if had_compute else None
        had_compute_lp = "compute_logprobs" in getattr(sampler_obj, "__dict__", {})
        orig_compute_lp_attr = (
            sampler_obj.__dict__.get("compute_logprobs") if had_compute_lp else None
        )
        had_gather_lp = "gather_logprobs" in getattr(sampler_obj, "__dict__", {})
        orig_gather_lp_attr = sampler_obj.__dict__.get("gather_logprobs") if had_gather_lp else None
        model_obj.compute_logits = wrapped_compute_logits
        sampler_obj.compute_logprobs = wrapped_compute_logprobs
        sampler_obj.gather_logprobs = wrapped_gather_logprobs
        try:
            return original_method(runner, hidden_states, num_scheduled_tokens)
        finally:
            if had_compute:
                model_obj.compute_logits = orig_compute_attr
            else:
                model_obj.__dict__.pop("compute_logits", None)
            if had_compute_lp:
                sampler_obj.compute_logprobs = orig_compute_lp_attr
            else:
                sampler_obj.__dict__.pop("compute_logprobs", None)
            if had_gather_lp:
                sampler_obj.gather_logprobs = orig_gather_lp_attr
            else:
                sampler_obj.__dict__.pop("gather_logprobs", None)

    resolved_cls._get_prompt_logprobs_dict = wrapped_get_prompt_logprobs_dict
    try:
        yield state
    finally:
        resolved_cls._get_prompt_logprobs_dict = original_method


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    inputs = load_worker_inputs(args.request, batch_path=args.batch, output_path=args.output)
    validate_worker_batch_contract(
        inputs.batch,
        require_contiguous_zero_positions=True,
        require_causal_shift=True,
    )
    manifest = inputs.manifest
    selection = inputs.selection
    batch = inputs.batch
    summary_selection = selection.summary_unit_selection()
    logp_impl = summary_selection.implementation_for("logp")

    slices = extract_sequence_slices(batch)
    prompt_token_lists = build_causal_tokens_prompts(slices)
    model_path = validate_vllm_request(
        manifest,
        selection=selection,
        slices=slices,
        max_model_len=args.max_model_len,
    )
    score_dtype = parse_score_dtype(manifest.probability.score_dtype)
    expected_active_tokens = int(batch.active_mask.bool().sum().item())

    seq_len = int(batch.input_ids.shape[1])
    max_recovered_prompt_len = max(len(item) for item in prompt_token_lists)
    resolved_max_model_len = (
        int(args.max_model_len)
        if args.max_model_len is not None
        else max(2048, max_recovered_prompt_len + 1)
    )

    pre_verification = verify_checkpoint_weights(manifest)

    from rl_engine.integrations.common.state import get_active_integration

    if os.environ.get("RL_KERNEL_VLLM_INTEGRATION", "").strip() in {"1", "true", "True"}:
        try:
            has_vllm_layers = (
                importlib.util.find_spec("vllm.model_executor.layers.vocab_parallel_embedding")
                is not None
            )
        except ModuleNotFoundError:
            has_vllm_layers = False
        if has_vllm_layers:
            from rl_engine.integrations.engines.rollout.vllm.runtime import (
                install_vllm_integration,
                plan_from_environment,
            )

            install_vllm_integration(plan_from_environment())

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = None
    try:
        llm = LLM(
            model=model_path,
            tensor_parallel_size=manifest.parallel.tp,
            dtype=args.dtype,
            enforce_eager=args.enforce_eager,
            enable_prefix_caching=args.enable_prefix_caching,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=resolved_max_model_len,
            trust_remote_code=args.trust_remote_code,
        )
        checkpoint_verification = reverify_checkpoint_weights(manifest, pre_verification)
        vocab_verification = verify_vllm_loaded_vocab(
            llm,
            manifest,
            logp_impl=logp_impl,
        )
        integration = get_active_integration("vllm")
        if logp_impl == "rl_kernel" and integration is None:
            raise RuntimeError("strict vLLM rl_kernel logp requires an active VllmIntegration")

        prompts = [TokensPrompt(prompt_token_ids=token_ids) for token_ids in prompt_token_lists]
        sampling_params = SamplingParams(
            max_tokens=1,
            prompt_logprobs=1,
            logprobs=1,
            temperature=1.0,
        )
        with install_prompt_logprobs_hook(
            integration=integration,
            logp_impl=logp_impl,
            temperature=float(manifest.probability.temperature),
            expected_active_tokens=expected_active_tokens,
        ) as prompt_logp_evidence:
            outputs = llm.generate(prompts, sampling_params)

        if int(prompt_logp_evidence["prompt_logp_calls"]) <= 0:
            raise RuntimeError("prompt_logprobs hook recorded zero calls during vLLM generate")
        if int(prompt_logp_evidence["prompt_tokens_scored"]) < expected_active_tokens:
            raise RuntimeError(
                f"prompt_logprobs hook scored {prompt_logp_evidence['prompt_tokens_scored']} "
                f"< expected_active_tokens {expected_active_tokens}"
            )
        if bool(prompt_logp_evidence["prompt_logp_fallback"]):
            raise RuntimeError("prompt_logprobs hook reported fallback=True")
        if logp_impl == "rl_kernel" and not str(prompt_logp_evidence["prompt_logp_backend"]):
            raise RuntimeError("strict RL-Kernel prompt logp did not record an operator backend")

        selected_logprobs = extract_prompt_logprobs_tensor(
            outputs,
            slices,
            shape=(int(batch.input_ids.shape[0]), seq_len),
            score_dtype=score_dtype,
            active_mask=batch.active_mask,
        )

        persist_integration_readback(integration)

        metadata = {
            "device": "cuda",
            "backend": "vllm",
            "model_path": model_path,
            "dtype": args.dtype,
            "max_model_len": resolved_max_model_len,
            "prompt_logp_route": prompt_logp_evidence["prompt_logp_route"],
            "prompt_logp_evidence": dict(prompt_logp_evidence),
            "checkpoint_verification": checkpoint_verification,
            "vocab_verification": vocab_verification,
            "vllm_v1_multiprocessing": os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1"),
            "logp_hook_scope": (
                "prompt_and_sampled_tokens" if logp_impl == "rl_kernel" else "none"
            ),
            "observed_selection": observe_worker_environment(os.environ),
            "temperature": float(manifest.probability.temperature),
            "num_samples": int(batch.input_ids.shape[0]),
            "seq_len": seq_len,
        }
        save_worker_output(
            inputs.output_path,
            selected_logprobs=selected_logprobs,
            active_mask=batch.active_mask,
            metadata=metadata,
        )
    finally:
        del llm
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
