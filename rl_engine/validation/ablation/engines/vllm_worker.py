# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Subprocess worker executing real vLLM prompt_logprobs scoring."""

from __future__ import annotations

import argparse
import math
import os
from typing import Any, Optional, Sequence

import torch

from rl_engine.validation.ablation.engines.worker_io import (
    SequenceSlice,
    build_base_worker_parser,
    extract_sequence_slices,
    load_worker_inputs,
    observe_worker_environment,
    parse_score_dtype,
    persist_integration_readback,
    save_worker_output,
    validate_worker_batch_contract,
)
from rl_engine.validation.ablation.fixed_input import FixedInputManifest

__all__ = [
    "build_causal_tokens_prompts",
    "extract_prompt_logprobs_tensor",
    "main",
    "validate_vllm_request",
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


def validate_vllm_request(manifest: FixedInputManifest) -> str:
    """Validate vLLM-specific constraints before initializing the engine."""

    temperature = float(manifest.probability.temperature)
    if not math.isclose(temperature, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(
            "vLLM prompt_logprobs always evaluates at temperature=1.0; "
            f"refusing request with temperature={temperature}"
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

    model_path = validate_vllm_request(manifest)
    score_dtype = parse_score_dtype(manifest.probability.score_dtype)
    slices = extract_sequence_slices(batch)
    prompt_token_lists = build_causal_tokens_prompts(slices)

    seq_len = int(batch.input_ids.shape[1])
    max_prompt_len = max(len(item) for item in prompt_token_lists)
    resolved_max_model_len = (
        int(args.max_model_len)
        if args.max_model_len is not None
        else max(max_prompt_len + 16, seq_len + 16, 128)
    )

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from rl_engine.integrations.common.state import get_active_integration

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
        prompts = [TokensPrompt(prompt_token_ids=token_ids) for token_ids in prompt_token_lists]
        sampling_params = SamplingParams(
            max_tokens=1,
            prompt_logprobs=1,
            logprobs=1,
            temperature=1.0,
        )
        outputs = llm.generate(prompts, sampling_params)
        selected_logprobs = extract_prompt_logprobs_tensor(
            outputs,
            slices,
            shape=(int(batch.input_ids.shape[0]), seq_len),
            score_dtype=score_dtype,
            active_mask=batch.active_mask,
        )

        persist_integration_readback(get_active_integration("vllm"))

        summary_selection = selection.summary_unit_selection()
        metadata = {
            "device": "cuda",
            "backend": "vllm",
            "model_path": model_path,
            "dtype": args.dtype,
            "max_model_len": resolved_max_model_len,
            "prompt_logp_route": "vllm.prompt_logprobs",
            "vllm_v1_multiprocessing": os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1"),
            "logp_hook_scope": (
                "sampled_token_only"
                if summary_selection.implementation_for("logp") == "rl_kernel"
                else "none"
            ),
            "observed_selection": observe_worker_environment(),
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
