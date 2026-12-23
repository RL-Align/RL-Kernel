# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Operator trace of vLLM's Qwen3.8 rollout on a row 07 fixture (prefill, chunk, decode).

Runs vLLM's engine with its native kernels and records, inside the worker, which module or
kernel function served each operator, with the GDN state slot and KV page of that step. The
records declare no accumulator or split policy, so a strict check rejects them: this is a
runtime trace of native vLLM, not an RL-Kernel route. Needs the engine's own environment.

    python -m rl_engine.models.qwen3_8.vllm_trace \\
        --fixture-dir "$FIXTURE_DIR" --work-dir "$WORK" --out-dir "$TRACE_DIR"
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from rl_engine.models.qwen3_8.operator_sites import GDN_LAYER
from rl_engine.models.qwen3_8.trace_recorder import TraceRecorder, type_path, write_and_report
from rl_engine.runtime.provenance.operator_trace import OperatorTrace

BACKEND = "vllm.native"
_GDN_MODULE = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
_ATTENTION_MODULE = "vllm.model_executor.models.qwen3_next"
# The V2 model runner scores selected tokens here (Triton top-k log-softmax).
_SAMPLER_MODULE = "vllm.v1.worker.gpu.sample.sampler"
_CONV = (("gdn_causal_conv", "qkv"),)
_GATES = (("gdn_gates_l2norm", "gates"),)
_L2NORM = (("gdn_gates_l2norm", "qk_l2norm"),)
_RECURRENCE = (("gdn_recurrence", "state"),)
_QK_ROPE = (("qk_rmsnorm", "q"), ("qk_rmsnorm", "k"), ("partial_mrope", "qk"))


def write_vllm_model_dir(fixture_dir: str | Path, work_dir: str | Path) -> Path:
    """A text-only ``Qwen3_5ForCausalLM`` view of a fixture: new config, same weight file."""

    fixture_dir, work_dir = Path(fixture_dir).resolve(), Path(work_dir).resolve()
    if work_dir == fixture_dir:
        raise ValueError("work_dir must differ from fixture_dir: its config.json is rewritten")
    config = json.loads((fixture_dir / "config.json").read_text(encoding="utf-8"))
    text = dict(config["text_config"])
    text.update(
        architectures=["Qwen3_5ForCausalLM"],
        model_type="qwen3_5_text",
        torch_dtype="bfloat16",
        dtype="bfloat16",
    )
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "config.json").write_text(json.dumps(text, indent=1) + "\n", encoding="utf-8")
    weights = work_dir / "model.safetensors"
    if weights.is_symlink():  # from an earlier call, maybe for another fixture
        weights.unlink()
    weights.symlink_to(fixture_dir / "model.safetensors")
    return work_dir


def _scope_torch_mode(recorder: TraceRecorder, module: Any, mode: Any) -> None:
    """Enter ``mode`` for the duration of ``module``'s forward."""

    # A hook's return value replaces the module's input or output, so return None.
    def enter(_module: Any, _inputs: Any) -> None:
        mode.__enter__()

    def leave(_module: Any, _inputs: Any, _output: Any) -> None:
        mode.__exit__(None, None, None)

    recorder.add_handle(module.register_forward_pre_hook(enter))
    recorder.add_handle(module.register_forward_hook(leave))


def install(model: Any) -> str:
    """Hook one vLLM worker's model. Runs in the worker through ``LLM.apply_model``."""

    from importlib import import_module

    from torch.overrides import TorchFunctionMode
    from vllm.forward_context import get_forward_context

    gdn = import_module(_GDN_MODULE)
    attention = import_module(_ATTENTION_MODULE)
    recorder = TraceRecorder(OperatorTrace("rollout"), BACKEND)
    text = model.model
    block_size = model.vllm_config.cache_config.block_size
    gdn_names = [layer.linear_attn.prefix for layer in text.layers if layer.layer_type == GDN_LAYER]
    kv_names = [
        layer.self_attn.attn.layer_name for layer in text.layers if layer.layer_type != GDN_LAYER
    ]

    def start_step(_module: Any, _inputs: Any) -> None:
        """Read the phase, state slot and KV page of this step from the engine's metadata."""

        # Typed as the base class; the GDN and KV fields are on its subclasses.
        metadata: Any = get_forward_context().attn_metadata
        state = metadata.get(gdn_names[0]) if isinstance(metadata, dict) else None
        recorder.active = state is not None
        if state is None:  # warm-up or dummy run
            return
        if state.num_prefills == 0:
            recorder.phase = "decode"
        elif state.prefill_has_initial_state is not None and bool(
            state.prefill_has_initial_state.any()
        ):
            recorder.phase = "chunked_prefill"
        else:
            recorder.phase = "prefill"
        recorder.state_slot = int(state.non_spec_state_indices_tensor[0])
        kv = metadata.get(kv_names[0]) if kv_names else None
        if kv is not None:
            last = int(kv.slot_mapping[kv.num_actual_tokens - 1])
            recorder.kv_page = last // block_size

    # vLLM's compile wrapper calls the outer model's forward past its hooks; the
    # embedding is the first ordinary module of every step.
    recorder.add_handle(text.embed_tokens.register_forward_pre_hook(start_step))
    recorder.hook(text.embed_tokens, (("embedding", "tokens"),))
    recorder.hook(text.norm, (("rmsnorm", "final"),))

    class _Sigmoid(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            output = func(*args, **(kwargs or {}))
            if getattr(func, "__name__", "") == "sigmoid":
                recorder.emit((("attn_output_gate", "output"),), "torch.sigmoid", output)
            return output

    for layer_id, layer in enumerate(text.layers):
        recorder.layer_scope(layer, layer_id, layer.layer_type)
        recorder.hook(layer.input_layernorm, (("rmsnorm", "input"),))
        recorder.hook(layer.post_attention_layernorm, (("rmsnorm", "post_attention"),))
        recorder.hook(layer.mlp.gate_up_proj, (("swiglu_ffn", "gate_up"),))
        recorder.hook(layer.mlp.down_proj, (("swiglu_ffn", "down"),))
        if layer.layer_type == GDN_LAYER:
            mixer = layer.linear_attn
            recorder.hook(
                mixer.in_proj_qkvz, (("dense_gemm", "in_proj_qkv"), ("dense_gemm", "in_proj_z"))
            )
            recorder.hook(
                mixer.in_proj_ba, (("dense_gemm", "in_proj_b"), ("dense_gemm", "in_proj_a"))
            )
            recorder.hook(mixer.out_proj, (("dense_gemm", "out_proj"),))
            recorder.hook(mixer.norm, (("gdn_gated_norm", "core_output"),))
            chunk = mixer.chunk_gated_delta_rule
            recorder.hook(chunk, _RECURRENCE, f"{type_path(chunk)}[{mixer.gdn_prefill_backend}]")
        else:
            mixer = layer.self_attn
            recorder.hook(
                mixer.qkv_proj,
                (("dense_gemm", "q_proj"), ("dense_gemm", "k_proj"), ("dense_gemm", "v_proj")),
            )
            recorder.hook(mixer.o_proj, (("dense_gemm", "o_proj"),))
            recorder.hook(mixer.q_norm, (("qk_rmsnorm", "q"),))
            recorder.hook(mixer.k_norm, (("qk_rmsnorm", "k"),))
            recorder.hook(mixer.rotary_emb, (("partial_mrope", "qk"),))
            impl = mixer.attn.impl
            recorder.hook(mixer.attn, (("attention_core", "qkv"),), type_path(impl))
            _scope_torch_mode(recorder, mixer, _Sigmoid())

    def out_argument(_result: Any, _args: Any, kwargs: dict[str, Any]) -> Any:
        return kwargs.get("out")

    recorder.wrap(gdn, "causal_conv1d_fn", _CONV)
    recorder.wrap(gdn, "causal_conv1d_update", _CONV)
    # Returns (q, k, v, g, beta): the gates come from g, the normalized keys from q.
    recorder.wrap(gdn, "fused_post_conv_prep", _GATES, output=lambda r, _a, _k: r[3])
    recorder.wrap(gdn, "fused_post_conv_prep", _L2NORM, output=lambda r, _a, _k: r[0])
    # Decode kernels compute the gates and the Q/K L2 norm inside the recurrence.
    recorder.wrap(
        gdn,
        "fused_recurrent_gated_delta_rule_packed_decode",
        _RECURRENCE + _GATES + _L2NORM,
        output=out_argument,
    )
    recorder.wrap(gdn, "fused_sigmoid_gating_delta_rule_update", _RECURRENCE + _GATES + _L2NORM)
    recorder.wrap(attention, "fused_qk_rmsnorm_rope_gate", _QK_ROPE)
    recorder.wrap(
        import_module(_SAMPLER_MODULE),
        "compute_topk_scores",
        (("lm_head_selected_logp", "logp"),),
        output=lambda result, _args, _kwargs: result.logprobs,
    )
    model._rlk_recorder = recorder
    return type_path(model)


def collect(model: Any) -> dict[str, Any]:
    """Remove the hooks and return this worker's trace."""

    recorder = model._rlk_recorder
    recorder.close()
    return recorder.trace.to_dict()


def trace_rollout(
    fixture_dir: str | Path,
    work_dir: str | Path,
    token_ids: list[int],
    *,
    chunk: int,
    decode: int,
) -> dict[str, Any]:
    """Prefill ``chunk`` tokens, the rest of the prompt as a later chunk, then decode."""

    # The hook functions go to the worker by pickle.
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    from vllm import LLM, SamplingParams

    if not 0 < chunk < len(token_ids):
        raise ValueError("chunk must split the prompt")
    llm = LLM(
        model=str(write_vllm_model_dir(fixture_dir, work_dir)),
        skip_tokenizer_init=True,
        enforce_eager=True,
        dtype="bfloat16",
        max_model_len=len(token_ids) + decode + 8,
        max_num_batched_tokens=chunk,
        gpu_memory_utilization=0.6,
        seed=0,
    )
    llm.apply_model(install)
    sampling = SamplingParams(
        max_tokens=decode, temperature=0, logprobs=1, ignore_eos=True, detokenize=False
    )
    prompt: Any = [{"prompt_token_ids": token_ids}]
    llm.generate(prompt, sampling)
    return llm.apply_model(collect)[0]


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Trace a fixture on vLLM")
    parser.add_argument("--fixture-dir", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tokens", type=int, default=48, help="prompt length")
    parser.add_argument("--chunk", type=int, default=32)
    parser.add_argument("--decode", type=int, default=16)
    args = parser.parse_args(list(argv) if argv is not None else None)

    from rl_engine.validation.fixtures import qwen3_8_lengths as lengths

    payload = trace_rollout(
        args.fixture_dir,
        args.work_dir,
        list(lengths.token_ids("l0-full", args.tokens)),
        chunk=args.chunk,
        decode=args.decode,
    )
    config = json.loads((Path(args.fixture_dir) / "config.json").read_text(encoding="utf-8"))
    return write_and_report(
        payload, args.out_dir, config["text_config"]["num_hidden_layers"], "rollout"
    )


if __name__ == "__main__":
    raise SystemExit(main())
