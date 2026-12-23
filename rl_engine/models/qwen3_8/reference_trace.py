# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Operator trace of a Qwen3.8 layer stack running on transformers' reference code.

This is the runtime capture for ``operator_sites``: it observes what actually executes in
``Qwen3_5ForCausalLM`` on a train side (forward and backward) and a rollout side (prefill,
chunked prefill, decode). It is **not** VIME / Megatron or vLLM, and its records declare no
accumulator or split policy, so a strict check rejects them. It shows that the trace lists
every operator family and that native execution cannot pass as strict.

    python -m rl_engine.models.qwen3_8.reference_trace \\
        --fixture-dir "$FIXTURE_DIR" --out-dir "$TRACE_DIR"
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from torch.overrides import TorchFunctionMode

from rl_engine.models.qwen3_8.operator_sites import (
    ATTENTION_LAYER,
    GDN_LAYER,
    MODEL_SCOPE,
    operator_sites,
)
from rl_engine.runtime.provenance.operator_trace import OperatorTrace, check_operator_trace

BACKEND = "transformers.reference"
_GEMMS = {
    GDN_LAYER: ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"),
    ATTENTION_LAYER: ("q_proj", "k_proj", "v_proj", "o_proj"),
}
_MIXER = {GDN_LAYER: "linear_attn", ATTENTION_LAYER: "self_attn"}


def _first_tensor(value: Any) -> torch.Tensor:
    return value if isinstance(value, torch.Tensor) else value[0]


class _Recorder(TorchFunctionMode):
    """Module hooks, wrapped model functions and inline torch ops, each emitting records."""

    def __init__(self, trace: OperatorTrace) -> None:
        super().__init__()
        self.trace = trace
        self.phase = "forward"
        self.backward = False
        self.scope: tuple[int | None, str] = (None, MODEL_SCOPE)

    def emit(self, family: str, role: str, kernel: str, output: torch.Tensor) -> None:
        layer_id, layer_type = self.scope
        identity = dict(
            layer_id=layer_id,
            layer_type=layer_type,
            family=family,
            tensor_role=role,
            requested_backend=BACKEND,
            actual_backend=BACKEND,
            kernel_id=kernel,
            fallback=False,
        )
        dtype = str(output.dtype).removeprefix("torch.")
        self.trace.record(phase=self.phase, dtype=dtype, **identity)
        if self.backward and output.requires_grad:
            # Fires only if the backward pass really reaches this output. It does not show
            # which backward kernel ran, so the record names none.
            backward = {**identity, "kernel_id": None}
            output.register_hook(
                lambda grad: self.trace.record(
                    phase="backward", dtype=str(grad.dtype).removeprefix("torch."), **backward
                )
            )

    def __torch_function__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        name = getattr(func, "__name__", "")
        kind = self.scope[1]
        if kind == GDN_LAYER and name == "softplus":
            self.emit("gdn_gates_l2norm", "gates", "torch.nn.functional.softplus", output)
        elif kind == ATTENTION_LAYER and name == "sigmoid":
            self.emit("attn_output_gate", "output", "torch.sigmoid", output)
        return output


def _module_hooks(model: Any, recorder: _Recorder) -> list[Any]:
    handles = []

    def observe(module, family, role):
        kernel = f"{type(module).__module__}.{type(module).__name__}"
        handles.append(
            module.register_forward_hook(
                lambda _m, _i, output: recorder.emit(family, role, kernel, _first_tensor(output))
            )
        )

    text = model.model
    observe(text.embed_tokens, "embedding", "tokens")
    observe(text.norm, "rmsnorm", "final")
    for layer_id, layer in enumerate(text.layers):
        kind = layer.block_type
        mixer = getattr(layer, _MIXER[kind])

        def enter(_m, _i, scope=(layer_id, kind)):
            recorder.scope = scope

        def leave(_m, _i, _o):
            recorder.scope = (None, MODEL_SCOPE)

        handles.append(layer.register_forward_pre_hook(enter))
        handles.append(layer.register_forward_hook(leave))
        observe(layer.input_layernorm, "rmsnorm", "input")
        observe(layer.post_attention_layernorm, "rmsnorm", "post_attention")
        observe(layer.mlp.gate_proj, "swiglu_ffn", "gate_up")
        observe(layer.mlp.up_proj, "swiglu_ffn", "gate_up")
        observe(layer.mlp.down_proj, "swiglu_ffn", "down")
        for name in _GEMMS[kind]:
            observe(getattr(mixer, name), "dense_gemm", name)
        if kind == GDN_LAYER:
            observe(mixer.norm, "gdn_gated_norm", "core_output")
            # transformers 5.13.1 without causal-conv1d runs the conv submodule itself.
            if getattr(mixer, "causal_conv1d_fn", False) is None:
                observe(mixer.conv1d, "gdn_causal_conv", "qkv")
        else:
            observe(mixer.q_norm, "qk_rmsnorm", "q")
            observe(mixer.k_norm, "qk_rmsnorm", "k")
    return handles


@contextmanager
def _wrapped_functions(model: Any, recorder: _Recorder):
    """Wrap the reference model's functions that are not modules."""

    from transformers.models.qwen3_5 import modeling_qwen3_5 as modeling

    conv = (("gdn_causal_conv", "qkv"),)
    recurrence = (("gdn_recurrence", "state"), ("gdn_gates_l2norm", "qk_l2norm"))
    targets = [
        (modeling, "causal_conv1d_fn", conv),
        (modeling, "causal_conv1d_update", conv),
        (modeling, "torch_chunk_gated_delta_rule", recurrence),
        (modeling, "torch_recurrent_gated_delta_rule", recurrence),
        (modeling, "apply_rotary_pos_emb", (("partial_mrope", "qk"),)),
        (modeling, "eager_attention_forward", (("attention_core", "qkv"),)),
    ]
    # transformers 5.13.1 binds the GDN functions on each mixer when it is built, so
    # patching the module does not reach them. Later releases have no such attributes.
    for layer in model.model.layers:
        if layer.block_type == GDN_LAYER:
            mixer = getattr(layer, _MIXER[GDN_LAYER])
            targets += [
                (mixer, "causal_conv1d_fn", conv),
                (mixer, "causal_conv1d_update", conv),
                (mixer, "chunk_gated_delta_rule", recurrence),
                (mixer, "recurrent_gated_delta_rule", recurrence),
            ]

    def wrap(owner, name, original, emissions):
        if owner is modeling:
            kernel = f"{modeling.__name__}.{name}"
        else:
            kernel = f"{original.__module__}.{original.__name__}"

        def traced(*args, **kwargs):
            output = original(*args, **kwargs)
            for family, role in emissions:
                if role == "qk_l2norm" and not kwargs.get("use_qk_l2norm_in_kernel"):
                    continue
                recorder.emit(family, role, kernel, _first_tensor(output))
            return output

        return traced

    patched = []
    try:
        for owner, name, emissions in targets:
            original = getattr(owner, name, None)
            if original is not None:
                setattr(owner, name, wrap(owner, name, original, emissions))
                patched.append((owner, name, original))
        yield
    finally:
        for owner, name, original in patched:
            setattr(owner, name, original)


@contextmanager
def capture(model: Any, trace: OperatorTrace):
    """Record every operator ``model`` runs inside the block into ``trace``."""

    if model.config._attn_implementation != "eager":
        raise ValueError("the reference trace needs attn_implementation='eager'")
    recorder = _Recorder(trace)
    handles = _module_hooks(model, recorder)
    try:
        with _wrapped_functions(model, recorder), recorder:
            yield recorder
    finally:
        for handle in handles:
            handle.remove()


def _selected_logp(
    recorder: _Recorder, logits: torch.Tensor, targets: torch.Tensor
) -> torch.Tensor:
    logp = torch.log_softmax(logits.float(), dim=-1).gather(-1, targets[..., None]).squeeze(-1)
    recorder.emit("lm_head_selected_logp", "logp", "torch.log_softmax+gather", logp)
    return logp


def trace_train(model: Any, input_ids: torch.Tensor) -> OperatorTrace:
    """Teacher-forced forward and backward of the selected-token logprobs."""

    trace = OperatorTrace("train")
    with capture(model, trace) as recorder:
        recorder.backward = True
        logits = model(input_ids=input_ids, use_cache=False).logits
        loss = -_selected_logp(recorder, logits[:, :-1], input_ids[:, 1:]).mean()
        loss.backward()
    model.zero_grad(set_to_none=True)
    return trace


def trace_rollout(
    model: Any, input_ids: torch.Tensor, *, prefill: int, chunk: int
) -> OperatorTrace:
    """Prefill, one more prompt chunk on the cache, then single-token decode steps."""

    total = input_ids.shape[1]
    if prefill < 1 or chunk < 2 or prefill + chunk >= total:
        raise ValueError("need prefill >= 1, chunk >= 2 and at least one decode token")
    steps = [("prefill", 0, prefill), ("chunked_prefill", prefill, prefill + chunk)]
    steps += [("decode", i, i + 1) for i in range(prefill + chunk, total)]
    trace = OperatorTrace("rollout")
    cache = None
    previous = None
    with torch.no_grad(), capture(model, trace) as recorder:
        for phase, start, end in steps:
            recorder.phase = phase
            output = model(input_ids=input_ids[:, start:end], past_key_values=cache, use_cache=True)
            cache = output.past_key_values
            # Score each token of this step from the logits that predicted it.
            logits = output.logits[:, :-1]
            if previous is not None:
                logits = torch.cat((previous, logits), dim=1)
            targets = input_ids[:, max(start, 1) : end]
            _selected_logp(recorder, logits, targets)
            previous = output.logits[:, -1:]
    return trace


def load_reference_model(fixture_dir: str | Path, device: str = "cuda") -> Any:
    """A verified row 07 fixture as transformers' text-only ``Qwen3_5ForCausalLM``."""

    from safetensors.torch import load_file
    from transformers.models.qwen3_5 import Qwen3_5ForCausalLM
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

    from rl_engine.validation.fixtures import qwen3_8_slices as slices

    fixture = slices.verify_fixture(fixture_dir)["fixture"]
    config = Qwen3_5TextConfig(**slices.sliced_config(fixture)["text_config"])
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(config)
    weights = load_file(str(Path(fixture_dir) / slices.WEIGHTS_FILE), device=device)
    state = {slices.text_tensor_name(name): tensor for name, tensor in weights.items()}
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise slices.FixtureError(f"fixture load: missing={missing} unexpected={unexpected}")
    model.model.rotary_emb = type(model.model.rotary_emb)(config).to(device)
    return model


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Trace a fixture on the reference code")
    parser.add_argument("--fixture-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--tokens", type=int, default=64)
    args = parser.parse_args(list(argv) if argv is not None else None)

    from rl_engine.validation.fixtures import qwen3_8_lengths as lengths

    model = load_reference_model(args.fixture_dir, args.device)
    input_ids = torch.tensor([lengths.token_ids("l0-full", args.tokens)], device=args.device)
    traces = [
        trace_train(model, input_ids),
        trace_rollout(model, input_ids, prefill=args.tokens // 2, chunk=args.tokens // 4),
    ]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for trace in traces:
        trace.write(out / f"{trace.side}.json")
    records = [record for trace in traces for record in trace.records]
    sites = operator_sites(model.config.num_hidden_layers)
    problems = check_operator_trace(records, sites, mode="audit")
    absent = [problem for problem in problems if problem.endswith("no record")]
    unexpected = [problem for problem in problems if problem.startswith("unexpected")]
    print(f"records={len(records)} families={len({r.family for r in records})}")
    print(f"absent_sites={len(absent)} unexpected={len(unexpected)} problems={len(problems)}")
    return 1 if absent or unexpected else 0


if __name__ == "__main__":
    raise SystemExit(main())
