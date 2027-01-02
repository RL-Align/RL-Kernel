# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Operator trace of VIME/Megatron's Qwen3.8 train step on a row 07 fixture.

Builds the fixture through VIME's Megatron provider with the flags of its Qwen3.8-27B recipe
(one rank), runs one ``train_one_step`` and records which module or kernel function served
each operator in forward and backward. Recompute is on as in the recipe, so a checkpointed
operator runs forward twice (``calls``). The records declare no accumulator or split policy,
so a strict check rejects them: this is a runtime trace of native Megatron, not an RL-Kernel
route. Needs the engine's own environment (VIME, Megatron-LM, Transformer Engine, FLA).

    python -m rl_engine.models.qwen3_8.megatron_trace \\
        --fixture-dir "$FIXTURE_DIR" --out-dir "$TRACE_DIR"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterable
from importlib import import_module
from pathlib import Path
from typing import Any

from rl_engine.models.qwen3_8.operator_sites import ATTENTION_LAYER, GDN_LAYER
from rl_engine.models.qwen3_8.trace_recorder import TraceRecorder, type_path, write_and_report
from rl_engine.runtime.provenance.operator_trace import OperatorTrace

BACKEND = "megatron.native"
_GDN_MODULE = "megatron.core.ssm.gated_delta_net.gdn"
_GDN_COMMON = "megatron.core.ssm.gated_delta_net.common"
_ATTENTION_MODULE = "megatron.core.transformer.attention"
_LOSS_MODULE = "vime.backends.megatron_utils.loss"
_CONV = (("gdn_causal_conv", "qkv"),)
_GATES = (("gdn_gates_l2norm", "gates"),)
_L2NORM = (("gdn_gates_l2norm", "qk_l2norm"),)
_INPUT_NORM = (("rmsnorm", "input"),)

# Model and kernel flags of VIME's Qwen3.8-27B recipe (examples/coding_agent_rl), one rank.
_RECIPE = """
--spec vime_plugins.models.qwen3_5 get_qwen3_5_spec --disable-bias-linear --qk-layernorm
--group-query-attention --num-attention-heads 24 --num-query-groups 4 --kv-channels 256
--hidden-size 5120 --ffn-hidden-size 17408 --use-gated-attention --normalization RMSNorm
--apply-layernorm-1p --position-embedding-type rope --norm-epsilon 1e-6 --rotary-percent 0.25
--swiglu --untie-embeddings-and-output-weights --vocab-size 248320 --rotary-base 10000000
--attention-output-gate --qwen-gdn-implementation megatron --attention-dropout 0
--hidden-dropout 0 --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32
--attention-backend flash --recompute-granularity full --recompute-method uniform
--recompute-num-layers 1 --use-dynamic-batch-size --max-tokens-per-gpu 4096
--log-probs-chunk-size 1024 --calculate-per-token-loss --advantage-estimator grpo
--pg-loss-type reinforce --disable-grpo-std-normalization --kl-loss-coef 0 --kl-coef 0
--entropy-coef 0 --use-distributed-optimizer --optimizer adam --lr 1e-6 --lr-decay-style constant
--weight-decay 0.1 --adam-beta1 0.9 --adam-beta2 0.98 --optimizer-cpu-offload
--optimizer-offload-fraction 1 --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer
--use-stateless-adam --no-save-optim
"""
# One rank and one micro-batch, and no rollout engine.
_SINGLE_RANK = """
--micro-batch-size 1 --global-batch-size 1 --num-rollout 1 --rollout-batch-size 1
--n-samples-per-prompt 1 --actor-num-nodes 1 --actor-num-gpus-per-node 1 --num-gpus-per-node 1
--tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1
--debug-train-only --rm-type math
"""


def recipe_argv(fixture_dir: str | Path, num_layers: int) -> list[str]:
    fixture = str(Path(fixture_dir).resolve())
    flags = _RECIPE.split() + _SINGLE_RANK.split()
    return [*flags, "--num-layers", str(num_layers), "--hf-checkpoint", fixture, "--load", fixture]


def build(fixture_dir: str | Path, num_layers: int) -> tuple[Any, Any, Any, Any]:
    """VIME's args, model, optimizer and scheduler, loaded from the fixture's weights."""

    for name, value in (
        ("RANK", "0"),
        ("WORLD_SIZE", "1"),
        ("LOCAL_RANK", "0"),
        ("MASTER_ADDR", "127.0.0.1"),
        ("MASTER_PORT", "29533"),
    ):
        os.environ.setdefault(name, value)

    import torch
    from vime.utils.arguments import parse_args

    argv, sys.argv = sys.argv, ["train.py", *recipe_argv(fixture_dir, num_layers)]
    try:
        args = parse_args()
    finally:
        sys.argv = argv
    torch.cuda.set_device(0)
    torch.distributed.init_process_group("nccl")
    import_module("vime.backends.megatron_utils.initialize").init(args)
    builder = import_module("vime.backends.megatron_utils.model")
    model, optimizer, scheduler, _ = builder.initialize_model_and_optimizer(args)
    return args, model, optimizer, scheduler


def install(model_chunk: Any, trace: OperatorTrace) -> TraceRecorder:
    """Hook one Megatron model chunk (``model[0]``)."""

    gpt = model_chunk
    while hasattr(gpt, "module"):
        gpt = gpt.module
    gdn = import_module(_GDN_MODULE)
    common = import_module(_GDN_COMMON)
    recorder = TraceRecorder(trace, BACKEND)

    recorder.hook(gpt.embedding, (("embedding", "tokens"),))
    recorder.hook(gpt.decoder.final_layernorm, (("rmsnorm", "final"),))
    for layer_id, layer in enumerate(gpt.decoder.layers):
        mixer = layer.self_attention
        is_gdn = isinstance(mixer, gdn.GatedDeltaNet)
        recorder.layer_scope(layer, layer_id, GDN_LAYER if is_gdn else ATTENTION_LAYER)
        # Transformer Engine fuses each pre-norm into the projection that follows it.
        recorder.hook(
            layer.mlp.linear_fc1, (("rmsnorm", "post_attention"), ("swiglu_ffn", "gate_up"))
        )
        recorder.hook(layer.mlp.linear_fc2, (("swiglu_ffn", "down"),))
        if is_gdn:
            projections = tuple(
                ("dense_gemm", f"in_proj_{role}") for role in ("qkv", "z", "b", "a")
            )
            recorder.hook(mixer.in_proj, _INPUT_NORM + projections)
            recorder.hook(mixer.out_proj, (("dense_gemm", "out_proj"),))
            recorder.wrap(mixer, "_compute_gates", _GATES)
            recorder.wrap(
                mixer,
                "gated_delta_rule",
                (("gdn_recurrence", "state"),),
            )
            fused = mixer.config.gdn_gated_output_norm_fusion
            recorder.wrap(
                mixer,
                "_apply_gated_norm",
                (("gdn_gated_norm", "core_output"),),
                kernel=(
                    "megatron.core.fusions.fused_gated_norm.fused_gated_norm"
                    if fused
                    else type_path(mixer.out_norm)
                ),
            )
            # Only reached with gdn_pre_gated_delta_rule_fusion: one kernel for all three.
            recorder.wrap(mixer, "_fused_streamed_pre_gated_delta_rule", _CONV + _GATES + _L2NORM)
        else:
            recorder.hook(
                mixer.linear_qkv,
                _INPUT_NORM + tuple(("dense_gemm", f"{role}_proj") for role in "qkv"),
            )
            recorder.hook(mixer.linear_proj, (("dense_gemm", "o_proj"),))
            recorder.hook(mixer.q_layernorm, (("qk_rmsnorm", "q"),))
            recorder.hook(mixer.k_layernorm, (("qk_rmsnorm", "k"),))
            core = mixer.core_attention
            for name in ("flash_attention", "fused_attention", "unfused_attention"):
                backend = getattr(core, name, None)
                if backend is not None:
                    recorder.hook(backend, (("attention_core", "qkv"),))
            recorder.wrap(mixer, "_apply_output_gate", (("attn_output_gate", "output"),))

    recorder.wrap(gdn, "causal_conv1d", _CONV)
    recorder.wrap(common, "l2norm", _L2NORM)
    recorder.wrap(
        import_module(_ATTENTION_MODULE), "apply_rotary_pos_emb", (("partial_mrope", "qk"),)
    )
    recorder.wrap(
        import_module(_LOSS_MODULE),
        "calculate_log_probs_and_entropy",
        (("lm_head_selected_logp", "logp"),),
        output=lambda result, _args, _kwargs: result[0],
    )
    return recorder


def train_batch(token_ids: list[int], response: int) -> dict[str, Any]:
    """One sample whose last ``response`` tokens carry the policy loss."""

    import torch

    if not 0 < response < len(token_ids):
        raise ValueError("response must leave a non-empty prompt")
    device = torch.device("cuda")
    return {
        "tokens": [torch.tensor(token_ids, dtype=torch.long, device=device)],
        "loss_masks": [torch.ones(response, dtype=torch.int, device=device)],
        "total_lengths": [len(token_ids)],
        "response_lengths": [response],
        "advantages": [torch.ones(response, device=device)],
        "log_probs": [torch.full((response,), -1.0, device=device)],
        "rollout_log_probs": [torch.full((response,), -1.0, device=device)],
        "rollout_mask_sums": [torch.tensor(float(response), device=device)],
    }


def trace_train(
    fixture_dir: str | Path, num_layers: int, token_ids: list[int], *, response: int
) -> dict[str, Any]:
    """Forward and backward of one VIME train step, optimizer step included."""

    args, model, optimizer, scheduler = build(fixture_dir, num_layers)
    iterator = import_module("vime.backends.megatron_utils.data").DataIterator(
        train_batch(token_ids, response), [[0]]
    )
    train = import_module("vime.backends.megatron_utils.model").train_one_step
    trace = OperatorTrace("train")
    recorder = install(model[0], trace)
    recorder.phase, recorder.backward, recorder.active = "forward", True, True
    try:
        _, grad_norm = train(args, 0, 0, [iterator], model, optimizer, scheduler, 1, 1)
    finally:
        recorder.close()
    print(f"grad_norm={grad_norm:.6g}")
    return trace.to_dict()


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Trace a fixture on VIME/Megatron")
    parser.add_argument("--fixture-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tokens", type=int, default=48, help="sequence length")
    parser.add_argument("--response", type=int, default=16, help="tokens that carry the loss")
    args = parser.parse_args(list(argv) if argv is not None else None)

    from rl_engine.validation.fixtures import qwen3_8_lengths as lengths

    config = json.loads((Path(args.fixture_dir) / "config.json").read_text(encoding="utf-8"))
    num_layers = config["text_config"]["num_hidden_layers"]
    payload = trace_train(
        args.fixture_dir,
        num_layers,
        list(lengths.token_ids("l0-full", args.tokens)),
        response=args.response,
    )
    return write_and_report(payload, args.out_dir, num_layers, "train")


if __name__ == "__main__":
    raise SystemExit(main())
