# SPDX-License-Identifier: Apache-2.0
"""Strict Muse-Glimmer-30B text provider for VIME's Megatron actor."""

from __future__ import annotations

import os
from functools import cache

import torch

from rl_engine.integrations.engines.train.megatron.muse_glimmer import bind_muse
from rl_engine.integrations.engines.train.megatron.muse_weights import PADDED, load_text_weights
from rl_engine.models.muse_glimmer.loader import verify_checkpoint
from rl_engine.models.muse_glimmer.workload import CANONICAL_TP
from rl_engine.models.muse_glimmer.workload import OFFICIAL_FINGERPRINT as CFG
from rl_engine.models.muse_glimmer.workload import VOCAB_TILE, load_manifest

from .linear_logp_provider import LinearLogpResult, _metric_entropy_from_strict_lse

MODEL = __name__ + ".model_provider"
SCORER = __name__ + ".linear_logp_provider"


@cache
def _manifest():
    return load_manifest().raw


def check_args(args):
    for field, value in {
        "custom_model_provider_path": MODEL,
        "linear_logp_provider": SCORER,
        "linear_logp_provider_mode": "strict",
        "megatron_to_hf_mode": "bridge",
        "vocab_size": CFG["vocab_size"],
        "padded_vocab_size": PADDED,
        "pipeline_model_parallel_size": 1,
        "context_parallel_size": 1,
        "bf16": True,
    }.items():
        if getattr(args, field, None) != value:
            raise ValueError(f"strict Muse requires {field}={value}")
    if getattr(args, "tensor_model_parallel_size", None) not in (1, 2, 4, 8):
        raise ValueError("expected TP1/2/4/8")
    if any(
        getattr(args, key, False)
        for key in (
            "sequence_parallel",
            "enable_mtp_training",
            "fp16",
            "fp8",
            "virtual_pipeline_model_parallel_size",
            "speculative_decoding",
            "lora_rank",
            "merge_lora",
            "init_model_with_meta_device",
        )
    ):
        raise ValueError("unsupported Muse parallelism, precision, initialization or adapter")
    if getattr(args, "entropy_coef", 0) or getattr(args, "rollout_temperature", 1) != 1:
        raise ValueError("expected unit temperature and metric-only entropy")


def model_provider(pre_process=True, post_process=True, vp_stage=None):
    from megatron.training import get_args

    args = get_args()
    check_args(args)
    if not (pre_process and post_process) or vp_stage is not None:
        raise ValueError("Muse requires one complete pipeline stage")
    from megatron.bridge import AutoBridge
    from megatron.core.process_groups_config import ProcessGroupCollection

    verify_checkpoint(args.hf_checkpoint)
    groups = ProcessGroupCollection.use_mpu_process_groups()
    if (
        groups.tp.size() != args.tensor_model_parallel_size
        or groups.cp.size() != 1
        or groups.pp.size() != 1
    ):
        raise ValueError("Megatron process groups disagree with Muse topology")
    config = AutoBridge.from_hf_pretrained(
        args.hf_checkpoint, trust_remote_code=False
    ).get_model_config()
    return _build_model(config, groups)


def _build_model(config, groups):
    from megatron.bridge.models.muse_glimmer.muse_glimmer_builder import MuseGlimmerModelBuilder

    config.vocab_size = PADDED
    config.should_pad_vocab = False
    # Bridge may inherit a top-level HF default instead of text_config.
    config.share_embeddings_and_output_weights = CFG["tie_word_embeddings"]
    config.transformer.tensor_model_parallel_size = groups.tp.size()
    config.transformer.perform_initialization = False
    config.transformer.sequence_parallel = False
    config.transformer.params_dtype = torch.bfloat16
    config.transformer.bf16 = True
    config.transformer.global_cp_layout = "contiguous"
    config.transformer.attention_cp_layout = "contiguous"
    config.finalize()
    model = MuseGlimmerModelBuilder(config).build_model(groups, True, True)
    for module in (model.vision_tower, model.vision_adapter, model.vision_projection):
        module.requires_grad_(False)
    model = bind_muse(model, groups.tp, os.getenv("RL_KERNEL_MUSE_BACKEND", "cuda"))
    model._vime_load_muse_text = load_text_weights
    return model


def linear_logp_provider(request):
    """VIME owns target construction. Match every packed row before using cached scores."""
    ctx = request.context
    rt = getattr(ctx, "runtime", None)
    if rt is None or not rt.checkpoint or request.tensor_parallel_group is not rt.group:
        raise ValueError("missing Muse forward context or mismatched TP group")
    layout = request.token_layout
    if (layout.world_size, layout.rank, layout.layout) != (1, 0, "single"):
        raise ValueError("Muse requires CP1")
    if (
        request.with_entropy_grad
        or request.log_prob_keep_mask is not None
        or request.temperature not in (1, None)
    ):
        raise ValueError("unsupported entropy gradient, sampling mask or temperature")
    part = ctx.vocab_partition
    width = PADDED // rt.tp
    if (part.local_start, part.local_size, part.real_size, part.padded_size) != (
        rt.rank * width,
        width,
        CFG["vocab_size"],
        PADDED,
    ) or ctx.projection.bias is not None:
        raise ValueError("invalid Muse projection or vocabulary partition")
    if request.logits.shape != (len(ctx.targets), width) or not torch.equal(
        request.target_ids, ctx.targets
    ):
        raise ValueError("VIME target rows do not match the packed Muse forward")
    if not request.logits.is_set_to(ctx.logits) and not torch.equal(request.logits, ctx.logits):
        raise ValueError("stale Muse logits or forward context")
    if (
        torch.is_grad_enabled()
        and (ctx.hidden.requires_grad or ctx.projection.weight.requires_grad)
        and not ctx.logp.requires_grad
    ):
        raise RuntimeError("detached Muse log probabilities")
    entropy = None
    if request.with_entropy:
        entropy = _metric_entropy_from_strict_lse(
            request.logits.clone() if request.logits.dtype == torch.float32 else request.logits,
            ctx.lse,
            vocab_start_index=part.local_start,
            real_vocab_size=part.real_size,
            tp_group=rt.group,
        )
    backend = "muse.softcap." + rt.backend
    return LinearLogpResult(
        logp=ctx.logp[:, None],
        entropy=entropy,
        backend_id=backend,
        contract_id=_manifest()["workload_id"],
        provenance={
            "actual_backend": backend,
            "fallback": False,
            "checkpoint": rt.checkpoint,
            "fixture_identity_sha256": _manifest()["fixture_identity_sha256"],
            "kv_layout": rt.layout.provenance(),
            "canonical_tp": CANONICAL_TP,
            "tp": rt.tp,
            "tp_rank": rt.rank,
            "collective": rt.comm.backend_id if rt.comm else "single",
            "kv_heads": rt.layout.kv_heads,
            "replicas": rt.layout.copies,
            "cp_layout": layout.layout,
            "rope_sha256": rt.rope_hash,
            "padded_vocab": PADDED,
            "vocab_tile": VOCAB_TILE,
        },
    )
