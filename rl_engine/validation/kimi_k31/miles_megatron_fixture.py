# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #924 item 39: one arm of the reduced-layer Miles Megatron Kimi-K3.1 fixture.

Builds Miles' own Kimi-K3.1 Megatron decoder (``build_kimi_k3_spec`` with
``KimiK31DSAAttention``, Megatron ``TransformerBlock``) at the real layer shapes (hidden
7168, 96 heads, MLA 1536/512, KDA 96x128, DSA top-2048 with 32x128 indexer, latent MoE
3584 with top-16 sigmoid routing, SiTU-GLU, AttnRes block 12, vocab 163,840) and the
#970 / item-07 layer schedules:

* ``--layers 4``: 1-based layers 1-3 KDA, 4 DSA; layer 1 dense, 2-4 MoE;
* ``--layers 13``: DSA at 4, 8, 12, KDA elsewhere; crosses the AttnRes block boundary.

One packed batch with a sequence longer than 2048 tokens (so DSA really evicts keys) runs
forward, the loss on the LM-head logits, and backward. ``--loss`` picks the Miles loss path:

* ``policy`` (default): Miles' ``calculate_log_probs_and_entropy`` (the GRPO
  ``policy_loss`` / forward-only path, ``compute_log_probs`` seam), loss ``-mean(logp * adv)``;
* ``score_centering``: the K3.1 W4A16 recipes' ``--loss-type score_centering`` with their
  settings (``--rollout-top-logprobs-num 128``, ``--score-centering-is none``,
  ``--log-probs-chunk-size 512``, entropy and KL coefficients 0): Miles' own
  ``score_candidates`` scores the sampled token plus 128 candidate ids per row
  (``selected_log_probs_and_entropy`` seam) and ``score_centering_objective`` gives the loss.
The arm is chosen *only* by the environment (``RL_KERNEL_KIMI_K31_*`` with the bootstrap on
``PYTHONPATH``); this script is identical for every arm. Writes ``<out>/result.pt``
(selected logp, input gradient, gradient checksums, weight checksum) and
``<out>/result.json``; the binding writes its readback when ``..._READBACK_DIR`` is set.

Needs the Miles image (Megatron-LM, Transformer Engine, fla) and the pinned Miles source
on ``PYTHONPATH``; run one GPU per arm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

DSA_CONFIG = {
    "dsa_layers": [
        4,
        8,
        12,
        16,
        20,
        24,
        28,
        32,
        36,
        40,
        44,
        48,
        52,
        56,
        60,
        64,
        68,
        72,
        76,
        80,
        84,
        88,
        92,
        93,
    ],
    "index_topk": 2048,
    "index_head_dim": 128,
    "index_num_heads": 32,
}
VOCAB = 163840
GRAD_PARAMS = (
    "layers.0.self_attention.linear_attn.q_proj.weight",
    "layers.3.self_attention.q_a_proj.weight",
    "layers.3.self_attention.o_proj.weight",
    "layers.1.mlp_res_proj.weight",
    "layers.0.self_attention.linear_attn.norm.weight",
)


def _config(layers: int, experts: int):
    from megatron.core.transformer.transformer_config import MLATransformerConfig
    from miles_plugins.models.kimi_k3.model import configure_kimi_k3
    from miles_plugins.models.kimi_k31.model import configure_kimi_k31_dsa

    config = MLATransformerConfig(
        num_layers=layers,
        hidden_size=7168,
        ffn_hidden_size=33792,
        num_attention_heads=96,
        num_query_groups=96,
        kv_channels=256,
        q_lora_rank=1536,
        kv_lora_rank=512,
        qk_head_dim=128,
        qk_pos_emb_head_dim=64,
        v_head_dim=128,
        normalization="RMSNorm",
        layernorm_epsilon=1e-5,
        add_bias_linear=False,
        gated_linear_unit=True,
        bf16=True,
        params_dtype=torch.bfloat16,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        num_moe_experts=experts,
        moe_layer_freq=[0] + [1] * (layers - 1),
        moe_ffn_hidden_size=3072,
        moe_latent_size=3584,
        moe_shared_expert_intermediate_size=6144,
        moe_router_topk=16,
        moe_router_score_function="sigmoid",
        moe_router_pre_softmax=True,
        moe_router_enable_expert_bias=True,
        moe_router_load_balancing_type="none",
        moe_token_dispatcher_type="alltoall",
        moe_router_bias_update_rate=0.0,
        moe_aux_loss_coeff=0.0,
        moe_router_topk_scaling_factor=1.0,
        moe_router_dtype="fp32",
        moe_grouped_gemm=True,
        moe_permute_fusion=True,
        context_parallel_size=1,
    )
    configure_kimi_k3(config)
    configure_kimi_k31_dsa(config, DSA_CONFIG, topk_backend="torch")
    return config


def _sha(t: torch.Tensor) -> str:
    return hashlib.sha256(
        t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def _weights_digest(module: torch.nn.Module) -> str:
    """Order-sensitive digest of every parameter (both arms must start from these bits)."""
    h = hashlib.sha256()
    for name, p in sorted(module.named_parameters()):
        h.update(name.encode())
        h.update(_sha(p).encode())
    return h.hexdigest()


#: K3.1 W4A16 recipe values (scripts/kimi_k31_w4a16_lora_common.py, scripts/run_kimi_k3.py).
SCORE_CENTERING_CANDIDATES = 128
LOG_PROBS_CHUNK_SIZE = 512


def _score_centering_loss(
    logits: torch.Tensor, tokens: torch.Tensor, advantages: torch.Tensor, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Miles' score-centering loss on ``[T, V]`` logits; returns ``([T, 1 + K] logp, loss)``.

    Calls Miles' own ``score_candidates`` (which resolves ``selected_log_probs_and_entropy``
    through its module, i.e. through the binding when one is installed) and
    ``score_centering_objective``. The candidates stand in for the rollout's top-128: 128
    distinct ids per row, the last 28 padded with ``-1`` on the first 64 rows.
    """
    from argparse import Namespace
    from types import SimpleNamespace

    from miles.backends.training_utils.loss.hub import score_centering_loss as sc
    from miles.backends.training_utils.parallel import set_parallel_state

    tp1 = SimpleNamespace(tp=SimpleNamespace(group=None, size=1, rank=0))
    set_parallel_state(tp1)  # type: ignore[arg-type]
    sc_args = Namespace(
        entropy_coef=0.0,
        observe_training_entropy=False,
        use_sampling_support_replay=False,
        use_kl_loss=False,
        use_unbiased_kl=False,
        kl_loss_coef=0.0,
        kl_loss_type="low_var_kl",
        backend=Namespace(vocab_size=VOCAB),
        train_backend="megatron",
        rollout_temperature=1.0,
        score_centering_is="none",
        score_centering_tis_clip=2.0,
        score_centering_mis_low=0.5,
        score_centering_mis_high=5.0,
    )
    rows = logits.size(0)
    k = SCORE_CENTERING_CANDIDATES
    start = torch.randint(0, VOCAB, (rows, 1), device="cuda", generator=gen)
    candidates = (start + torch.arange(k, device="cuda") * 1283) % VOCAB
    candidates[:64, k - 28 :] = -1
    ids = torch.cat((tokens.unsqueeze(-1), candidates), dim=-1)
    scored = sc.score_candidates(sc_args, logits, ids, chunk_size=LOG_PROBS_CHUNK_SIZE)
    rollout = -torch.rand(rows, device="cuda", generator=gen) * 8
    head = torch.where(
        candidates >= 0, -torch.rand(rows, k, device="cuda", generator=gen) * 12, 0.0
    )
    active = torch.ones(rows, dtype=torch.bool, device="cuda")
    loss, _ = sc.score_centering_objective(
        sc_args,
        scored=scored,
        active=active,
        rollout_log_probs=rollout,
        advantages=advantages,
        candidate_ids=candidates,
        rollout_head_log_probs=head,
        ref_log_probs=None,
        reduce=lambda value: value.sum() / rows,
    )
    return scored["selected"], loss


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--layers", type=int, choices=(4, 13), default=4)
    parser.add_argument("--experts", type=int, default=64)
    parser.add_argument("--seqlens", default="3072,1024")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--loss", choices=("policy", "score_centering"), default="policy")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    import torch.distributed as dist
    from megatron.core import parallel_state
    from megatron.core.packed_seq_params import PackedSeqParams
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
    from megatron.core.transformer.transformer_block import TransformerBlock
    from miles.backends.training_utils.loss.hub.math_utils import calculate_log_probs_and_entropy
    from miles_plugins.models.kimi_k3.model import build_kimi_k3_spec
    from miles_plugins.models.kimi_k31.model import KimiK31DSAAttention

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(29500 + os.getpid() % 1000))
    dist.init_process_group("nccl", rank=0, world_size=1)
    parallel_state.initialize_model_parallel()
    model_parallel_cuda_manual_seed(args.seed)
    torch.manual_seed(args.seed)

    config = _config(args.layers, args.experts)
    spec = build_kimi_k3_spec(config, mla_attention=KimiK31DSAAttention)
    block = TransformerBlock(config, spec, post_process=True).cuda()
    # as Miles' get_model does: re-cast the parameters the model marks (the KDA conv weights
    # train in FP32, as Kimi's checkpoints store them)
    from miles.backends.megatron_utils.fp32_param_utils import enforce_marked_param_dtypes

    forced = enforce_marked_param_dtypes([block])
    lm_head = torch.randn(VOCAB, config.hidden_size, device="cuda", dtype=torch.bfloat16) * 0.02
    weights = _weights_digest(block)

    seqlens = [int(s) for s in args.seqlens.split(",")]
    total = sum(seqlens)
    cu = torch.tensor(
        [0, *torch.tensor(seqlens).cumsum(0).tolist()], device="cuda", dtype=torch.int32
    )
    params = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        max_seqlen_q=max(seqlens),
        max_seqlen_kv=max(seqlens),
    )
    gen = torch.Generator(device="cuda").manual_seed(args.seed + 1)
    x = (
        torch.randn(
            total, 1, config.hidden_size, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        * 0.5
    )
    x.requires_grad_()
    tokens = torch.randint(0, VOCAB, (total,), device="cuda", generator=gen)
    advantages = torch.randn(total, device="cuda", generator=gen)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    hidden = block(x, attention_mask=None, packed_seq_params=params)
    if isinstance(hidden, tuple):
        hidden = hidden[0]
    logits = hidden[:, 0] @ lm_head.t()
    selected = None
    if args.loss == "score_centering":
        selected, loss = _score_centering_loss(logits, tokens, advantages, gen)
        log_prob = selected[:, 0]
    else:
        log_prob, _ = calculate_log_probs_and_entropy(
            logits, tokens, parallel_state.get_tensor_model_parallel_group()
        )
        log_prob = log_prob.reshape(-1)
        loss = -(log_prob * advantages).mean()
    loss.backward()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    dx = x.grad
    assert dx is not None
    named = dict(block.named_parameters())
    with_grad = sorted(n for n, p in named.items() if p.grad is not None)
    picked = [n for n in GRAD_PARAMS if n in with_grad] or with_grad[:: max(1, len(with_grad) // 8)]
    grads = {n: _sha(named[n].grad) for n in picked}
    result = {
        "forced_param_dtypes": {n: str(named[n].dtype) for n in sorted(forced)},
        "layers": args.layers,
        "experts": args.experts,
        "loss_type": args.loss,
        "seqlens": seqlens,
        "tokens": total,
        "weights_sha256": weights,
        "logp_sha256": _sha(log_prob.float()),
        "selected_sha256": None if selected is None else _sha(selected.float()),
        "dx_sha256": _sha(dx),
        "grad_sha256": grads,
        "loss": float(loss),
        "finite": bool(torch.isfinite(log_prob).all() and torch.isfinite(dx.float()).all()),
        "seconds": elapsed,
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("RL_KERNEL_KIMI_K31_")},
    }
    try:
        from rl_engine.integrations.orchestrators.miles.kimi_k31_megatron import binding

        if binding.k31_active():
            binding.state().readback.flush()
            result["readback"] = binding.state().readback.snapshot()
            result["installed_hooks"] = binding.state().installed
    except ImportError:
        pass
    try:
        from rl_engine.backends.extension import _C

        result["rl_engine_C"] = getattr(_C, "__file__", None)
    except ImportError:
        result["rl_engine_C"] = None
    saved = {"log_prob": log_prob.detach().float().cpu(), "dx": dx.detach().cpu()}
    if selected is not None:
        saved["selected"] = selected.detach().float().cpu()
    torch.save(saved, out / "result.pt")
    (out / "result.json").write_text(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps({k: result[k] for k in ("logp_sha256", "dx_sha256", "finite", "seconds")}))
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()
    return 0


def compare(argv: list[str] | None = None) -> int:
    """``compare <dirA> <dirB>``: bitwise and max-abs comparison of two arms."""
    a_dir, b_dir = (Path(p) for p in (argv or sys.argv[2:]))
    a, b = (torch.load(d / "result.pt") for d in (a_dir, b_dir))
    ja, jb = (json.loads((d / "result.json").read_text()) for d in (a_dir, b_dir))
    lp = (a["log_prob"] - b["log_prob"]).abs()
    dx = (a["dx"].float() - b["dx"].float()).abs()
    report = {
        "a": str(a_dir.name),
        "b": str(b_dir.name),
        "same_weights": ja["weights_sha256"] == jb["weights_sha256"],
        "logp_tokens": int(lp.numel()),
        "logp_mismatched": int((a["log_prob"] != b["log_prob"]).sum()),
        "logp_max_abs": float(lp.max()),
        "logp_mean_abs": float(lp.mean()),
        "selected_mismatched": (
            int((a["selected"] != b["selected"]).sum())
            if "selected" in a and "selected" in b
            else None
        ),
        "selected_values": int(a["selected"].numel()) if "selected" in a else None,
        "dx_mismatched": int((a["dx"] != b["dx"]).sum()),
        "dx_max_abs": float(dx.max()),
        "grad_sha_equal": {
            k: ja["grad_sha256"].get(k) == jb["grad_sha256"].get(k) for k in ja["grad_sha256"]
        },
    }
    report["bitwise_equal"] = report["logp_mismatched"] == 0 and report["dx_mismatched"] == 0
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        sys.exit(compare())
    sys.exit(main())
