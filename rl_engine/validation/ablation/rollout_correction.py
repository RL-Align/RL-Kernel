# SPDX-License-Identifier: Apache-2.0

"""QW4-47 synthetic full-vocabulary REINFORCE and raw logprob ablation.

The probe treats actions, advantages and the sampler as fixed. It compares
token-mean bypass REINFORCE on full normalized distributions, using RL-Kernel
group-normalized rewards in place of the recipe's RLOO advantages.
It requires no trainer, checkpoint or rollout engine.
For trainer p, sampler q, and detached token weights w, score centering
subtracts E_q[w(v) grad log p(v)] from the weighted sampled-token score.
The Qwen4-shaped fixture covers routed experts only, using synthetic router
scores, teacher-forced token IDs and a 128-token head.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F

from rl_engine.models.qwen4.spec import OFFICIAL_FINGERPRINT
from rl_engine.moe.mx_format import mx_dequantize, mx_quantize
from rl_engine.reference.logprob.logp import NativeLogpOp
from rl_engine.reference.loss.grpo_loss import NativeGRPOLossOp

# Reference recipe: verl PR #8825, examples/grpo_trainer/run_qwen3_8_flash_next_veomni.sh.
_VERL_REFERENCE_COMMIT = "64aef647d08113b2dc3643624ec916dbf025926d"
_TIS_CAP = 2.0
_LOG_RATIO_BOUND = 20.0


def compare_raw(train, rollout):
    """Compare aligned active FP32 selected scores, including signed zero."""
    if (
        train.shape != rollout.shape
        or train.dtype != torch.float32
        or rollout.dtype != torch.float32
    ):
        raise ValueError("Expected aligned FP32 selected log probabilities")
    if not train.numel() or not (train.isfinite().all() and rollout.isfinite().all()):
        raise ValueError("Expected finite active selected log probabilities")
    mismatches = (
        train.contiguous().view(torch.int32) != rollout.contiguous().view(torch.int32)
    ).flatten()
    indices = mismatches.nonzero()
    return {
        "bit_mismatches": indices.numel(),
        "first_mismatch_active_index": indices[0].item() if indices.numel() else None,
        "max_abs_dlogp": (train - rollout).abs().max().item(),
    }


def _reinforce(
    train, rollout, train_selected, rollout_selected, advantage, *, token_is, score_centering
):
    advantage = advantage.detach()
    weight = 1.0
    if token_is:
        log_ratio = train_selected.detach() - rollout_selected.detach()
        weight = log_ratio.clamp(-_LOG_RATIO_BOUND, _LOG_RATIO_BOUND).exp().clamp_max(_TIS_CAP)
    terms = -advantage * weight * train_selected
    if score_centering:
        log_p = train.float().log_softmax(-1)
        with torch.no_grad():
            log_q = rollout.float().log_softmax(-1)
            q = log_q.exp()
            # The pinned centering helper applies the cap per action without the
            # sampled-token log-ratio safety clamp.
            weighted_q = q * (log_p - log_q).exp().clamp_max(_TIS_CAP) if token_is else q
            # Center against E_q[w(v) grad log p(v)], with w inside the expectation.
            residual = weighted_q - weighted_q.sum(-1, keepdim=True) * log_p.exp()
        correction = (residual * log_p).sum(-1)
        terms = terms + advantage * correction
    return terms.mean()


def run_ablation(train, rollout, actions, mask, rewards, *, samples_per_prompt):
    """Hold active rows fixed and return independent parity, loss and logit-gradient metrics."""
    if train.ndim != 3 or train.shape != rollout.shape or train.shape[:2] != mask.shape:
        raise ValueError("Expected aligned [batch, tokens, vocab] logits and [batch, tokens] mask")
    if actions.shape != mask.shape or rewards.numel() != train.shape[0]:
        raise ValueError("Expected one action per token and one reward per response")
    active = mask.bool()
    if not active.any():
        raise ValueError("Expected at least one active token")
    if actions.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected integer action IDs")
    token_ids = actions[active]
    if ((token_ids < 0) | (token_ids >= train.shape[-1])).any():
        raise ValueError("Active action ID outside vocabulary")
    # Differentiate at the FP32 scoring boundary even for lower-precision inputs.
    train_rows = train[active].detach().float().requires_grad_()
    rollout_rows = rollout[active].detach().float()
    if not (train_rows.isfinite().all() and rollout_rows.isfinite().all()):
        raise ValueError("Expected finite active logits for full-vocabulary score centering")
    selected = NativeLogpOp().apply_fp32
    train_selected = selected(train_rows, token_ids)
    rollout_selected = selected(rollout_rows, token_ids)
    train_before = train_selected.detach().clone()
    rollout_before = rollout_selected.clone()

    def raw_report(p, q):
        report = compare_raw(p, q)
        index = report["first_mismatch_active_index"]
        if index is not None:
            report["first_mismatch_position"] = active.nonzero()[index].tolist()
        return report

    before = raw_report(train_before, rollout_before)
    grpo = NativeGRPOLossOp()
    advantages = grpo.group_advantages(rewards, samples_per_prompt=samples_per_prompt)
    advantages = grpo.expand_advantages(advantages, active)[active]

    rows = []
    for token_is, score_centering in ((False, False), (True, False), (False, True), (True, True)):
        loss = _reinforce(
            train_rows,
            rollout_rows,
            train_selected,
            rollout_selected,
            advantages,
            token_is=token_is,
            score_centering=score_centering,
        )
        (gradient,) = torch.autograd.grad(
            loss, train_rows, retain_graph=not (token_is and score_centering)
        )
        after = raw_report(train_selected.detach(), rollout_selected)
        if (
            compare_raw(train_before, train_selected.detach())["bit_mismatches"]
            or compare_raw(rollout_before, rollout_selected)["bit_mismatches"]
        ):
            raise RuntimeError("Rollout correction modified raw selected log probabilities")
        if not (loss.isfinite() and gradient.isfinite().all()):
            raise ValueError("Expected a finite loss and logit gradient")
        if not (token_is or score_centering):
            baseline = gradient
            baseline_norm = baseline.norm().item()
        gradient_delta = (gradient - baseline).norm().item()
        rows.append(
            {
                "token_is": token_is,
                "score_centering": score_centering,
                "raw_after": after,
                "loss": loss.item(),
                "logit_gradient_delta_l2": gradient_delta,
                "relative_logit_gradient_delta": (
                    gradient_delta / baseline_norm if baseline_norm else None
                ),
            }
        )
    return {"active_tokens": train_rows.shape[0], "raw_before": before, "rows": rows}


def _synthetic_logits(seed, device, qwen4_expert_shape):
    hidden, intermediate, experts, top_k = 64, 64, 4, 2
    if qwen4_expert_shape:
        hidden = OFFICIAL_FINGERPRINT["hidden_size"]
        intermediate = OFFICIAL_FINGERPRINT["moe_intermediate_size"]
        experts = OFFICIAL_FINGERPRINT["num_experts"]
        top_k = OFFICIAL_FINGERPRINT["num_experts_per_tok"]
    generator = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(shape, generator=generator).to(device)

    inputs = rand(8, 12, hidden)
    head = rand(hidden, 128) / hidden**0.5
    mask = torch.arange(12, device=device)[None, :] < torch.arange(5, 13, device=device)[:, None]
    scores, routes = rand(8, 12, experts).topk(top_k)
    gates = inputs.new_zeros((*mask.shape, experts)).scatter_(-1, routes, scores.softmax(-1))
    active_experts = routes[mask].unique(sorted=True).tolist()
    train_hidden, bf16_hidden, rollout_hidden = inputs.clone(), inputs.clone(), inputs.clone()
    # Stream one expert at a time, in the same accumulation order for each arm.
    for expert in active_experts:
        # Linear weights use [output, input], so MX blocks span the reduction axis.
        weights = [
            (rand(out, width) / width**0.5).bfloat16()
            for out, width in (
                (intermediate, hidden),
                (intermediate, hidden),
                (hidden, intermediate),
            )
        ]
        routed = mask & (gates[..., expert] != 0)
        tokens = inputs[routed]
        route_weight = gates[..., expert][routed].unsqueeze(-1)
        bf16_weights = [w.float() for w in weights]
        mx_weights = [mx_dequantize(mx_quantize(w, "e4m3")) for w in weights]
        for output, matrices in (
            (train_hidden, bf16_weights),
            (bf16_hidden, bf16_weights),
            (rollout_hidden, mx_weights),
        ):
            gate, up, down = matrices
            output[routed] += route_weight * F.linear(
                F.silu(F.linear(tokens, gate)) * F.linear(tokens, up), down
            )
    train, bf16, rollout = train_hidden @ head, bf16_hidden @ head, rollout_hidden @ head
    actions = torch.randint(head.shape[-1], (8, 12), generator=generator).to(device)
    rewards = torch.tensor([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0], device=device)
    shape = {
        "hidden_size": hidden,
        "expert_intermediate_size": intermediate,
        "routed_experts": experts,
        "experts_per_token": top_k,
        "experts_exercised": len(active_experts),
        "vocab_size": head.shape[-1],
    }
    return train, bf16, rollout, actions, mask, rewards, shape


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument(
        "--qwen4-expert-shape",
        action="store_true",
        help="use Qwen4 routed expert dimensions and a synthetic 128-token output head",
    )
    args = parser.parse_args()
    if args.device == "cuda" and (torch.version.cuda is None or not torch.cuda.is_available()):
        parser.error("--device cuda requires CUDA-enabled PyTorch and a visible NVIDIA GPU")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    train, bf16, rollout, actions, mask, rewards, shape = _synthetic_logits(
        args.seed,
        args.device,
        args.qwen4_expert_shape,
    )
    repo = Path(__file__).resolve().parents[3]
    result = {
        "synthetic": True,
        "fixture": "qwen4_expert_shape" if args.qwen4_expert_shape else "toy_moe",
        "shape": shape,
        "seed": args.seed,
        "valid_tokens_per_response": mask.sum(-1).tolist(),
        "device": args.device,
        "hardware": torch.cuda.get_device_name() if args.device == "cuda" else platform.platform(),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda if args.device == "cuda" else None,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "verl_reference_commit": _VERL_REFERENCE_COMMIT,
        "commit": subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip(),
        "working_tree_dirty": bool(
            subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"])
        ),
        "backend": "PyTorch reference",
        "precision": "BF16 weights vs block-32 E4M3/E8M0 round trip; FP32 matmuls and scoring",
        "bf16_control": run_ablation(train, bf16, actions, mask, rewards, samples_per_prompt=4),
        "mxfp8_round_trip": run_ablation(
            train, rollout, actions, mask, rewards, samples_per_prompt=4
        ),
    }
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["bf16_control"]["raw_before"]["bit_mismatches"]:
        raise SystemExit("BF16 control failed: expected zero raw selected-token bit mismatches")


if __name__ == "__main__":
    main()
