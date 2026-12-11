# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Check the strict MoE layer inside a real Megatron-core ``MoELayer`` (#872 task 25, P4).

Builds one MoE layer per expert implementation (TE grouped MLP and the local SequentialMLP)
from Megatron's own layer specs, on one GPU, with ``patch_megatron_moe_strict`` installed,
and reports:

* ``bound_ok``: every layer was bound when it was built;
* ``shared_ok``: the patched forward equals ``strict_moe_forward`` on the layer's own
  parameters bit for bit (the function the vLLM binding calls);
* ``native_close``: per-token distance to Megatron's native forward (layout sanity: gate/up
  order, fc1/fc2, router); rows whose top-k sets differ are counted, not gated;
* ``grads_run_to_run``: input and parameter gradients are bitwise equal across two runs;
* ``recompute_ok``: with Megatron's selective MoE recompute, output and gradients equal the
  plain run bit for bit;
* ``replay_ok``: Megatron ``RouterReplay`` RECORD stores the strict ids, and REPLAY_FORWARD
  with rolled ids equals ``strict_moe_forward(..., replay_ids=...)``;
* ``row_invariant``: each row is unchanged when the batch around it changes.

With Miles importable (Miles-patched Megatron), ``miles`` repeats R3 through Miles' own
``routing_replay_manager`` on a layer built while it is enabled:

* ``registered``: the router registered a Miles replay stream;
* ``record_ok``: stage ``record`` stores the strict ids and returns the strict output;
* ``replay_forward_ok``: stage ``replay_forward`` with rolled ids, and with a padding row
  (all ``-1``), equals ``strict_moe_forward`` on Miles' padded ids, and takes precedence over
  Megatron's ``RouterReplay`` on the same router;
* ``native_replay_close``: Megatron's native forward replaying the same entry stays within
  BF16 rounding of the strict output;
* ``replay_backward_ok``: stage ``replay_backward`` (Miles' training stage), with Miles' CI
  overlap check on, pops in order, gives the strict output, and two training runs give the
  same output and gradients bit for bit.

Off Hopper set ``RL_KERNEL_STRICT_MOE_DRY_RUN=1`` (router contract not checked).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from pathlib import Path
from typing import Any

H, F, E, K, FFN = 256, 128, 16, 4, 512


def _init_distributed() -> None:
    import torch

    if torch.distributed.is_initialized():
        return
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", str(port))
    torch.distributed.init_process_group("nccl", rank=0, world_size=1)
    from megatron.core import parallel_state

    parallel_state.initialize_model_parallel(1, 1)
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    model_parallel_cuda_manual_seed(1234)


def _config(grouped: bool, **overrides: Any) -> Any:
    import torch
    from megatron.core.transformer.transformer_config import TransformerConfig

    kwargs: dict[str, Any] = dict(
        num_layers=1,
        hidden_size=H,
        ffn_hidden_size=FFN,
        num_attention_heads=4,
        num_moe_experts=E,
        moe_router_topk=K,
        moe_ffn_hidden_size=F,
        moe_grouped_gemm=grouped,
        moe_router_pre_softmax=False,
        moe_router_dtype="fp32",
        moe_aux_loss_coeff=0.0,
        moe_router_load_balancing_type="none",
        moe_token_dispatcher_type="alltoall",
        moe_enable_routing_replay=True,
        gated_linear_unit=True,
        activation_func=torch.nn.functional.silu,
        add_bias_linear=False,
        bf16=True,
        params_dtype=torch.bfloat16,
        init_method_std=0.05,
    )
    kwargs.update(overrides)
    return TransformerConfig(**kwargs)


def _moe_spec(grouped: bool) -> Any:
    from megatron.core.models.gpt import gpt_layer_specs as specs

    if grouped:
        layer = specs.get_gpt_layer_with_transformer_engine_spec(
            num_experts=E, moe_grouped_gemm=True
        )
    else:
        layer = specs.get_gpt_layer_local_spec(num_experts=E, moe_grouped_gemm=False)
    return layer.submodules.mlp


def _build(grouped: bool, **overrides: Any) -> Any:
    import torch
    from megatron.core.transformer.spec_utils import ModuleSpec, build_module

    torch.manual_seed(7)
    spec = _moe_spec(grouped)
    config = _config(grouped, **overrides)
    if isinstance(spec, ModuleSpec):
        layer = build_module(spec, config=config)
    else:  # Megatron-core >= 0.19 layer specs hold builders (functools.partial)
        layer = spec(config=config)
    return layer.cuda()


def _bits(t: Any) -> Any:
    import torch

    t = t.detach().contiguous()
    return t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32)


def _same(a: Any, b: Any) -> bool:
    import torch

    return a.shape == b.shape and bool(torch.equal(_bits(a), _bits(b)))


def _run(layer: Any, hidden: Any, grad: Any) -> tuple[Any, Any, dict[str, Any]]:
    layer.zero_grad(set_to_none=True)
    x = hidden.clone().requires_grad_(True)
    out, bias = layer(x)
    assert bias is None
    out.backward(grad)
    grads = {n: p.grad.detach().clone() for n, p in layer.named_parameters() if p.grad is not None}
    return out.detach(), x.grad.detach(), grads


def check_one(grouped: bool) -> dict[str, Any]:
    import torch

    from rl_engine.backends.cuda.moe.strict_moe import strict_moe_forward
    from rl_engine.integrations.engines.train.megatron import moe as mg_moe

    report: dict[str, Any] = {"experts": "te_grouped" if grouped else "sequential"}
    operator = mg_moe.patch_megatron_moe_strict()
    before = operator.bound_layers
    layer = _build(grouped)
    layer.train()
    report["experts_class"] = type(layer.experts).__name__
    report["bound_ok"] = operator.bound_layers == before + 1
    spec = mg_moe.spec_from_config(layer.config)

    gen = torch.Generator().manual_seed(11)
    hidden = (torch.randn(64, 2, H, generator=gen) * 0.5).bfloat16().cuda()  # [S, B, H]
    grad = torch.randn(64, 2, H, generator=gen).bfloat16().cuda()

    out, dx, grads = _run(layer, hidden, grad)
    w13, w2 = mg_moe.expert_weights(layer.experts, E)
    ref = strict_moe_forward(hidden.view(-1, H), layer.router.weight, w13, w2, spec)
    report["shared_ok"] = _same(out.view(-1, H), ref.hidden)

    out2, dx2, grads2 = _run(layer, hidden, grad)
    report["grads_run_to_run"] = (
        _same(out2, out)
        and _same(dx2, dx)
        and grads.keys() == grads2.keys()
        and all(_same(grads[n], grads2[n]) for n in grads)
    )
    report["grad_params"] = len(grads)

    # Megatron's native forward on the same parameters (layout sanity).
    original_forward = getattr(type(layer), mg_moe._PATCH_MARKER)[1]
    with torch.no_grad():
        native, _ = original_forward(layer, hidden)
        native_logits = hidden.view(-1, H).float() @ layer.router.weight.float().t()
        native_ids = torch.topk(native_logits, K, dim=-1).indices.sort(-1).values
    same_route = (native_ids == ref.topk_ids.sort(-1).values).all(-1)
    diff = (native.view(-1, H).float() - out.view(-1, H).float()).abs().amax(-1)
    scale = native.view(-1, H).float().abs().amax(-1).clamp_min(1e-6)
    rel = diff / scale
    report["native"] = {
        "rows": int(rel.numel()),
        "rows_same_route": int(same_route.sum()),
        "max_rel_same_route": float(rel[same_route].max()) if same_route.any() else None,
        "max_abs_same_route": float(diff[same_route].max()) if same_route.any() else None,
    }
    report["native_close"] = bool(same_route.sum() >= 0.9 * rel.numel()) and bool(
        (rel[same_route] < 2e-2).all()
    )

    # Selective MoE recompute: same output and gradients.
    recompute = _build(grouped, recompute_granularity="selective", recompute_modules=["moe"])
    recompute.load_state_dict(layer.state_dict())
    recompute.train()
    report["moe_layer_recompute"] = bool(getattr(recompute, "moe_layer_recompute", False))
    out3, dx3, grads3 = _run(recompute, hidden, grad)
    report["recompute_ok"] = (
        report["moe_layer_recompute"]
        and _same(out3, out)
        and _same(dx3, dx)
        and all(_same(grads3[n], grads[n]) for n in grads)
    )

    # Megatron RouterReplay (R3): RECORD then REPLAY_FORWARD.
    from megatron.core.transformer.moe.router_replay import RouterReplayAction

    replay = layer.router.router_replay
    report["router_replay_present"] = replay is not None
    if replay is not None:
        replay.clear_indices()
        replay.set_router_replay_action(RouterReplayAction.RECORD)
        with torch.no_grad():
            recorded_out, _ = layer(hidden)
        recorded = replay.get_recorded_indices()
        rolled = torch.roll(ref.topk_ids, shifts=1, dims=0)
        replay.clear_indices()
        replay.set_target_indices(rolled)
        replay.set_router_replay_action(RouterReplayAction.REPLAY_FORWARD)
        with torch.no_grad():
            replayed_out, _ = layer(hidden)
        expected = strict_moe_forward(
            hidden.view(-1, H), layer.router.weight, w13, w2, spec, replay_ids=rolled
        ).hidden
        replay.clear_router_replay_action()
        replay.clear_indices()
        report["replay_ok"] = (
            recorded is not None
            and torch.equal(recorded, ref.topk_ids)
            and _same(recorded_out.view(-1, H), ref.hidden)
            and _same(replayed_out.view(-1, H), expected)
        )
    else:
        report["replay_ok"] = False

    # Row invariance: rows 0..7 alone vs inside the batch vs batch reversed.
    with torch.no_grad():
        flat = hidden.view(-1, H)
        alone, _ = layer(flat[:8].view(8, 1, H))
        rev, _ = layer(flat.flip(0).view(-1, 1, H))
    report["row_invariant"] = _same(alone.view(-1, H), out.view(-1, H)[:8]) and _same(
        rev.view(-1, H).flip(0), out.view(-1, H)
    )
    keys = (
        "bound_ok",
        "shared_ok",
        "grads_run_to_run",
        "native_close",
        "recompute_ok",
        "replay_ok",
        "row_invariant",
    )
    report["pass"] = all(bool(report[k]) for k in keys)
    return report


def check_miles(grouped: bool) -> dict[str, Any]:
    import torch
    from miles.utils import replay_base

    from rl_engine.backends.cuda.moe.strict_moe import strict_moe_forward
    from rl_engine.integrations.engines.train.megatron import moe as mg_moe

    manager = replay_base.routing_replay_manager
    saved = (manager.enabled, manager.stage, manager.enable_check_replay_result)
    report: dict[str, Any] = {"experts": "te_grouped" if grouped else "sequential"}
    operator = mg_moe.patch_megatron_moe_strict()
    manager.enabled = True
    try:
        layer = _build(grouped)
        layer.train()
        replay = getattr(layer.router, "routing_replay", None)
        report["registered"] = replay is not None
        spec = mg_moe.spec_from_config(layer.config)
        gen = torch.Generator().manual_seed(13)
        hidden = (torch.randn(64, 2, H, generator=gen) * 0.5).bfloat16().cuda()
        grad = torch.randn(64, 2, H, generator=gen).bfloat16().cuda()
        flat = hidden.view(-1, H)
        w13, w2 = mg_moe.expert_weights(layer.experts, E)
        with torch.no_grad():
            own = strict_moe_forward(flat, layer.router.weight, w13, w2, spec)

            manager.clear_all()
            manager.stage = "record"
            recorded_out, _ = layer(hidden)
            recorded = replay.top_indices_list[-1] if replay is not None else None
            report["record_ok"] = (
                recorded is not None
                and torch.equal(recorded.cpu(), own.topk_ids.cpu())
                and _same(recorded_out.view(-1, H), own.hidden)
            )

            rolled = torch.roll(own.topk_ids, shifts=1, dims=0)
            padded = rolled.clone()
            padded[3] = -1
            manager.clear_all()
            for ids in (rolled, padded):
                replay.record(ids)
            manager.stage = "replay_forward"
            got = [layer(hidden)[0].view(-1, H) for _ in range(2)]
            want = [
                strict_moe_forward(
                    flat,
                    layer.router.weight,
                    w13,
                    w2,
                    spec,
                    replay_ids=manager.fill_replay_padding(ids, E),
                ).hidden
                for ids in (rolled, padded)
            ]
            report["replay_forward_ok"] = all(_same(g, w) for g, w in zip(got, want))

            manager.clear_all_forward()
            original_forward = getattr(type(layer), mg_moe._PATCH_MARKER)[1]
            native, _ = original_forward(layer, hidden)
            diff = (native.view(-1, H).float() - got[0].float()).abs().amax(-1)
            rel = diff / native.view(-1, H).float().abs().amax(-1).clamp_min(1e-6)
            report["native_replay"] = {"max_rel": float(rel.max()), "max_abs": float(diff.max())}
            report["native_replay_close"] = bool((rel < 2e-2).all())

        manager.clear_all()
        for _ in range(2):
            replay.record(own.topk_ids)
        manager.stage = "replay_backward"
        manager.enable_check_replay_result = True
        checked = operator.checked_calls
        out1, dx1, g1 = _run(layer, hidden, grad)
        out2, dx2, g2 = _run(layer, hidden, grad)
        report["checked_calls"] = operator.checked_calls - checked
        report["replay_backward_ok"] = (
            replay.backward_index == 2
            and report["checked_calls"] == 2
            and _same(out1.view(-1, H), own.hidden)
            and _same(out2, out1)
            and _same(dx2, dx1)
            and g1.keys() == g2.keys()
            and all(_same(g1[n], g2[n]) for n in g1)
        )
        report["provenance"] = {
            k: operator.provenance[k] for k in ("replayed_calls", "recorded_calls", "checked_calls")
        }
    finally:
        manager.clear_all()
        manager.enabled, manager.stage, manager.enable_check_replay_result = saved
    keys = (
        "registered",
        "record_ok",
        "replay_forward_ok",
        "native_replay_close",
        "replay_backward_ok",
    )
    report["pass"] = all(bool(report.get(k)) for k in keys)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--experts", default="te_grouped,sequential")
    args = parser.parse_args(argv)

    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    report: dict[str, Any] = {"argv": sys.argv[1:]}
    try:
        _init_distributed()
        import megatron.core

        from rl_engine.backends.cuda.moe.strict_moe import strict_moe_provenance

        report.update(
            torch=torch.__version__,
            megatron_core=getattr(megatron.core, "__version__", None),
            gpu=torch.cuda.get_device_name(),
            capability=list(torch.cuda.get_device_capability()),
            provenance=strict_moe_provenance(),
            git_sha=os.environ.get("RLK_GIT_SHA"),
        )
        kinds = args.experts.split(",")
        report["layers"] = [check_one(kind == "te_grouped") for kind in kinds]
        report["pass"] = all(layer["pass"] for layer in report["layers"])
        try:
            import miles.utils.replay_base  # noqa: F401
        except ImportError:
            report["miles"] = None  # not the Miles-patched Megatron
        else:
            report["miles"] = [check_miles(kind == "te_grouped") for kind in kinds]
            report["pass"] = report["pass"] and all(m["pass"] for m in report["miles"])
    except Exception as exc:  # report, do not hide
        import traceback

        report["error"] = repr(exc)
        report["traceback"] = traceback.format_exc()
        report["pass"] = False
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    print(json.dumps({"pass": report["pass"], "error": report.get("error")}))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
