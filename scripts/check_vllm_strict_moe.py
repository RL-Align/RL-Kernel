# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Run a tiny Qwen3-MoE through a real vLLM engine with the strict MoE layer installed.

Builds a random-weight Qwen3-MoE checkpoint (``--make-model``), then, in one process per
mode (``--mode eager`` or ``--mode compiled``), installs ``patch_qwen3_moe_strict`` and
runs greedy generation with vLLM's in-process engine. Checks:

* ``bound_layers`` equals the number of MoE layers (every block took the strict path);
* eager mode: forward hooks capture each MoE block's input and output during a prefill;
  ``strict_moe_forward`` recomputed on the captured input with the block's weights (the
  training-side call) must give the same output bits;
* both modes: generation completes; the generated token ids are written out, so eager and
  compiled (torch.compile + CUDA graphs) runs can be compared (recorded, not gated: the
  rest of the model is vLLM's native code).

With ``--routed-experts`` the engine starts with ``enable_return_routed_experts`` and runs
one prompt per ``generate`` call. Checks, both modes: every completion carries
``routed_experts`` of shape ``[prompt + generated - 1, layers, top_k]`` with ``top_k``
distinct ids per row. Eager mode also checks that the rows equal the strict ``topk_ids``
recomputed from the hooked block inputs, in token order (prefill rows, then one row per
decode step), i.e. vLLM returns the route the strict layer used.

Off Hopper set ``RL_KERNEL_STRICT_MOE_DRY_RUN=1`` (router contract not checked).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TINY = {
    "vocab_size": 1024,
    "hidden_size": 256,
    "intermediate_size": 512,
    "moe_intermediate_size": 128,
    "num_experts": 16,
    "num_experts_per_tok": 4,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "max_position_embeddings": 2048,
    "norm_topk_prob": True,
    "decoder_sparse_step": 1,
    "mlp_only_layers": [],
    "tie_word_embeddings": False,
}


def model_shape(model: Path) -> dict[str, Any]:
    """The MoE shape of ``model`` (its ``config.json``), so the check also runs on real models."""

    config = json.loads((model / "config.json").read_text())
    return {key: config[key] for key in TINY if key in config}


def make_model(path: Path) -> None:
    import torch
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    torch.manual_seed(872)
    config = Qwen3MoeConfig(**TINY, torch_dtype="bfloat16")
    model = Qwen3MoeForCausalLM(config).to(torch.bfloat16)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" not in name:
                param.normal_(0.0, 0.05)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path, safe_serialization=True)


def prompts(count: int, length: int) -> list[dict[str, Any]]:
    import torch

    gen = torch.Generator().manual_seed(7)
    # ids below the tiny vocabulary: valid, and the same prompts, on every model
    return [
        {
            "prompt_token_ids": torch.randint(
                10, TINY["vocab_size"], (length + i,), generator=gen
            ).tolist()
        }
        for i in range(count)
    ]


def run(args: argparse.Namespace) -> dict[str, Any]:
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    from rl_engine.backends.cuda.moe.strict_moe import strict_moe_forward
    from rl_engine.contracts.moe_hybrid import RouterSpec
    from rl_engine.integrations.engines.rollout.vllm import moe as vllm_moe

    operator = vllm_moe.patch_qwen3_moe_strict()
    extra: dict[str, Any] = {}
    if args.routed_experts:
        extra["enable_return_routed_experts"] = True
    llm = LLM(
        model=str(args.model),
        dtype="bfloat16",
        skip_tokenizer_init=True,
        enforce_eager=args.mode == "eager",
        gpu_memory_utilization=0.3,
        max_model_len=512,
        seed=0,
        **extra,
    )
    report: dict[str, Any] = {
        "vllm": vllm.__version__,
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "capability": list(torch.cuda.get_device_capability()),
        "mode": args.mode,
        "provenance": dict(operator.provenance),
    }
    shape = model_shape(args.model)
    report["shape"] = {
        k: shape[k] for k in ("num_hidden_layers", "num_experts", "num_experts_per_tok")
    }
    report["bound_ok"] = operator.bound_layers == shape["num_hidden_layers"]

    captures: list[tuple[str, Any, Any, Any]] = []

    def install_hooks(model: Any) -> int:
        count = 0
        for name, module in model.named_modules():
            if type(module).__name__ == "Qwen3MoeSparseMoeBlock":
                module.register_forward_hook(
                    lambda mod, inp, out, name=name: captures.append(
                        (name, mod, inp[0].detach().clone(), out.detach().clone())
                    )
                )
                count += 1
        return count

    if args.mode == "eager":
        report["hooked_blocks"] = llm.apply_model(install_hooks)
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    spec = RouterSpec(
        num_experts=shape["num_experts"],
        top_k=shape["num_experts_per_tok"],
        normalize_topk=shape["norm_topk_prob"],
    )
    if args.routed_experts:
        report["routed_experts"] = check_routed_experts(llm, params, args, captures, spec)
        report["routed_ok"] = report["routed_experts"]["pass"]
        captures.clear()  # the recompute below covers the batched run only
    outputs = llm.generate(prompts(args.prompts, args.prompt_len), params)
    tokens = [list(o.outputs[0].token_ids) for o in outputs]
    report["generated"] = tokens
    report["generated_ok"] = all(len(t) == args.max_tokens for t in tokens)

    if args.mode == "eager":
        layers: dict[str, Any] = {}
        for name, module, hidden, out in captures:
            owner = getattr(module, "_rl_kernel_strict_moe_experts")
            again = strict_moe_forward(
                hidden.view(-1, hidden.shape[-1]),
                module.gate.weight,
                owner.w13_weight,
                owner.w2_weight,
                spec,
            ).hidden.view_as(out)
            entry = layers.setdefault(name, {"calls": 0, "bitwise": True, "max_abs": 0.0})
            entry["calls"] += 1
            entry["bitwise"] &= bool(torch.equal(again.view(torch.int16), out.view(torch.int16)))
            entry["max_abs"] = max(
                entry["max_abs"], float((again.float() - out.float()).abs().max())
            )
        report["training_recompute"] = layers
        report["recompute_ok"] = bool(layers) and all(v["bitwise"] for v in layers.values())
    report["pass"] = all(
        report[key]
        for key in ("bound_ok", "generated_ok", "recompute_ok", "routed_ok")
        if key in report
    )
    return report


def _layer_index(name: str) -> int:
    parts = name.split(".")
    return int(parts[parts.index("layers") + 1])


def check_routed_experts(
    llm: Any, params: Any, args: argparse.Namespace, captures: list, spec: Any
) -> dict[str, Any]:
    """One prompt per call; compare ``routed_experts`` with the strict route (eager)."""

    import numpy as np
    import torch

    from rl_engine.backends.cuda.moe.strict_moe import strict_moe_forward

    shape = model_shape(args.model)
    layers = shape["num_hidden_layers"]
    rows: list[dict[str, Any]] = []
    for prompt in prompts(args.prompts, args.prompt_len):
        captures.clear()
        (out,) = llm.generate([prompt], params)
        completion = out.outputs[0]
        routed = getattr(completion, "routed_experts", None)
        if routed is None:
            routed = getattr(out, "routed_experts", None)
        entry: dict[str, Any] = {
            "prompt_len": len(prompt["prompt_token_ids"]),
            "generated": len(completion.token_ids),
        }
        rows.append(entry)
        if routed is None:
            entry["error"] = "no routed_experts in the output"
            continue
        routed = np.asarray(routed)
        expected_rows = entry["prompt_len"] + entry["generated"] - 1
        entry["shape"] = list(routed.shape)
        entry["dtype"] = str(routed.dtype)
        entry["shape_ok"] = routed.shape == (expected_rows, layers, spec.top_k)
        ids = routed.astype(np.int64)
        entry["ids_ok"] = bool(
            entry["shape_ok"]
            and ids.min() >= 0
            and ids.max() < spec.num_experts
            and all(len(set(r)) == spec.top_k for r in ids.reshape(-1, spec.top_k).tolist())
        )
        if args.mode != "eager":
            continue
        per_layer: dict[int, list[Any]] = {}
        for name, module, hidden, _ in captures:
            owner = getattr(module, "_rl_kernel_strict_moe_experts")
            strict_ids = strict_moe_forward(
                hidden.view(-1, hidden.shape[-1]),
                module.gate.weight,
                owner.w13_weight,
                owner.w2_weight,
                spec,
            ).topk_ids
            per_layer.setdefault(_layer_index(name), []).append(strict_ids.cpu())
        equal = []
        for layer in range(layers):
            strict = torch.cat(per_layer.get(layer, [torch.empty(0, spec.top_k)])).numpy()
            equal.append(
                strict.shape == ids[:, layer].shape and bool((strict == ids[:, layer]).all())
            )
        entry["strict_equal_per_layer"] = equal
    ok = bool(rows) and all(
        r.get("shape_ok") and r.get("ids_ok") and all(r.get("strict_equal_per_layer", [True]))
        for r in rows
    )
    return {"pass": ok, "requests": rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--make-model", action="store_true")
    parser.add_argument("--mode", choices=("eager", "compiled"))
    parser.add_argument("--prompts", type=int, default=4)
    parser.add_argument("--prompt-len", type=int, default=24)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--routed-experts", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.make_model:
        make_model(args.model)
        print(f"model written: {args.model.name}")
        return 0
    if args.mode is None or args.out is None:
        parser.error("--mode and --out are required unless --make-model")
    try:
        report = run(args)
    except Exception as exc:  # noqa: BLE001 - fail closed, keep the reason
        report = {"mode": args.mode, "pass": False, "error": f"{type(exc).__name__}: {exc}"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    print(json.dumps({k: report.get(k) for k in ("mode", "pass", "error")}))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
