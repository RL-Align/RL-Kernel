# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Independent Hy4.1-flash LoRA scores: Transformers' model with a plain ``B(Ax)``.

Runs in its own process, with a Transformers that has ``hy_v4_flash``
(huggingface/transformers PR 50903) first on ``PYTHONPATH``; vLLM and RL-Kernel's kernels are
not imported. Each adapter stays unmerged: the delta is computed beside the base projection.
Everything runs in FP32: in BF16 the shrunk random model turns rounding alone into a mean
log-prob change of about 0.1. With several GPUs the layers are spread over them (needs
``accelerate``); the released weights take about 880 GB in FP32.

    python tests/helpers/hy41_flash_reference.py CHECKPOINT_VL JOBS.json OUT.json

``JOBS.json`` lists ``{"adapter": dir | null, "token_ids": [...]}``; ``OUT.json`` gets, per job,
the FP32 log-prob of every token after the first.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

# release name -> Transformers name, for the adapted modules
_RENAMES = (
    (".self_attn.linear_gate", ".self_attn.gate_proj"),
    (".mlp.routed_expert_down_proj", ".mlp.pre_expert_proj"),
    (".mlp.routed_expert_up_proj", ".mlp.post_expert_proj"),
)


def load_adapter(root: str, gain: float = 1.0, bf16: bool = False) -> dict[str, tuple]:
    path = pathlib.Path(root)
    config = json.loads((path / "adapter_config.json").read_text())
    tensors = load_file(path / "adapter_model.safetensors")
    out = {}
    for key, a in tensors.items():
        if key.endswith(".lora_A.weight"):
            name = key.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
            b = tensors[key.replace(".lora_A.", ".lora_B.")]
            for old, new in _RENAMES:
                name = name.replace(old, new)
            if bf16:  # as vLLM stores them
                a, b = a.bfloat16().float(), b.bfloat16().float()
            out[name] = (a, b, gain * config["lora_alpha"] / config["r"])
    return out


def attach(text_model, adapter, dtype) -> list:
    """Hook every adapted module; returns the undo callables."""
    undo, experts = [], {}
    for name, (a, b, scale) in adapter.items():
        match = re.fullmatch(r"model\.(layers\.\d+\.mlp\.experts)\.(\d+)\.(\w+)", name)
        module = text_model.get_submodule(match[1] if match else name.removeprefix("model."))
        device = next(module.parameters()).device
        a, b = a.to(device, dtype), b.to(device, dtype) * scale
        if match:
            experts.setdefault(match[1], {})[int(match[2]), match[3]] = (a, b)
            continue

        def hook(module, args, output, a=a, b=b):
            return output + F.linear(F.linear(args[0], a), b)

        undo.append(module.register_forward_hook(hook).remove)
    for name, table in experts.items():
        module = text_model.get_submodule(name)
        module.forward = _expert_forward(module, table)
        undo.append(lambda module=module: module.__dict__.pop("forward"))
    return undo


def _expert_forward(module, table):
    def project(x, weight, expert, leaf):
        a, b = table[expert, leaf]
        return F.linear(x, weight) + F.linear(F.linear(x, a), b)

    def forward(hidden, top_k_index, top_k_weights):
        out = torch.zeros_like(hidden)
        limit = module.swiglu_limit
        for e in top_k_index.unique().tolist():
            token, pos = torch.where(top_k_index == e)
            x = hidden[token]
            gate_w, up_w = module.gate_up_proj[e].chunk(2, dim=0)
            gate = project(x, gate_w, e, "gate_proj").clamp(max=limit)
            up = project(x, up_w, e, "up_proj").clamp(min=-limit, max=limit)
            y = project(F.silu(gate) * up, module.down_proj[e], e, "down_proj")
            out.index_add_(0, token, (y * top_k_weights[token, pos, None]).to(out.dtype))
        return out

    return forward


@torch.no_grad()
def score(model, token_ids) -> list[float]:
    ids = torch.tensor([token_ids], device=model.get_input_embeddings().weight.device)
    logits = model(input_ids=ids, use_cache=False).logits[0, :-1].float()
    return logits.log_softmax(-1).gather(1, ids[0, 1:, None].to(logits.device))[:, 0].tolist()


def main(checkpoint: str, jobs_path: str, out_path: str) -> None:
    from transformers.models.hy_v4_flash import HYV4FlashForConditionalGeneration

    spread = {"device_map": "auto"} if torch.cuda.device_count() > 1 else {}
    model, info = HYV4FlashForConditionalGeneration.from_pretrained(
        checkpoint,
        dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
        **spread,
    )
    missing = [k for k in info["missing_keys"] if "vision_tower" not in k and "merger" not in k]
    if missing or info["unexpected_keys"] or info["mismatched_keys"]:
        raise RuntimeError(f"checkpoint does not fit: {missing} {info}")
    if not spread:
        model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    text = model.model.language_model
    results = []
    for job in json.loads(pathlib.Path(jobs_path).read_text()):
        undo = []
        if job["adapter"]:
            undo = attach(
                text,
                load_adapter(job["adapter"], job.get("gain", 1.0), job.get("bf16", False)),
                torch.float32,
            )
        results.append(score(model, job["token_ids"]))
        for restore in undo:
            restore()
    pathlib.Path(out_path).write_text(json.dumps(results))


if __name__ == "__main__":
    main(*sys.argv[1:4])
