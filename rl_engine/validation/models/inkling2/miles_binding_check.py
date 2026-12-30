# SPDX-License-Identifier: Apache-2.0
"""INK-56: one-GPU check that the strict Miles model equals ``forward_full`` bit for bit.

Runs inside the Miles image (needs ``miles`` and ``torchtitan``). Builds the
Miles TorchTitan Inkling2 model through the RL-Kernel model package in strict
mode (``RL_KERNEL_INKLING2_STRICT=1``), with the dtypes FSDP2's
mixed-precision policies give the trainer forward (BF16 parameters, FP32
residual queries), and the framework-free strict model from the same
checkpoint. For packed token sequences it compares

* the trainer path: Miles model logits -> the strict selected logprob that
  Miles' scoring layouts are re-pointed at (``ARITH=v3``: hidden rows -> the head's
  fused ``lm_head_logprob_tc``), against
* ``StrictInkling2Model.forward_full(..., targets=...)``.

With ``--grad`` it also runs the trainer path with autograd and Miles'
per-visit activation checkpointing, back-propagates, and checks that the
logprob bits do not depend on grad mode and that all gradients are finite.

``--tiny`` uses Miles' shrunk test geometry with random weights (seconds);
otherwise ``--checkpoint`` and ``--tokens-from`` (a ``rollout_data/<id>.pt``)
give the real model and real sequences.
"""

import argparse
import json
import os
import time

import torch


def _trainer_dtypes(model) -> None:
    """BF16 parameters, FP32 residual queries; buffers untouched (as under FSDP2)."""
    queries = {id(p) for m in _query_modules(model) for p in m.parameters()}
    with torch.no_grad():
        for p in model.parameters():
            if id(p) not in queries:
                p.data = p.data.to(torch.bfloat16)


def _query_modules(model):
    mods = [model.output_query, model.loop_queries]
    for block in model.layers.values():
        mods += [block.mlp_query, block.attn_query]
    return [m for m in mods if m is not None]


def _tiny_checkpoint(directory: str) -> str:
    """Miles' tiny test config + random weights saved in checkpoint (HF) layout."""
    from pathlib import Path

    from safetensors.torch import save_file

    from tests.fast.backends.inkling2_tiny import random_model, write_checkpoint_config

    os.environ["RL_KERNEL_INKLING2_TRAIN_MODE"] = "passthrough"
    config, model = random_model(Path(directory))
    adapter = type(model).state_dict_adapter_cls(config, None)
    hf = {
        k: v.detach().to(torch.bfloat16).contiguous()
        for k, v in adapter.to_hf(model.state_dict()).items()
    }
    shard = "model-00001-of-00001.safetensors"  # TorchTitan's adapter reads the shard number
    save_file(hf, os.path.join(directory, shard))
    index = {"weight_map": {k: shard for k in hf}}
    with open(os.path.join(directory, "model.safetensors.index.json"), "w") as f:
        json.dump(index, f)
    write_checkpoint_config(Path(directory))
    os.environ["RL_KERNEL_INKLING2_TRAIN_MODE"] = "strict"
    return directory


def build_miles_strict(checkpoint: str, seq_len: int):
    from miles.utils.hf_utils.config import load_hf_config
    from safetensors import safe_open
    from torchtitan.config.parallelism import ParallelismConfig

    from rl_engine.integrations.orchestrators.miles.titan_models.inkling2 import build_model_config

    os.environ["RL_KERNEL_INKLING2_TRAIN_MODE"] = "strict"
    config = build_model_config(
        "looped",
        parallelism=ParallelismConfig(),
        seq_len=seq_len,
        hf_config=load_hf_config(checkpoint),
    )
    with torch.device("meta"):
        model = config.build()
    model.to_empty(device="cuda")
    model.init_states(buffer_device=torch.device("cuda"))
    adapter = type(model).state_dict_adapter_cls(config, checkpoint)
    with open(os.path.join(checkpoint, "model.safetensors.index.json")) as f:
        files = sorted(set(json.load(f)["weight_map"].values()))
    hf = {}
    for name in files:
        with safe_open(os.path.join(checkpoint, name), framework="pt", device="cuda") as f:
            for key in f.keys():
                if adapter.from_hf_key(key) is not None:
                    hf[key] = f.get_tensor(key)
    state = adapter.from_hf(hf)
    del hf
    result = model.load_state_dict(state, strict=False)
    missing = [k for k in result.missing_keys if not k.endswith("tokens_per_expert_E")]
    if missing or result.unexpected_keys:
        raise RuntimeError(
            f"weight load: missing {missing[:8]}, unexpected {result.unexpected_keys[:8]}"
        )
    _trainer_dtypes(model)
    return model.eval()


def trainer_logprob(model, tokens, positions, targets):
    """The trainer's selected logprob; under ``ARITH=v3`` the model returns hidden rows and
    the head module scores them (``lm_head_logprob_tc``), as the patched ``PaddedRows.score``
    does for its response rows."""
    from rl_engine.integrations.orchestrators.miles.titan_models.inkling2.strict import (
        fused_head_active,
        strict_selected_logprob,
    )

    out = model(tokens, positions)
    rows = out.reshape(-1, out.shape[-1])
    if fused_head_active():
        return model.lm_head(rows, targets=targets)
    return strict_selected_logprob(rows, targets)


def sequences(args, vocab: int):
    if args.tiny:
        g = torch.Generator().manual_seed(1)
        lengths = [37, 64, 5, 90]
        return [torch.randint(0, vocab, (n,), generator=g) for n in lengths]
    samples = torch.load(args.tokens_from, weights_only=False, map_location="cpu")["samples"]
    return [torch.tensor(s["tokens"], dtype=torch.long) for s in samples[: args.samples]]


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--checkpoint")
    p.add_argument("--tokens-from")
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--pack", type=int, default=2)
    p.add_argument("--grad", action="store_true")
    p.add_argument("--workdir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.workdir, exist_ok=True)
    from rl_engine.integrations.common.inkling2_strict_env import pin_ptxas

    pin_ptxas()  # before the first kernel compiles: both models use the trainer's ptxas
    checkpoint = _tiny_checkpoint(a.workdir) if a.tiny else a.checkpoint

    from rl_engine.integrations.orchestrators.miles.titan_models.inkling2 import strict as binding
    from rl_engine.models.inkling2.strict import StrictInkling2Model, load_hf_weights

    seqs_all = sequences(a, vocab=200058 if not a.tiny else 120)
    seq_len = max(
        sum(len(s) for s in seqs_all[i : i + a.pack]) for i in range(0, len(seqs_all), a.pack)
    )
    miles = build_miles_strict(checkpoint, seq_len)
    reference = StrictInkling2Model(load_hf_weights(checkpoint, device="cuda"))
    report = {
        "checkpoint": checkpoint,
        "ops": dict(binding.STRICT_OPS),
        "ptxas": dict(binding.PTXAS),
        "calls": [],
    }
    t0 = time.time()
    for start in range(0, len(seqs_all), a.pack):
        seqs = seqs_all[start : start + a.pack]
        flat = torch.cat(seqs).cuda()
        positions = torch.cat([torch.arange(len(s)) for s in seqs]).cuda()
        targets = torch.full_like(flat, -100)
        off = 0
        for s in seqs:
            targets[off : off + len(s) - 1] = s[1:].cuda()
            off += len(s)
        with torch.no_grad():
            got = trainer_logprob(miles, flat, positions, targets).float()
            want = reference.forward_full(flat, positions, targets=targets).logprob.float()
        call = {
            "lengths": [len(s) for s in seqs],
            "tokens": int((targets != -100).sum()),
            "bit_mismatches": int((got.view(torch.int32) != want.view(torch.int32)).sum()),
            "max_abs": float((got - want).abs().max()),
        }
        if a.grad:
            miles.train()
            graded = trainer_logprob(miles, flat, positions, targets)
            (graded * (targets != -100)).sum().backward()
            miles.eval()
            grads = [q.grad for q in miles.parameters() if q.grad is not None]
            call["grad_mode_bit_mismatches"] = int(
                (graded.detach().float().view(torch.int32) != got.view(torch.int32)).sum()
            )
            call["grad_tensors"] = len(grads)
            call["grad_nonfinite"] = int(sum((~torch.isfinite(g)).sum() for g in grads))
            miles.zero_grad(set_to_none=True)
        report["calls"].append(call)
        print(json.dumps(call), flush=True)
    report["seconds"] = time.time() - t0
    report["bit_mismatches"] = sum(c["bit_mismatches"] for c in report["calls"])
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: report[k] for k in ("bit_mismatches", "seconds")}))


if __name__ == "__main__":
    main()
