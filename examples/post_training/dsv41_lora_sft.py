# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Supervised fine-tuning of DeepSeek-V4.1-Flash with attention-only LoRA.

The model is loaded by RL-Kernel's own loader (EP8 over the routed experts, MXFP4
experts resident, the Engram tables mmap-ed from the shards), the base weights are
frozen, and only the attention adapters created by ``attach_lora`` are trained.
The loss is the token-level NLL of the supervised (``assistant``) tokens, computed
from RL-Kernel's ``selected_logprob`` kernel.

One 8-GPU node, EP8::

    torchrun --nproc_per_node=8 examples/post_training/dsv41_lora_sft.py \\
        --model /path/to/DeepSeek-V4.1-Flash --data sft.jsonl \\
        --out runs/dsv41-sft --epochs 2 --global-batch 16 --lr 5e-5

Data: one JSON object per line, any of

    {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
    {"prompt": "...", "response": "..."}
    {"text": "..."}                       # supervise every token

Roles listed in ``--supervise-roles`` (default ``assistant``) are the supervised
ones. The default renderer concatenates the message contents as-is; pass
``--renderer module:function`` to use a tokenizer's own chat template. A renderer
takes the JSON row and returns ``[(text, role), ...]`` whose concatenation is the
sequence; token offsets map the pieces to the loss mask (a token that straddles a
piece boundary is supervised if any part of it lies in a supervised piece).

``--recompute device`` (default) uses the upstream activation recompute,
``--recompute cpu`` the host-offloaded variant, ``--recompute none`` disables it.

Settings used for the validated 8x H20 (95 GiB, EP8) runs:

* ``--recompute cpu`` (host-offloaded recompute, PR #1498): a 16,028-token
  forward+backward peaks at 83.3 GiB with it; ``device`` OOMs at that length.
  A 4K step with 16 synthetic rows peaks at 51.9 GiB.
* ``RL_KERNEL_DSV4_PERSIST_W8=0``: the default keeps the expanded w8 of every
  expert resident (~1 GiB/layer x 40 layers), which OOMs an H20 at 4K.
* ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` to avoid fragmentation.
* ``RL_KERNEL_CUDNN_DSA_ALLOW_UNPINNED=1`` when the installed
  ``nvidia-cudnn-frontend`` is outside the validated set (e.g. 1.26.0).
* ``RL_KERNEL_DSV4_PERSIST_W8`` / ``--recompute cpu`` are optional: the example
  runs without them on a node whose memory allows it.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import pathlib
import sys
import time

import torch
import torch.distributed as dist

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_SUPERVISE_ROLES = ("assistant",)


def plain_render(row: dict) -> list[tuple[str, str]]:
    """Default renderer: ``[(text, role)]`` from messages / prompt+response / text."""
    if "messages" in row:
        return [(str(m.get("content", "")), str(m.get("role", ""))) for m in row["messages"]]
    if "prompt" in row or "response" in row:
        return [
            (str(row.get("prompt", "")), "user"),
            (str(row.get("response", "")), "assistant"),
        ]
    if "text" in row:
        return [(str(row["text"]), "assistant")]
    raise ValueError(f"row has neither messages, prompt/response nor text: {sorted(row)}")


def load_renderer(spec: str | None):
    """``module:function`` -> callable, or :func:`plain_render` for ``None``."""
    if not spec:
        return plain_render
    module_name, _, fn_name = spec.partition(":")
    if not fn_name:
        raise ValueError("--renderer must be 'module:function'")
    return getattr(importlib.import_module(module_name), fn_name)


def build_samples(
    rows: list[dict],
    tokenizer,
    render=plain_render,
    bos: str = "",
    supervise_roles: tuple[str, ...] = DEFAULT_SUPERVISE_ROLES,
) -> list[dict]:
    """Tokenize each row and mark the tokens whose text starts in a supervised piece."""
    samples = []
    for row in rows:
        pieces = render(row)
        text = bos + "".join(piece for piece, _ in pieces)
        enc = tokenizer.encode(text)
        spans, cur = [], len(bos)
        for piece, role in pieces:
            spans.append((cur, cur + len(piece), role))
            cur += len(piece)
        supervised = [(a, b) for a, b, role in spans if role in supervise_roles]
        mask = torch.zeros(len(enc.ids), dtype=torch.bool)
        # A token that straddles a piece boundary (common with BPE) counts as supervised
        # as soon as any part of it lies in a supervised piece; testing only its start
        # would silently drop the first target of the response.
        for i, (start, end) in enumerate(enc.offsets):
            # Require a non-empty intersection, so an empty span (a == b) never supervises.
            if any(max(start, a) < min(end, b) for a, b in supervised):
                mask[i] = True
        samples.append({"ids": torch.tensor(enc.ids, dtype=torch.long), "mask": mask})
    return samples


def target_mask(mask: torch.Tensor) -> torch.Tensor:
    """Predictor mask: position ``i`` predicts token ``i + 1``, so supervise it iff
    ``mask[i + 1]`` (the last position predicts nothing and is never supervised)."""
    out = torch.zeros_like(mask)
    out[:-1] = mask[1:]
    return out


def masked_nll(logp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Summed NLL of the supervised targets. ``logp[i] = log p(ids[i+1] | ids[:i+1])``."""
    return -(logp * target_mask(mask).float()).sum()


def make_synthetic_rows(n: int, seed: int = 0) -> list[dict]:
    """Deterministic synthetic conversations (no external data), e.g. for smoke tests."""
    g = torch.Generator().manual_seed(seed)
    rows = []
    for _ in range(n):
        msgs = []
        turns = int(torch.randint(1, 4, (1,), generator=g))
        for t in range(turns):
            length = int(torch.randint(8, 64, (1,), generator=g))
            words = torch.randint(0, 1000, (length,), generator=g).tolist()
            msgs.append(
                {
                    "role": "user" if t % 2 == 0 else "assistant",
                    "content": " ".join(f"w{w}" for w in words),
                }
            )
        if msgs[-1]["role"] != "assistant":
            msgs.append({"role": "assistant", "content": "w1 w2 w3"})
        rows.append({"messages": msgs})
    return rows


def save_adapter(
    out_dir,
    model,
    *,
    rank,
    alpha,
    target_modules,
    base_model_name,
    peft_prefix: str = "",
    optimizer=None,
) -> None:
    """Write ``adapter_model.safetensors`` + ``adapter_config.json`` (+ optimizer state)."""
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    sd, names = {}, []
    for layer in model.layers:
        for t, ad in layer.attn.w.lora.items():
            names.append((f"layers.{layer.index}.attn.{t}", ad))
    for name, ad in names:
        sd[f"{peft_prefix}{name}.lora_A.weight"] = ad.a.detach().cpu().contiguous()
        sd[f"{peft_prefix}{name}.lora_B.weight"] = ad.b.detach().cpu().contiguous()
    save_file(sd, os.path.join(out_dir, "adapter_model.safetensors"))
    json.dump(
        {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "r": rank,
            "lora_alpha": alpha,
            "target_modules": list(target_modules),
            "lora_dropout": 0.0,
            "bias": "none",
            "fan_in_fan_out": False,
            "base_model_name_or_path": base_model_name,
        },
        open(os.path.join(out_dir, "adapter_config.json"), "w"),
        indent=2,
    )
    if optimizer is not None:
        torch.save(optimizer.state_dict(), os.path.join(out_dir, "optimizer.pt"))
    print(
        f"saved {len(sd)} tensors, {sum(v.numel() for v in sd.values())} params -> {out_dir}",
        flush=True,
    )


def load_adapter(model, out_dir: str, peft_prefix: str = "") -> int:
    """Copy a saved adapter back into ``model``'s adapters; returns the tensor count.

    ``adapter_config.json`` is checked against every attached adapter: a checkpoint
    saved with another ``r`` or ``lora_alpha`` would otherwise be copied into tensors
    of a different shape, or silently keep the model's own ``alpha / r`` scale.
    All checkpoint keys and tensor shapes are validated before anything is copied, so a
    bad checkpoint can neither broadcast silently nor leave the model half-restored.
    """
    from safetensors.torch import load_file

    with open(os.path.join(out_dir, "adapter_config.json")) as f:
        saved = json.load(f)
    sd = load_file(os.path.join(out_dir, "adapter_model.safetensors"))

    targets = {}
    for layer in model.layers:
        for t, ad in layer.attn.w.lora.items():
            key = f"{peft_prefix}layers.{layer.index}.attn.{t}"
            if int(saved["r"]) != ad.rank or float(saved["lora_alpha"]) != float(ad.alpha):
                raise ValueError(
                    f"{key}: checkpoint r={saved['r']} alpha={saved['lora_alpha']} does not "
                    f"match the attached adapter r={ad.rank} alpha={ad.alpha}"
                )
            targets[f"{key}.lora_A.weight"] = ad.a
            targets[f"{key}.lora_B.weight"] = ad.b

    missing = sorted(k for k in targets if k not in sd)
    unexpected = sorted(k for k in sd if k not in targets)
    if missing or unexpected:
        raise ValueError(
            "adapter checkpoint keys do not match the model: "
            f"missing={missing[:4]} unexpected={unexpected[:4]}"
        )
    mismatched = [
        (k, tuple(sd[k].shape), tuple(t.shape))
        for k, t in targets.items()
        if tuple(sd[k].shape) != tuple(t.shape)
    ]
    if mismatched:
        raise ValueError(
            "adapter checkpoint shapes do not match the model: "
            + "; ".join(f"{k}: checkpoint {s} vs adapter {t}" for k, s, t in mismatched[:4])
        )

    # The adapter tensors are leaves with requires_grad=True, so an in-place copy_ under
    # grad mode raises "a leaf Variable that requires grad is being used in an in-place
    # operation"; restore them with grad recording off (identity and trainability stay).
    with torch.no_grad():
        for k, t in targets.items():
            t.copy_(sd[k].to(t.device))
    return len(targets)


def _forward(model, ids, batch, caches, windows, recompute: str):
    kwargs = {"engram_windows": windows}
    if recompute == "none":
        return model.forward_train(ids, batch, caches, **kwargs)
    if recompute == "cpu":
        try:
            return model.forward_train(
                ids, batch, caches, recompute=True, recompute_offload="cpu", **kwargs
            )
        except TypeError as exc:  # upstream without the host-offload option
            raise SystemExit(
                "--recompute cpu needs the host-offloaded recompute "
                "(forward_train(..., recompute_offload='cpu')); use --recompute device"
            ) from exc
    return model.forward_train(ids, batch, caches, recompute=True, **kwargs)


def keep_samples(samples: list[dict], max_len: int) -> list[dict]:
    """Sequences with a next-token target and within ``max_len``.

    A one-token sequence has no target at all, and ``Dsv41Batch.from_lens([1], [1], ...)``
    marks it as decode, which the attention backward rejects (it needs full prefill).
    A prompt-only row (or an empty response) has a loss mask with no supervised position,
    so it carries no next-token target either and must not count as a usable sample.
    """
    return [
        s
        for s in samples
        if 2 <= s["ids"].numel() <= max_len and bool(target_mask(s["mask"]).any())
    ]


def check_batch_plan(n_samples: int, global_batch: int, world: int) -> int:
    """Validate the batch geometry before the model is loaded; returns steps per epoch.

    A global batch that is not a positive multiple of the world size would leave rows
    unprocessed while their supervised tokens still counted in the loss denominator, and
    too few samples for one global batch would silently schedule zero steps and save an
    untrained adapter.
    """
    if global_batch <= 0 or global_batch % world:
        raise SystemExit(
            f"global_batch {global_batch} must be a positive multiple of world_size {world}"
        )
    steps = n_samples // global_batch
    if steps < 1:
        raise SystemExit(
            f"only {n_samples} usable samples: need at least global_batch {global_batch} "
            f"for one optimizer step"
        )
    return steps


def load_rows(args) -> list[dict]:
    """Rows from ``--data``, or synthetic conversations when ``--synthetic`` is given."""
    if args.synthetic:
        return make_synthetic_rows(args.synthetic, args.seed)
    if not args.data:
        raise SystemExit("pass --data <jsonl> or --synthetic <rows>")
    with open(args.data) as f:
        return [json.loads(line) for line in f if line.strip()]


def train(args) -> None:
    from tokenizers import Tokenizer

    from rl_engine.models.deepseek_v4.model import attach_lora
    from rl_engine.models.deepseek_v41.attention import Dsv41Batch
    from rl_engine.models.deepseek_v41.config import Dsv41Config
    from rl_engine.models.deepseek_v41.engram import build_compressed_token_map, ngram_windows
    from rl_engine.models.deepseek_v41.loader import load_model

    dist.init_process_group("nccl")
    r, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(r)
    torch.manual_seed(args.seed)

    tokenizer_json = args.tokenizer or os.path.join(args.model, "tokenizer.json")
    rows = load_rows(args)
    samples = build_samples(
        rows,
        Tokenizer.from_file(tokenizer_json),
        render=load_renderer(args.renderer),
        bos=args.bos,
        supervise_roles=tuple(args.supervise_roles.split(",")),
    )
    kept = keep_samples(samples, args.max_len)
    if r == 0:
        print(
            f"rows {len(samples)} (kept {len(kept)} within max_len {args.max_len}), "
            f"supervised tokens {sum(int(target_mask(s['mask']).sum()) for s in kept)}",
            flush=True,
        )
    steps_per_epoch = check_batch_plan(len(kept), args.global_batch, world)

    cfg = Dsv41Config.from_pretrained(args.model)
    token_map, _ = build_compressed_token_map(tokenizer_json)
    t0 = time.time()
    model = load_model(
        args.model,
        cfg,
        max_model_len=args.max_len,
        num_layers=args.num_layers,
        ep_group=dist.group.WORLD,
        token_map=token_map,
        engram_table_device=args.engram_table_device,
    )
    params = attach_lora(
        model,
        rank=args.rank,
        alpha=args.alpha,
        attention=True,
        moe=False,
        shared_expert=False,
        seed=args.seed,
    )
    if r == 0:
        nparam = sum(p.numel() for p in params) / 1e6
        print(
            f"loaded in {time.time() - t0:.1f}s, lora params {nparam:.2f}M, "
            f"weights {torch.cuda.memory_allocated() / 2**30:.2f} GiB",
            flush=True,
        )

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95), eps=1e-8)
    per_step = args.global_batch // world
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    if total_steps < 1:
        raise SystemExit(
            f"no optimizer step scheduled: steps_per_epoch {steps_per_epoch}, "
            f"epochs {args.epochs}, max_steps {args.max_steps}"
        )
    warm = int(math.ceil(args.warmup_ratio * total_steps))
    step, tstart = 0, time.time()
    for ep in range(args.epochs):
        gen = torch.Generator().manual_seed(args.seed + ep)
        order = torch.randperm(len(kept), generator=gen).tolist()
        for s in range(steps_per_epoch):
            if step >= total_steps:
                break
            batch_rows = order[s * args.global_batch : (s + 1) * args.global_batch]
            lr = (
                args.lr * (step + 1) / warm
                if step < warm
                else args.lr
                * 0.5
                * (1 + math.cos(math.pi * (step - warm) / max(1, total_steps - warm)))
            )
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            den = sum(int(target_mask(kept[j]["mask"]).sum()) for j in batch_rows)
            if den == 0:
                raise ValueError("no supervised tokens in global batch")
            den = torch.tensor(float(den), device="cuda")
            num, tm0 = torch.zeros((), device="cuda"), time.time()
            for k in range(per_step):
                row = kept[batch_rows[r * per_step + k]]
                ids, mask = row["ids"].cuda(), row["mask"].cuda()
                lens = [ids.numel()]
                batch = Dsv41Batch.from_lens(lens, lens, cfg.sliding_window, device="cuda")
                caches = model.new_caches(1, lens[0])
                win = ngram_windows(
                    [ids], [torch.arange(lens[0], device="cuda")], cfg.engram_max_ngram_size
                )
                hidden = _forward(model, ids, batch, caches, win, args.recompute)
                logp = model.selected_logprob(hidden, torch.roll(ids, -1), 1.0)[0]
                n_local = masked_nll(logp, mask)
                num = num + n_local.detach()
                (n_local / den).backward()
                del hidden, logp, n_local, caches
            dist.all_reduce(num)
            for p in params:
                if p.grad is not None:
                    dist.all_reduce(p.grad)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            if r == 0:
                print(
                    f"step {step}/{total_steps} loss {(num / den).item():.4f} lr {lr:.2e} "
                    f"tok {den.item():.0f} {time.time() - tm0:.1f}s "
                    f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB "
                    f"elapsed {(time.time() - tstart) / 60:.1f}m",
                    flush=True,
                )

    if r == 0:
        save_adapter(
            args.out,
            model,
            rank=args.rank,
            alpha=args.alpha,
            target_modules=["wq_a", "wkv", "wq_b", "wo_b"],
            base_model_name=args.model,
            peft_prefix=args.peft_prefix,
            optimizer=opt if args.save_optimizer else None,
        )
    dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="checkpoint directory")
    ap.add_argument("--data", help="SFT JSONL (not needed with --synthetic)")
    ap.add_argument("--synthetic", type=int, default=0, help="rows: synthetic conversations")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer", default=None, help="tokenizer.json (default: model dir)")
    ap.add_argument("--renderer", default=None, help="module:function -> [(text, role)]")
    ap.add_argument("--bos", default="", help="string prepended to every sequence")
    ap.add_argument("--supervise-roles", default=",".join(DEFAULT_SUPERVISE_ROLES))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--global-batch", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--alpha", type=float, default=64.0)
    ap.add_argument("--max-len", type=int, default=16384)
    ap.add_argument("--num-layers", type=int, default=None)
    ap.add_argument("--engram-table-device", default="mmap")
    ap.add_argument("--recompute", choices=("device", "cpu", "none"), default="device")
    ap.add_argument("--peft-prefix", default="", help="e.g. base_model.model.model. for vLLM")
    ap.add_argument("--save-optimizer", action="store_true")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
