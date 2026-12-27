# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 29: LoRA adapter contract gate (BF16 base, dense targets).

usage: python benchmarks/vidu_s3/row29_lora_gate.py --out row29.json [--quick]
       [--checkpoint <avatar-mini bf16 dir>]

Checks, for Avatar-Mini and Avatar-Pro geometry (blocks 0 and the last block):

* targets: the derived target set is exactly the QKV / proj / dense-MLP / expert linears of
  the block (no AdaLN, norm, router, embedding); with ``--checkpoint`` every target key of
  all 24 Mini layers is a key of the released index and nothing else of those kinds is left out;
* fail closed: a missing target, an unknown target, a wrong shape, a wrong dtype and a NaN
  are each refused by ``validate_adapter``; a spec change is refused by ``sync``;
* arithmetic on every dense target of the block: ``B = 0`` is bitwise the base; the trainer
  forward equals the rollout forward from synced buffers; one row computed alone equals the
  same row in the batch; two runs are bitwise equal;
* sync: version 1 -> 2 changes every output; the rollout after sync equals a rollout built
  fresh from version 2 (no stale buffer); syncing twice is idempotent; the buffer pointers do
  not change; a CUDA graph captured on version 1 replays version 2 after an in-place sync;
* gradients: only ``A`` and ``B`` get gradients, they are bitwise run to run, and their error
  against fp64 autograd is not worse than eager bf16 autograd's;
* reported, not gated: the error of merging the adapter into ``W`` (bf16 re-rounding) against
  the unmerged result, in outputs differing and max abs.

Not covered: a quantized base (rows 21-22), the arithmetic of per-expert LoRA (row 20's grouped
GEMM; experts are only checked for targets, shapes and sync here), QKV / proj strict kernels
(row 08 supplies the base GEMM; this gate uses the same fixed-order Triton GEMM as row 17).
"""

from __future__ import annotations

import json
import math
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.vidu_s3._gate import Gate, parse_args, rand  # noqa: E402
from rl_engine.models.vidu_s3 import lora as L  # noqa: E402
from rl_engine.models.vidu_s3.config import preset  # noqa: E402

BF = torch.bfloat16
DENSE = ("qkv", "proj", "mlp_fc1", "mlp_fc2")
RANK, ALPHA = 16, 32.0


def weights_for(cfg, layers, keys, ckpt, device):
    """Frozen base weights: the released tensors (``--checkpoint``) or random of the same shape."""
    out = {}
    if ckpt:
        from rl_engine.models.vidu_s3.loader import load_block

        for layer in layers:
            blk = load_block(ckpt, cfg, layer, device=device)
            for name, w in blk.items():
                out[f"vidu_blocks.{layer}.{name}"] = w.requires_grad_(False)
        return {k: out[k] for k in keys}
    targets = L.lora_targets(cfg, layers, DENSE)
    for i, k in enumerate(keys):
        t = targets[k]
        out[k] = rand(
            t.out_features,
            t.in_features,
            seed=1000 + i,
            scale=1 / math.sqrt(t.in_features),
            device=device,
        )
    return out


def trainer_forward(adapter, key, x, w, gemm="tc"):
    a, b = adapter.tensors[key]
    return L.lora_linear(x, w, a, b, adapter.spec.scale, gemm)


def rollout_forward(roll, key, x, w, gemm="tc"):
    a, b, s = roll.lora(key)
    return L.lora_linear(x, w, a, b, s, gemm)


def eager_lora(x, w, a, b, s):
    return F.linear(x, w) + s * F.linear(F.linear(x, a), b)


def fail_closed(gate, cfg, adapter, ckpt_keys):
    import copy

    def refused(name, mutate):
        bad = copy.copy(adapter)
        bad.tensors = dict(adapter.tensors)
        mutate(bad)
        try:
            L.validate_adapter(cfg, bad)
        except L.AdapterError:
            gate.flag(f"fail_closed.{name}", True, kind="check")
            return
        gate.flag(f"fail_closed.{name}", False, kind="check")

    first = next(iter(adapter.tensors))
    a0, b0 = adapter.tensors[first]
    refused("missing_target", lambda m: m.tensors.pop(first))
    refused(
        "unknown_target",
        lambda m: m.tensors.__setitem__("vidu_blocks.0.self_attention.z_qkv.weight", (a0, b0)),
    )
    refused("wrong_shape", lambda m: m.tensors.__setitem__(first, (a0[:, :-1].contiguous(), b0)))
    refused("wrong_dtype", lambda m: m.tensors.__setitem__(first, (a0.float(), b0)))
    nan = a0.detach().clone()
    nan[0, 0] = float("nan")
    refused("non_finite", lambda m: m.tensors.__setitem__(first, (nan, b0)))
    try:
        L.validate_adapter(cfg, adapter, checkpoint_keys=[k for k in ckpt_keys if k != first])
        gate.flag("fail_closed.not_a_checkpoint_key", False, kind="check")
    except L.AdapterError:
        gate.flag("fail_closed.not_a_checkpoint_key", True, kind="check")


def run_variant(gate, variant, layers, ckpt, quick):
    cfg = preset(variant)
    dev = torch.device("cuda")
    tag = variant
    spec = L.LoRASpec(rank=RANK, alpha=ALPHA)
    targets_all = L.lora_targets(cfg, layers, L.KINDS)
    dense_keys = [k for k, t in targets_all.items() if t.kind in DENSE]
    gate.note(f"{tag}: layers {layers}: {len(targets_all)} targets ({len(dense_keys)} dense)")

    # --- target set is exactly the linears (no norms / adaLN / router / embeds)
    names = {k.split(".", 2)[2] for k in targets_all}
    banned = ("modulate_proj", "layernorm", "r_embed", "router")
    gate.flag(
        f"{tag}.targets_exclude_non_linears",
        not any(b in n for n in names for b in banned),
        kind="check",
    )
    gate.flag(
        f"{tag}.targets_nonempty_per_layer",
        all(any(t.layer == n for t in targets_all.values()) for n in layers),
        kind="check",
    )

    init = L.init_adapter(cfg, layers, spec, seed=1, device=dev)  # B = 0
    adapter = L.init_adapter(cfg, layers, spec, seed=2, device=dev, b_zero=False)
    L.validate_adapter(cfg, init)
    L.validate_adapter(cfg, adapter)
    gate.flag(
        f"{tag}.init_b_is_zero",
        all(not b.any().item() for _, b in init.tensors.values()),
        kind="check",
    )
    fail_closed(gate, cfg, adapter, list(targets_all))

    w = weights_for(cfg, layers, dense_keys, ckpt, dev)
    tokens = 256 if quick else 1024
    xs = {k: rand(tokens, w[k].shape[1], seed=7 + i, device=dev) for i, k in enumerate(dense_keys)}

    roll = L.RolloutAdapter(adapter)
    rec = roll.sync(adapter)
    gate.flag(
        f"{tag}.sync_pointers_unchanged",
        rec.pointers_unchanged,
        kind="check",
        tensors=rec.tensors,
        mbytes=round(rec.bytes / 1e6, 2),
    )

    # --- per-target arithmetic
    merged_diff = []
    for k in dense_keys:
        x, wk = xs[k], w[k]
        base = L.base_linear(x, wk)
        a0, b0 = init.tensors[k]
        gate.bitwise(
            f"{tag}.{k}.zero_B_equals_base", L.lora_linear(x, wk, a0, b0, spec.scale), base
        )
        y_tr = trainer_forward(adapter, k, x, wk)
        y_ro = rollout_forward(roll, k, x, wk)
        gate.bitwise(f"{tag}.{k}.trainer_equals_rollout", y_tr, y_ro)
        gate.bitwise(
            f"{tag}.{k}.row_invariant",
            trainer_forward(adapter, k, x[5:6], wk),
            y_tr[5:6],
            kind="invariant",
        )
        gate.bitwise(
            f"{tag}.{k}.slice_invariant",
            trainer_forward(adapter, k, x[3:200], wk),
            y_tr[3:200],
            kind="invariant",
        )
        gate.deterministic(
            f"{tag}.{k}.deterministic", lambda k=k, x=x, wk=wk: trainer_forward(adapter, k, x, wk)
        )
        a, b = adapter.tensors[k]
        wm = L.merged_weight(wk, a.detach(), b.detach(), spec.scale)
        y_m = L.base_linear(x, wm)
        merged_diff.append(
            ((y_m != y_tr).float().mean().item(), (y_m.float() - y_tr.float()).abs().max().item())
        )
    frac = max(f for f, _ in merged_diff)
    gate.flag(
        f"{tag}.merged_vs_unmerged",
        True,
        kind="report",
        gated=False,
        worst_fraction_of_outputs_differing=frac,
        worst_max_abs=max(m for _, m in merged_diff),
    )

    # --- sync chain
    adapter2 = L.init_adapter(cfg, layers, spec, seed=3, device=dev, b_zero=False)
    adapter2.version = 2
    adapter.version = 1
    k0 = dense_keys[0]
    x0, w0 = xs[k0], w[k0]
    before = rollout_forward(roll, k0, x0, w0).clone()
    ptrs = roll.pointers()
    rec2 = roll.sync(adapter2)
    after = rollout_forward(roll, k0, x0, w0).clone()
    gate.flag(f"{tag}.sync_v1_to_v2_changes_output", not torch.equal(before, after), kind="check")
    gate.flag(
        f"{tag}.sync_pointers_stable_across_versions",
        roll.pointers() == ptrs and rec2.pointers_unchanged,
        kind="check",
        version=roll.version,
    )
    fresh = L.RolloutAdapter(adapter2)
    fresh.sync(adapter2)
    all_equal = all(
        torch.equal(rollout_forward(roll, k, xs[k], w[k]), rollout_forward(fresh, k, xs[k], w[k]))
        for k in dense_keys
    )
    gate.flag(
        f"{tag}.sync_equals_fresh_build_all_targets",
        all_equal,
        kind="check",
        targets=len(dense_keys),
    )
    gate.flag(f"{tag}.sync_idempotent", roll.sync(adapter2).digest == rec2.digest, kind="check")
    gate.bitwise(
        f"{tag}.sync_matches_trainer_v2",
        rollout_forward(roll, k0, x0, w0),
        trainer_forward(adapter2, k0, x0, w0),
    )
    bad = L.init_adapter(cfg, layers, L.LoRASpec(rank=RANK // 2, alpha=ALPHA), seed=4, device=dev)
    try:
        roll.sync(bad)
        gate.flag(f"{tag}.sync_refuses_rank_change", False, kind="check")
    except L.AdapterError:
        gate.flag(f"{tag}.sync_refuses_rank_change", True, kind="check")

    # --- CUDA graph: captured on v2 buffers, sync v3 in place, replay == eager v3
    adapter3 = L.init_adapter(cfg, layers, spec, seed=5, device=dev, b_zero=False)
    adapter3.version = 3
    xg = x0.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.no_grad():
        rollout_forward(roll, k0, xg, w0)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(graph):
        out_g = rollout_forward(roll, k0, xg, w0)
    graph.replay()
    torch.cuda.synchronize()
    gate.bitwise(f"{tag}.graph_replay_matches_eager_v2", out_g, rollout_forward(roll, k0, xg, w0))
    roll.sync(adapter3)
    graph.replay()
    torch.cuda.synchronize()
    gate.bitwise(
        f"{tag}.graph_replay_after_sync_equals_trainer_v3",
        out_g,
        trainer_forward(adapter3, k0, xg, w0),
    )

    # --- gradients (one MLP-sized and one qkv-sized target)
    # dense_keys[0] is the first qkv target, so the second one must be an MLP
    for k in [dense_keys[0], next(k for k in dense_keys if "linear_fc1" in k)]:
        x, wk = xs[k].clone().requires_grad_(True), w[k]
        a, b = adapter.tensors[k]
        a.grad = b.grad = None
        dy = rand(tokens, wk.shape[0], seed=31, device=dev)
        y = L.lora_linear(x, wk, a, b, spec.scale)
        y.backward(dy)
        ga, gb, gx = a.grad.clone(), b.grad.clone(), x.grad.clone()
        gate.flag(f"{tag}.{k}.base_has_no_grad", wk.grad is None, kind="check")
        a.grad = b.grad = None
        x.grad = None
        L.lora_linear(x, wk, a, b, spec.scale).backward(dy)
        gate.flag(
            f"{tag}.{k}.grad_deterministic",
            torch.equal(ga, a.grad) and torch.equal(gb, b.grad) and torch.equal(gx, x.grad),
            kind="deterministic",
        )
        # fp64 reference and eager bf16 autograd
        xe = xs[k].clone().requires_grad_(True)
        ae, be = a.detach().clone().requires_grad_(True), b.detach().clone().requires_grad_(True)
        eager_lora(xe, wk, ae, be, spec.scale).backward(dy)
        x64, a64, b64 = (
            xs[k].double().requires_grad_(True),
            a.detach().double().requires_grad_(True),
            b.detach().double().requires_grad_(True),
        )
        (F.linear(x64, wk.double()) + spec.scale * F.linear(F.linear(x64, a64), b64)).backward(
            dy.double()
        )
        gate.accuracy(f"{tag}.{k}.dA", ga, a64.grad, ae.grad, rel_tol=2e-2)
        gate.accuracy(f"{tag}.{k}.dB", gb, b64.grad, be.grad, rel_tol=2e-2)
        gate.accuracy(f"{tag}.{k}.dx", gx, x64.grad, xe.grad, rel_tol=2e-2)
        a.grad = b.grad = None
    del roll, fresh


def main() -> int:
    ckpt_idx = [i for i, v in enumerate(sys.argv) if v == "--checkpoint"]
    ap_ckpt = None
    if ckpt_idx:
        ap_ckpt = sys.argv[ckpt_idx[0] + 1]
        del sys.argv[ckpt_idx[0] : ckpt_idx[0] + 2]
    a = parse_args(__doc__)
    gate = Gate("vidu_s3.row29_lora")
    mini = preset("avatar-mini")
    # target set vs the released index (all layers), real checkpoint only
    if ap_ckpt:
        index = json.load(open(os.path.join(ap_ckpt, "model.safetensors.index.json")))["weight_map"]
        keys = list(index)
        derived = set(L.lora_targets(mini, None, L.KINDS))
        kinds_in_index = {
            k for k in keys if k.startswith("vidu_blocks.") and L._kind_of(k.split(".", 2)[2])
        }
        gate.flag(
            "mini.targets_equal_released_index_kinds",
            derived == kinds_in_index,
            kind="check",
            derived=len(derived),
            index=len(kinds_in_index),
        )
        L.validate_adapter(
            mini,
            L.init_adapter(mini, [0], L.LoRASpec(RANK, ALPHA), seed=1, device="cpu"),
            checkpoint_keys=keys,
        )
    else:
        gate.note("no --checkpoint: target set not compared with the released index")
    run_variant(gate, "avatar-mini", [0, mini.num_layers - 1], ap_ckpt, a.quick)
    torch.cuda.empty_cache()
    run_variant(gate, "avatar-pro", [0, 1], None, a.quick)
    gate.note(
        "not covered: quantized base (rows 21-22), per-expert LoRA arithmetic (row 20), "
        "strict QKV/proj kernels (row 08)"
    )
    return gate.finish(a.out)


if __name__ == "__main__":
    raise SystemExit(main())
