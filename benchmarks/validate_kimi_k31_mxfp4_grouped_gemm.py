# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Single-Hopper checks using the six cached item 10 tensors for L1 expert 0.

The remaining active experts are deterministic row rotations. Only the first
expert is a real checkpoint expert. EP here uses sequential owner slices.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from rl_engine.contracts.numerical import load_contract, resolve_tolerance
from rl_engine.contracts.operators.latent_moe import (
    EP_SIZES,
    EXPERT_INTERMEDIATE_SIZE,
    LATENT_SIZE,
    MAX_GLOBAL_TOKEN_ID,
    NUM_EXPERTS,
    TOP_K,
)
from rl_engine.models.kimi_k31 import moe_ep
from rl_engine.ops.moe.latent_expert_mapping import build_k31_expert_dispatch_map
from rl_engine.ops.moe.mxfp4_grouped_expert_gemm import (
    W4A8,
    W4A16,
    K31ExpertLoRASpec,
    K31GroupedWeight,
    K31MXFP4ExpertCompute,
)
from rl_engine.ops.moe.mxfp4_grouped_expert_gemm import K31MXFP4GroupedGemmContract as Config
from rl_engine.ops.moe.mxfp4_grouped_expert_gemm import k31_mxfp4_ep_combine as combine
from rl_engine.ops.moe.mxfp4_grouped_expert_gemm import k31_mxfp4_grouped_gemm as project
from rl_engine.ops.moe.mxfp4_grouped_expert_gemm import k31_mxfp4_routed_expert_mlp as mlp
from rl_engine.ops.moe.mxfp4_grouped_expert_gemm import validate_k31_dispatcher_ranges
from rl_engine.ops.moe.mxfp4_weight_dequant import (
    mxfp4_dequant_weight,
    validate_k31_mxfp4_weight_pair,
)
from rl_engine.reference.moe.mxfp4_grouped_expert_gemm import situ
from rl_engine.reference.moe.mxfp4_weight_dequant import mxfp4_dequant_fp32

# Exercise widely separated owners and both sides of the EP=2 boundary.
ACTIVE = (0, 52, 110, 168, 225, 281, 338, 398, 447, 448, 560, 612, 700, 777, 818, 895)
BF = torch.bfloat16
SEED = 92422
BATCH_SIZES = (17, 64, 512, 2048)
CHECKPOINT = "80aff651e9b2d2f5b9f70f92a0a7a77054418e16"
Banks = tuple[K31GroupedWeight, K31GroupedWeight]


def read_expert(root: Path) -> dict[str, Tensor]:
    folder = Path(__file__).resolve().parents[1] / "docs/assets/validation/kimi-k31-mxfp4-dequant"
    spec = json.loads((folder / "shard-02-first-rows.json").read_text())
    meta = json.loads((root / "weights.json").read_text())
    raw = {}
    for key, example in spec["tensors"].items():
        name = ".".join(key.split(".")[-2:])
        data = (root / (name + ".bin")).read_bytes()
        if (
            not data.startswith(bytes.fromhex(example["first_row_hex"]))
            or hashlib.sha256(data).hexdigest() != meta[name]["sha256"]
            or spec["revision"] != CHECKPOINT
        ):
            raise ValueError(f"invalid checkpoint bytes for {name}")
        raw[name] = (
            torch.frombuffer(bytearray(data), dtype=torch.uint8).view(example["shape"]).cuda()
        )
    return raw


def bank(raw: dict[str, Tensor], cfg: Config, proj: str) -> K31GroupedWeight:
    def assemble(suffix):
        names = ("w1", "w3") if proj == "w13" else ("w2",)
        first = torch.cat([raw[n + "." + suffix] for n in names])
        data = first.new_full(
            (len(cfg.owner.experts), *first.shape), 127 if suffix == "weight_scale" else 0
        )
        for i, e in enumerate(ACTIVE):
            if cfg.owner.lo <= e < cfg.owner.hi:
                data[e - cfg.owner.lo].copy_(first.roll(i * 7, dims=0))
        return data

    pair = validate_k31_mxfp4_weight_pair(assemble("weight_packed"), assemble("weight_scale"))
    return K31GroupedWeight(pair, proj, cfg.layer_idx, cfg.owner.experts)


def digests(banks: Banks) -> list[str]:
    result = []
    for b in banks:
        for data in (b.weight._packed, b.weight._scales):
            h = hashlib.sha256()
            for chunk in data.split(16):
                h.update(chunk.cpu().numpy())
            result.append(h.hexdigest())
    return result


def compare(got: Tensor, want: Tensor) -> int:
    if got.shape != want.shape or got.dtype != want.dtype or not torch.isfinite(got).all():
        raise AssertionError("shape, dtype or finiteness failure")
    dtype = torch.int16 if got.dtype == BF else torch.int32
    count = int((got.contiguous().view(dtype) != want.contiguous().view(dtype)).sum())
    if count:
        raise AssertionError(f"{count} different bit patterns in {got.shape}")
    return count


def check_real_weights(raw: dict[str, Tensor]) -> dict[str, Any]:
    """Check every decoded value of the three original expert matrices."""
    results = {}
    for proj in ("w1", "w3", "w2"):
        codes = raw[proj + ".weight_packed"]
        scales = raw[proj + ".weight_scale"]
        weight = validate_k31_mxfp4_weight_pair(codes, scales)
        expected = mxfp4_dequant_fp32(codes.cpu(), scales.cpu())
        results[proj] = dict(
            fingerprint=weight.fingerprint,
            elements=expected.numel(),
            bf16_bit_diff=compare(mxfp4_dequant_weight(weight).cpu(), expected.bfloat16()),
            fp32_bit_diff=compare(
                mxfp4_dequant_weight(weight, dtype=torch.float32).cpu(), expected
            ),
        )
    return results


def real_route(banks: Banks, profile: str) -> dict[str, Any]:
    torch.manual_seed(SEED)
    cfg = Config(profile=profile)
    x = torch.randn(4096, LATENT_SIZE, device="cuda", dtype=BF)
    offsets = torch.full(
        (cfg.owner.num_local_experts + 1,), len(x), dtype=torch.int32, device="cuda"
    )
    offsets[0] = 0
    p = torch.rand(len(x), device="cuda", requires_grad=True)
    z = project(x, banks[0], offsets, contract=cfg)
    h = situ(z, p)["h"].bfloat16().detach().requires_grad_()
    down = project(h, banks[1], offsets, contract=cfg)
    y = mlp(x, *banks, offsets, contract=cfg, p_s=p)
    compare(y, down)
    spec = resolve_tolerance(
        load_contract(),
        judgment="gradient_accuracy",
        op_class="reduction",
        dtype=torch.float32,
        arch_key="sm90",
        backend_profile="cuda_bf16",
    )
    stats: dict[str, dict[str, Any]] = {}
    tree_bit_diff = 0
    for _ in range(16):
        grad = torch.randn_like(y)
        (dp,) = torch.autograd.grad(y, p, grad, retain_graph=True)
        (dh,) = torch.autograd.grad(down, h, grad, retain_graph=True)
        tree_bit_diff += compare(dp, situ(z, p, dh)["dp"])
        for dtype in (torch.float32, torch.float64):
            ref = (dh.to(dtype) * situ(z, None, dtype=dtype)["h"]).sum(dim=1)
            error = (dp.to(dtype) - ref).abs()
            stat = stats.setdefault(str(dtype), dict(elements=0, violations=0, max_abs=0.0))
            stat["elements"] += len(error)
            stat["violations"] += int((error > spec.atol + spec.rtol * ref.abs()).sum())
            stat["max_abs"] = max(stat["max_abs"], float(error.max()))
    if any(s["violations"] for s in stats.values()):
        raise AssertionError(stats)
    return dict(tree_bit_diff=tree_bit_diff, accuracy=stats)


def inputs(t: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    slots = torch.arange(TOP_K, device="cuda")
    selection = torch.tensor(ACTIVE, device="cuda")
    ids = selection[
        (slots[None, :] + torch.arange(t, device="cuda")[:, None] * 3) % len(ACTIVE)
    ].int()
    x = torch.randn(t, LATENT_SIZE, device="cuda", dtype=BF)
    p = torch.rand(t, TOP_K, device="cuda")
    return x, ids, p / p.sum(1, keepdim=True), torch.randn_like(x)


def run(
    owners: dict[int, Banks],
    world: int,
    data: tuple[Tensor, ...],
    profile: str,
    params: list[Tensor],
) -> dict[str, Tensor]:
    x, ids, prob, g = data
    c = Config(ep_size=world, profile=profile)
    p = prob.detach().requires_grad_()
    rows = []
    slots = []
    ys = []
    for rank, banks in owners.items():
        cfg = replace(c, ep_rank=rank)
        # A prefix keeps the same logical token IDs as the largest batch.
        plan = build_k31_expert_dispatch_map(
            ids,
            p,
            ep_size=world,
            ep_rank=rank,
            token_base=MAX_GLOBAL_TOKEN_ID + 1 - BATCH_SIZES[-1],
        )
        pos = plan.output_slot.long()
        v = plan.gather_latent(x).detach().requires_grad_()
        sl = slice(cfg.owner.lo, cfg.owner.hi)
        a, b = None, None
        if params:
            a = K31ExpertLoRASpec(params[0][sl], params[1][sl], 2.2)
            b = K31ExpertLoRASpec(params[2][sl], params[3][sl], 2.2)
        y = mlp(
            v,
            *banks,
            plan.expert_offsets,
            contract=cfg,
            p_s=plan.route_weights,
            global_slot_keys=plan.global_slot_keys,
            lora13=a,
            lora2=b,
        )
        rows.append(v)
        ys.append(y)
        slots.append(pos)
    pos = torch.cat(slots)
    inv = pos.argsort()
    if not torch.equal(pos[inv], torch.arange(ids.numel(), device=x.device)):
        raise AssertionError("incomplete return")
    y_rows = torch.cat(ys)
    out = combine(y_rows, inv=inv)
    dp, *rest = torch.autograd.grad(out, (p, *rows, *params), g)
    dx = torch.cat(rest[: len(rows)])[inv]
    result = dict(
        y=y_rows[inv].detach(),
        dx=dx,
        dp=dp.flatten(),
        out=out.detach(),
        d_lat=combine(dx),
    )
    names = ("da13", "db13", "da2", "db2") if params else ()
    for name, grad in zip(names, rest[len(rows) :], strict=True):
        result[name] = grad
    return result


@torch.no_grad()
def exercise_dispatcher(
    banks: Banks, data: tuple[Tensor, ...], expected: dict[str, Tensor]
) -> dict[str, int]:
    x, ids, p, g = data
    payload = K31MXFP4ExpertCompute(*banks, contract=Config())
    layer = moe_ep.K31LatentMoEEP(
        moe_ep.K31EPFixtureConfig(),
        moe_ep.K31ExpertOwnership.contiguous(1),
        0,
        experts=payload,
        shared=object(),
        replicated={"gate": torch.ones(1, device="cuda")},
    )
    dispatcher = layer.dispatcher
    start = MAX_GLOBAL_TOKEN_ID + 1 - len(ids)
    validate_k31_dispatcher_ranges([(start, len(ids))])
    rows, ps, ex = dispatcher.dispatch(x, ids, p, token_base=start)
    y, ctx = layer.experts.forward(rows, ex.local_ids, ps)
    grad = dispatcher.send(g.index_select(0, ex.perm // TOP_K), ex)
    dx, dp = layer.experts.backward(ctx, grad)
    if int(ex.recv_keys.max()) != 2**63 - 1:
        raise AssertionError("missing maximum key")
    return {
        k: compare(dispatcher.to_pairs(dispatcher.ret(v, ex), ex), expected[k])
        for k, v in (("y", y), ("dx", dx), ("dp", dp))
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expert", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(SEED)
    torch.backends.cuda.matmul.allow_tf32 = False
    raw = read_expert(args.expert)
    report: dict[str, Any] = dict(
        seed=SEED,
        gpu=torch.cuda.get_device_name(),
        host=socket.gethostname(),
        job=os.getenv("SLURM_JOB_ID"),
        step=os.getenv("SLURM_STEP_ID"),
        checkpoint=CHECKPOINT,
        scope="single GPU, sequential owner simulation",
        physical_nccl="unverified",
        dispatcher="skipped",
        active=ACTIVE,
    )
    args.json.parent.mkdir(exist_ok=True, parents=True)

    def record(name, values):
        report[name] = values
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(name, "OK", flush=True)

    record("real_expert", check_real_weights(raw))
    data = inputs(BATCH_SIZES[-1])
    tiny = tuple(v[: BATCH_SIZES[0]] for v in data)
    params = [
        (torch.randn(NUM_EXPERTS, *shape, device="cuda", dtype=BF) / 128).requires_grad_()
        for shape in (
            (2, LATENT_SIZE),
            (2 * EXPERT_INTERMEDIATE_SIZE, 2),
            (2, EXPERT_INTERMEDIATE_SIZE),
            (LATENT_SIZE, 2),
        )
    ]
    banks = (bank(raw, Config(), "w13"), bank(raw, Config(), "w2"))
    before = digests(banks)
    record("before", before)
    expected = {}
    for profile in (W4A16, W4A8):
        record(profile + "/route", real_route(banks, profile))
        base = run({0: banks}, 1, tiny, profile, [])
        if profile == W4A16:
            record("dispatcher", exercise_dispatcher(banks, tiny, base))
        one = run({0: banks}, 1, tuple(v[:1] for v in data), profile, [])
        counts = {}
        for t in BATCH_SIZES:
            got = (
                base
                if t == BATCH_SIZES[0]
                else run({0: banks}, 1, tuple(v[:t] for v in data), profile, [])
            )
            counts[str(t)] = {k: compare(v, got[k][: len(v)]) for k, v in one.items()}
        record(profile + "/singleton", counts)
        expected[profile] = run({0: banks}, 1, tiny, profile, params)
    for world in EP_SIZES[1:]:
        owners = {}
        for rank in sorted({e // (NUM_EXPERTS // world) for e in ACTIVE}):
            cfg = Config(ep_size=world, ep_rank=rank)
            owners[rank] = (bank(raw, cfg, "w13"), bank(raw, cfg, "w2"))
        for profile, want in expected.items():
            got = run(owners, world, tiny, profile, params)
            record(
                f"{profile}/per_expert_ep{world}", {k: compare(v, got[k]) for k, v in want.items()}
            )
        del owners
    after = digests(banks)
    if after != before:
        raise AssertionError("packed expert bytes changed")
    record("after", after)


if __name__ == "__main__":
    main()
