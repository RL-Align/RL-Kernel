# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 21 gate: W4A8 linear of the Pro backbones, dense and grouped (JSON out).

Gated: kernel == reference == released kernel, bitwise, on synthetic shapes and (with
``--quantized``) on every W4A8 module of the first two released Avatar-Pro blocks, rank by rank
as the TP4 checkpoint stores them; a row alone, in another order, in another tile position or with
other experts loaded; column shards against the joined matrix; the LoRA order; empty experts.

Reported, never gated: the distance between W4A8 and the BF16 weights on the same inputs
(``--bf16``), with and without an adapter, and the timings.

The released kernels are read from a local checkout (``--released``); nothing of it is in this
repository. Their speed depends on the Triton version, so run them once in the environment the
release pins (``--arm released``, no RL-Kernel extension needed) and pass that report to the main
run (``--released-report``): outputs are then compared by digest and both timings are kept.

Weights, recorded inputs and reports stay local: a report holds digests of weight-derived outputs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import statistics
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from benchmarks.vidu_s3._gate import Gate, digest  # noqa: E402
from rl_engine.reference.vidu_s3 import w4a8 as ref  # noqa: E402

BF = torch.bfloat16
FIELDS = ref.W4A8Weight._fields
SHARD = "model-00001-of-00012.safetensors"  # blocks 0 (dense) and 1 (MoE) of Avatar-Pro
RANK = 16  # adapter rank of the LoRA checks


# ----------------------------------------------------------------------------- inputs


def load_released(root: str, name: str):
    path = pathlib.Path(root) / "engine/transformer/triton_ops" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"vidu_s3_released_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def synthetic(n: int, k: int, experts: int | None = None, *, seed: int = 0, top: int = 17):
    g = torch.Generator(device="cuda").manual_seed(seed)
    kp, lead = ref.padded_width(k), () if experts is None else (experts,)

    def ints(low, high, *shape):
        return torch.randint(low, high, shape, generator=g, device="cuda", dtype=torch.uint8)

    return ref.W4A8Weight(
        ref.pack_nibbles(ints(0, 16, *lead, n, kp)),
        ints(1, top + 1, *lead, n, kp // 16),
        torch.rand(*lead, n, generator=g, device="cuda") * 1e-3 + 1e-6,
        torch.rand(*lead, kp, generator=g, device="cuda") * 2 + 0.05,
    )


def activations(m: int, k: int, *, seed: int = 1, dtype=BF) -> torch.Tensor:
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(m, k, generator=g, device="cuda").to(dtype)


def adapter(n: int, k: int, r: int, experts: int | None = None, *, seed: int = 3) -> ref.LowRank:
    g = torch.Generator(device="cuda").manual_seed(seed)
    lead = () if experts is None else (experts,)
    a = torch.randn(*lead, r, k, generator=g, device="cuda") * k**-0.5
    b = torch.randn(*lead, n, r, generator=g, device="cuda") * 0.02
    return ref.LowRank(a.to(BF), b.to(BF), 1.0)


class Plan:
    """Routes ``ids [T, top_k]`` sorted by expert; ``inverse[t, s]`` is the routed row."""

    def __init__(self, ids: torch.Tensor, experts: int):
        flat = ids.flatten()
        order = flat.argsort(stable=True)
        counts = torch.bincount(flat, minlength=experts)
        self.row_index = (order // ids.shape[1]).to(torch.int32)
        self.expert_ids = flat[order].to(torch.int32)
        self.offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)]).to(torch.int32)
        self.inverse = torch.empty_like(order).scatter_(
            0, order, torch.arange(len(order), device=ids.device)
        ).view(ids.shape)  # fmt: skip
        self.counts = counts


def random_routes(tokens: int, experts: int, top_k: int, *, used: int | None = None, seed=7):
    g = torch.Generator(device="cuda").manual_seed(seed)
    pool = torch.randperm(experts, generator=g, device="cuda")[: used or experts]
    return pool[torch.rand(tokens, len(pool), generator=g, device="cuda").argsort(-1)[:, :top_k]]


class Weights:
    """W4A8 tensors of one released shard and the matching BF16 matrices, by module name."""

    def __init__(self, quantized: str, bf16: str | None):
        from safetensors import safe_open

        self._open = safe_open
        self.path = pathlib.Path(quantized) / SHARD
        self.bf16 = pathlib.Path(bf16) if bf16 else None
        with safe_open(str(self.path), "pt") as f:
            self.modules = sorted(
                k[: -len(".inv_smooth")]
                for k in f.keys()
                if k.endswith(".inv_smooth") and k.split(".")[1] in ("0", "1")
            )

    def quantized(self, module: str) -> tuple[str, list[ref.W4A8Weight]]:
        """``(partition, rank shards)``; partition is ``whole``, ``column`` or ``row``."""
        with self._open(str(self.path), "pt") as f:
            w = ref.W4A8Weight(*(f.get_tensor(f"{module}.{x}").cuda() for x in FIELDS))
        lead = 1 if ".experts." in module else 0
        if w.weight.dim() == 2 + lead:
            return "whole", [w]
        shared = w.inv_smooth.dim() == 1 + lead
        shards = [
            ref.W4A8Weight(
                w.weight[i], w.group_scale[i], w.channel_scale[i],
                w.inv_smooth if shared else w.inv_smooth[i],
            )
            for i in range(len(w.weight))
        ]  # fmt: skip
        return "column" if shared else "row", shards

    def full_bf16(self, module: str, partition: str) -> torch.Tensor:
        """The unsharded BF16 matrix, ``[N, K]`` or ``[E, N, K]``."""
        assert self.bf16 is not None
        index = json.loads((self.bf16 / "model.safetensors.index.json").read_text())["weight_map"]
        key = f"{module}.weight"
        with self._open(str(self.bf16 / index[key]), "pt") as f:
            w = f.get_tensor(key).cuda()
        if ".experts." in module:  # stored [tp, E, in, out]
            w = w.transpose(-1, -2)
        if partition == "whole":
            return w
        return torch.cat(list(w), dim=-2 if partition == "column" else -1).contiguous()


# ----------------------------------------------------------------------------- arms


class Arms:
    def __init__(self, gate: Gate, a: argparse.Namespace):
        self.gate, self.kernel_arm = gate, a.arm == "kernel"
        self.rounds, self.iters = (3, 5) if a.quick else (5, 20)
        self.dense = load_released(a.released, "w4a8") if a.released else None
        self.moe = load_released(a.released, "moe") if a.released else None
        self.other = json.loads(pathlib.Path(a.released_report).read_text()) if (
            a.released_report
        ) else None  # fmt: skip
        self.spread: dict[str, dict[str, float]] = {}
        self.mismatch: dict[str, dict[str, float]] = {}
        self.ops = None
        if self.kernel_arm:
            from rl_engine.kernels.ops.cuda.moe import vidu_w4a8

            self.ops = vidu_w4a8

    def compare(self, name: str, ours, reference, released, *, k: int | None = None) -> None:
        """Bitwise kernel vs reference vs release, in this process and against the other report."""
        if released is not None:
            self.gate.digest(name, released)
            self.gate.bitwise(f"{name}: release == reference", released, reference)
        if self.kernel_arm:
            self.gate.bitwise(f"{name}: kernel == reference", ours, reference)
            if self.other is not None:
                want = self.other["digests"].get(name)
                got = digest(ours)
                self.gate.flag(
                    f"{name}: kernel == release in its own environment", got == want, kind="bitwise"
                )

    def time(self, name: str, fn) -> None:
        """Warm device time: ``rounds`` x ``iters`` calls, each timed with CUDA events."""
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        medians, every = [], []
        for _ in range(self.rounds):
            events = []
            for _ in range(self.iters):
                s, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                s.record()
                fn()
                e.record()
                events.append((s, e))
            torch.cuda.synchronize()
            ms = [s.elapsed_time(e) for s, e in events]
            medians.append(statistics.median(ms))
            every += ms
        row = {
            "median": statistics.median(medians),
            "round_min": min(medians), "round_max": max(medians),
            "min": min(every), "max": max(every), "calls": len(every),
        }  # fmt: skip
        self.spread[name] = row
        self.gate.timings[name] = row["median"]
        print(f"[time] {name}: {row}", flush=True)

    # one call per arm; ``None`` when an arm is not available
    def run_dense(self, x, w, lora=None):
        return self.ops.w4a8_linear(x, w, lora=lora) if self.ops else None

    def run_grouped(self, x, w, plan: Plan, *, gather: bool, lora=None, routes=None):
        if self.ops is None:
            return None
        index = plan.row_index if gather else None
        routes = plan.offsets if routes is None else routes
        # The plan built the index, so the range check (a host sync) stays out of the timings.
        return self.ops.grouped_w4a8_linear(
            x, w, routes, row_index=index, lora=lora, check_range=False
        )

    def released_dense(self, x, w):
        # One K128 block crashes the compiler of newer Triton versions; the pinned one runs it.
        if self.dense is None or (self.kernel_arm and w.inv_smooth.shape[-1] == ref.K_BLOCK):
            return None
        return self.dense.w4a8_linear(x, *w)


def released_grouped(arms: Arms, x, w, ids, plan: Plan, *, gather: bool):
    """Released grouped output, moved to the order of ``plan`` (its own row order is not fixed)."""
    if arms.moe is None:
        return None
    routing = arms.moe.dispatch(ids, w.weight.shape[0])
    to_plan = torch.empty_like(plan.inverse.flatten())
    to_plan[plan.inverse.flatten()] = routing.reverse_indices.flatten().long()
    if not gather:  # x holds one row per route in plan order
        rows = torch.empty_like(x)
        rows[to_plan] = x
        x = rows
    return arms.moe.grouped_w4a8_linear(x, *w, routing, gather=gather)[to_plan]


# ----------------------------------------------------------------------------- sections


def synthetic_checks(arms: Arms, quick: bool) -> None:
    gate = arms.gate
    shapes = [(5, 192, 4096, 17), (300, 200, 300, 255), (129, 65, 1000, 255), (3, 7, 100, 17)]
    if not quick:
        shapes += [(1024, 3072, 4096, 17), (257, 4096, 6144, 17), (64, 128, 24576, 17)]
    for m, n, k, top in shapes:
        for dtype in (BF, torch.float16, torch.float32):
            w, x = synthetic(n, k, top=top), activations(m, k, dtype=dtype)
            name = f"synthetic.dense.{m}x{k}->{n}.{str(dtype)[6:]}.g{top}"
            arms.compare(
                name, arms.run_dense(x, w), ref.w4a8_linear(x, w), arms.released_dense(x, w)
            )
    cases = [(90, 16, 4, 5, 520, 130), (700, 8, 3, None, 300, 200), (1, 32, 8, None, 1920, 256)]
    if not quick:
        cases += [(1024, 256, 8, None, 4096, 512), (1024, 256, 8, 40, 512, 4096)]
    for tokens, experts, top_k, used, k, n in cases:
        ids = random_routes(tokens, experts, top_k, used=used)
        plan, w, x = Plan(ids, experts), synthetic(n, k, experts), activations(tokens, k)
        name = f"synthetic.grouped.t{tokens}.e{experts}.used{used or experts}.{k}->{n}"
        want = ref.grouped_w4a8_linear(x, w, plan.expert_ids, row_index=plan.row_index)
        arms.compare(
            name,
            arms.run_grouped(x, w, plan, gather=True),
            want,
            released_grouped(arms, x, w, ids, plan, gather=True),
        )
        if arms.ops:
            lora = adapter(n, k, 5, experts)
            gate.bitwise(
                f"{name}.lora: kernel == reference",
                arms.run_grouped(x, w, plan, gather=True, lora=lora),
                ref.grouped_w4a8_linear(x, w, plan.expert_ids, row_index=plan.row_index, lora=lora),
            )
            gate.flag(f"{name}: experts without rows", True, gated=False,
                      empty=int((plan.counts == 0).sum()))  # fmt: skip


def dense_invariance(arms: Arms, name: str, x, w, lora=None) -> None:
    if arms.ops is None:
        return
    gate, run = arms.gate, arms.run_dense
    full = run(x, w, lora)
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(5)).cuda()
    gate.bitwise(f"{name}: row order", run(x[perm], w, lora), full[perm], kind="invariant")
    picks = sorted({0, 1, len(x) // 2, len(x) - 1})
    alone = torch.cat([run(x[i : i + 1], w, lora) for i in picks])
    gate.bitwise(f"{name}: row alone", alone, full[picks], kind="invariant")
    gate.bitwise(f"{name}: tile offset", run(x[5:], w, lora), full[5:], kind="invariant")
    n = len(w.weight)
    cut = [slice(0, n // 3), slice(n // 3, n)]
    if n >= 3:
        parts = [
            run(
                x,
                ref.W4A8Weight(w.weight[c], w.group_scale[c], w.channel_scale[c], w.inv_smooth),
                None if lora is None else lora._replace(b=lora.b[c]),
            )
            for c in cut
        ]
        gate.bitwise(f"{name}: column tiling", torch.cat(parts, 1), full, kind="invariant")


def grouped_invariance(arms: Arms, name: str, x, w, ids, lora=None) -> None:
    if arms.ops is None:
        return
    gate, experts = arms.gate, w.weight.shape[0]

    def run(tokens):
        plan = Plan(ids[tokens], experts)
        return arms.run_grouped(x[tokens], w, plan, gather=True, lora=lora)[plan.inverse]

    every = torch.arange(len(x), device="cuda")
    full = run(every)
    perm = every[torch.randperm(len(x), generator=torch.Generator().manual_seed(6)).cuda()]
    gate.bitwise(f"{name}: token order", run(perm), full[perm], kind="invariant")
    for i in (0, len(x) - 1):
        one = every[i : i + 1]
        gate.bitwise(f"{name}: token {i} alone", run(one), full[one], kind="invariant")
    gate.bitwise(f"{name}: a third of the tokens", run(every[::3]), full[::3], kind="invariant")


def nmse(got: torch.Tensor, want: torch.Tensor) -> float:
    d = got.double() - want.double()
    return (d.square().sum() / want.double().square().sum()).item()


def report_gap(arms: Arms, name: str, w4a8: torch.Tensor, bf16: torch.Tensor) -> None:
    """A measured mismatch: recorded, not gated, and never a pass."""
    row = {
        "nmse": nmse(w4a8, bf16),
        "differing": (w4a8 != bf16).double().mean().item(),
        "max_abs": (w4a8.double() - bf16.double()).abs().max().item(),
    }
    arms.mismatch[name] = row
    print(f"[gap ] {name}: {row}", flush=True)


def rank_sum(parts: list[torch.Tensor]) -> torch.Tensor:
    """BF16 sum over ranks in rank order (the release uses a BF16 all-reduce)."""
    out = parts[0]
    for p in parts[1:]:
        out = out + p
    return out


def real_dense(arms: Arms, weights: Weights, inputs: dict) -> None:
    gate = arms.gate
    hidden: dict[str, list[torch.Tensor]] = {}
    for module in weights.modules:
        if ".experts." in module:
            continue
        key = f"{module}@video" if f"{module}@video" in inputs else module
        x = inputs[key].cuda()
        partition, shards = weights.quantized(module)
        short = module.replace("vidu_blocks.", "block")
        if module.endswith("linear_fc2"):
            local = hidden.pop(module[: -len("linear_fc2")])
        elif partition == "row":
            local = list(x.chunk(len(shards), dim=1))
        else:
            local = [x] * len(shards)
        local = [t.contiguous() for t in local]
        outs = []
        for rank, (xr, w) in enumerate(zip(local, shards)):
            want = ref.w4a8_linear(xr, w)
            outs.append(want)
            name = f"real.{short}.rank{rank}"
            arms.compare(name, arms.run_dense(xr, w), want, arms.released_dense(xr, w))
        if module.endswith("linear_fc1"):
            hidden[module[: -len("linear_fc1")]] = [F.gelu(o) for o in outs]
        product = [int(ref.effective_weight(w, wrap=False).abs().max()) for w in shards]
        gate.flag(f"real.{short}: |nibble * scale| <= 127", max(product) <= 127, gated=False,
                  largest=max(product), partition=partition)  # fmt: skip
        whole = torch.cat(outs, dim=1) if partition == "column" else rank_sum(outs)
        if partition == "column" and arms.ops:
            joined = ref.W4A8Weight(
                *(torch.cat([s[i] for s in shards]) for i in range(3)), shards[0].inv_smooth
            )
            gate.bitwise(f"real.{short}: joined shards == shards", arms.run_dense(x, joined), whole)
        if partition == "row":
            same = all(torch.equal(shards[0].channel_scale, s.channel_scale) for s in shards[1:])
            gate.flag(f"real.{short}: ranks share channel scales", same, gated=False)
        if weights.bf16 is not None:
            full = weights.full_bf16(module, partition)
            n = full.shape[0]
            if partition == "column" and whole.shape[1] > n:
                pad = whole[:, n:]
                gate.flag(f"real.{short}: TP padding columns are zero", not pad.any(),
                          columns=pad.shape[1])  # fmt: skip
            report_gap(arms, f"{short}", whole[:, :n], F.linear(x, full))
            if module.endswith("0.self_attention.x_qkv") and arms.ops:
                real_lora(arms, short, x, shards, full)
        w, xr = shards[0], local[0]
        if ".x_qkv" in module or ".x_mlp" in module:
            dense_invariance(arms, f"real.{short}", xr, w)
        if module.startswith("vidu_blocks.0.") and (".x_" in module or ".a_mlp" in module):
            time_dense(arms, short, xr, w)


def real_lora(arms: Arms, short: str, x, shards, full) -> None:
    """Order of the adapter term on real weights, and its effect on W4A8 and BF16 bases."""
    gate, w = arms.gate, shards[0]
    n, k = w.weight.shape[0], x.shape[1]
    lora = adapter(n, k, RANK)
    got, plain = arms.run_dense(x, w, lora), arms.run_dense(x, w)
    gate.bitwise(f"real.{short}.lora: kernel == reference", got, ref.w4a8_linear(x, w, lora=lora))
    zero = lora._replace(b=torch.zeros_like(lora.b))
    gate.bitwise(f"real.{short}.lora: B = 0 is the base", arms.run_dense(x, w, zero), plain)
    dense_invariance(arms, f"real.{short}.lora", x, w, lora)
    low = ref.low_rank(x, lora)
    twice = (plain.float() + low).to(BF)  # rounding the base first would be another contract
    gate.flag(f"real.{short}.lora: adding after the base is rounded", torch.equal(twice, got),
              gated=False, differing=(twice != got).double().mean().item())  # fmt: skip
    base32 = F.linear(x.float(), full[:n].float())
    bf16, bf16_lora = base32.to(BF), (base32 + low).to(BF)
    report_gap(arms, f"{short}.lora", got, bf16_lora)
    report_gap(
        arms, f"{short}.lora_delta", got.float() - plain.float(), bf16_lora.float() - bf16.float()
    )


def real_moe(arms: Arms, weights: Weights, inputs: dict) -> None:
    gate, block = arms.gate, "vidu_blocks.1.x_mlp"
    x = inputs[f"{block}.experts@video"].cuda()
    ids, mix = (t.cuda() for t in inputs[f"{block}.routing@video"])
    _, first = weights.quantized(f"{block}.experts.linear_fc1")
    _, second = weights.quantized(f"{block}.experts.linear_fc2")
    experts = first[0].weight.shape[0]
    plan = Plan(ids, experts)
    gate.flag("real.block1.moe: routing", True, gated=False, tokens=len(x), rows=ids.numel(),
              empty_experts=int((plan.counts == 0).sum()),
              largest=int(plan.counts.max()))  # fmt: skip
    ranks, hidden = [], []
    for rank, (w1, w2) in enumerate(zip(first, second)):
        want = ref.grouped_w4a8_linear(x, w1, plan.expert_ids, row_index=plan.row_index)
        name = f"real.block1.experts.fc1.rank{rank}"
        arms.compare(name, arms.run_grouped(x, w1, plan, gather=True), want,
                     released_grouped(arms, x, w1, ids, plan, gather=True))  # fmt: skip
        hidden.append(want)
        h = F.gelu(want)
        want = ref.grouped_w4a8_linear(h, w2, plan.expert_ids)
        name = f"real.block1.experts.fc2.rank{rank}"
        arms.compare(name, arms.run_grouped(h, w2, plan, gather=False), want,
                     released_grouped(arms, h, w2, ids, plan, gather=False))  # fmt: skip
        ranks.append(combine(want, plan, mix))
        if rank == 0:
            time_grouped(arms, x, h, w1, w2, ids, plan)
    grouped_invariance(arms, "real.block1.experts.fc1", x, first[0], ids)
    if arms.ops:
        lora = adapter(first[0].weight.shape[1], x.shape[1], RANK, experts)
        gate.bitwise(
            "real.block1.experts.fc1.lora: kernel == reference",
            arms.run_grouped(x, first[0], plan, gather=True, lora=lora),
            ref.grouped_w4a8_linear(
                x, first[0], plan.expert_ids, row_index=plan.row_index, lora=lora
            ),
        )
        zero = lora._replace(b=torch.zeros_like(lora.b))
        gate.bitwise(
            "real.block1.experts.fc1.lora: B = 0 is the base",
            arms.run_grouped(x, first[0], plan, gather=True, lora=zero),
            hidden[0],
        )
        grouped_invariance(arms, "real.block1.experts.fc1.lora", x, first[0], ids, lora)
    if weights.bf16 is None:
        return
    fc1 = weights.full_bf16(f"{block}.experts.linear_fc1", "column")
    fc2 = weights.full_bf16(f"{block}.experts.linear_fc2", "row")
    h_bf = torch.empty(ids.numel(), fc1.shape[1], dtype=BF, device="cuda")
    out = torch.empty(ids.numel(), fc2.shape[1], dtype=BF, device="cuda")
    for e in range(experts):
        at = slice(int(plan.offsets[e]), int(plan.offsets[e + 1]))
        if at.stop > at.start:
            h_bf[at] = F.linear(x[plan.row_index[at].long()], fc1[e])
            out[at] = F.linear(F.gelu(h_bf[at]), fc2[e])
    whole = torch.cat(hidden, dim=1)
    pad = whole[:, h_bf.shape[1] :]
    gate.flag("real.block1.experts.fc1: TP padding columns are zero", not pad.any(),
              columns=pad.shape[1])  # fmt: skip
    report_gap(arms, "block1.experts.fc1", whole[:, : h_bf.shape[1]], h_bf)
    report_gap(arms, "block1.moe_output", rank_sum(ranks), combine(out, plan, mix))


def combine(rows: torch.Tensor, plan: Plan, mix: torch.Tensor) -> torch.Tensor:
    acc = torch.zeros(len(plan.inverse), rows.shape[1], device=rows.device)
    for slot in range(plan.inverse.shape[1]):
        acc += rows[plan.inverse[:, slot]].float() * mix[:, slot : slot + 1]
    return acc.to(rows.dtype)


# ----------------------------------------------------------------------------- timing


def time_dense(arms: Arms, short: str, x, w) -> None:
    name = f"{short} {x.shape[0]}x{x.shape[1]}->{len(w.weight)}"
    if arms.dense:
        arms.time(f"{name} | release", lambda: arms.released_dense(x, w))
    if arms.ops:
        arms.time(f"{name} | kernel", lambda: arms.run_dense(x, w))
        lora = adapter(len(w.weight), x.shape[1], RANK)
        arms.time(f"{name} | kernel+lora", lambda: arms.run_dense(x, w, lora))
        full = torch.randn(len(w.weight), x.shape[1], device="cuda").to(BF)
        arms.time(f"{name} | bf16 F.linear", lambda: F.linear(x, full))


def time_grouped(arms: Arms, x, h, w1, w2, ids, plan: Plan) -> None:
    a = f"block1.experts.fc1 {len(h)}x{x.shape[1]}->{w1.weight.shape[1]}"
    b = f"block1.experts.fc2 {len(h)}x{h.shape[1]}->{w2.weight.shape[1]}"
    if arms.moe:
        routing = arms.moe.dispatch(ids, w1.weight.shape[0])
        arms.time("block1 routing plan | release", lambda: arms.moe.dispatch(ids, len(w1.weight)))
        arms.time(
            f"{a} | release", lambda: arms.moe.grouped_w4a8_linear(x, *w1, routing, gather=True)
        )
        arms.time(f"{b} | release", lambda: arms.moe.grouped_w4a8_linear(h, *w2, routing))
    if arms.ops:
        # Like the release's ``dispatch``, the plan is built once per routing, outside fc1 and fc2.
        routes = arms.ops.plan_rows(plan.offsets, len(h), check_range=False)
        arms.time(
            "block1 routing plan | kernel",
            lambda: arms.ops.plan_rows(plan.offsets, len(h), check_range=False),
        )
        for label, lora in (("kernel", False), ("kernel+lora", True)):
            l1 = adapter(w1.weight.shape[1], x.shape[1], RANK, len(w1.weight)) if lora else None
            l2 = adapter(w2.weight.shape[1], h.shape[1], RANK, len(w2.weight)) if lora else None
            opt1 = {"gather": True, "lora": l1, "routes": routes}
            opt2 = {"gather": False, "lora": l2, "routes": routes}
            arms.time(f"{a} | {label}", lambda: arms.run_grouped(x, w1, plan, **opt1))
            arms.time(f"{b} | {label}", lambda: arms.run_grouped(h, w2, plan, **opt2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--arm", choices=("kernel", "released"), default="kernel")
    ap.add_argument("--released", help="root of a checkout of the released engine")
    ap.add_argument("--released-report", help="JSON of an earlier --arm released run")
    ap.add_argument("--quantized", help="avatar-pro/backbone/quantized (first shard)")
    ap.add_argument("--bf16", help="avatar-pro/backbone/bf16")
    ap.add_argument("--inputs", help="recorded module inputs (torch.save dict)")
    ap.add_argument("--out")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("needs a CUDA device")
    if a.arm == "released" and not a.released:
        sys.exit("--arm released needs --released")
    if a.quantized and not a.inputs:
        sys.exit("--quantized needs --inputs")
    gate = Gate("row21_w4a8")
    arms = Arms(gate, a)
    with torch.no_grad():
        synthetic_checks(arms, a.quick)
        w, x = synthetic(200, 1000), activations(517, 1000)
        for lora in (None, adapter(200, 1000, 5)):
            tag = "synthetic.dense" + (".lora" if lora else "")
            dense_invariance(arms, tag, x, w, lora)
        ids = random_routes(300, 16, 4)
        x, w = activations(300, 520), synthetic(130, 520, 16)
        grouped_invariance(arms, "synthetic.grouped", x, w, ids)
        if a.quantized:
            weights = Weights(a.quantized, a.bf16)
            inputs = torch.load(a.inputs, weights_only=True)
            real_dense(arms, weights, inputs)
            real_moe(arms, weights, inputs)
    code = gate.finish(None)
    if a.out:
        report = gate.report() | {"arm": a.arm, "spread_ms": arms.spread, "gap": arms.mismatch}
        if arms.other is not None:
            report["released_env"] = {
                k: arms.other[k] for k in ("torch", "triton", "python", "spread_ms", "pass")
            }
        out = pathlib.Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=1))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
