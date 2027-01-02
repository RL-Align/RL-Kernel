# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 22 gate: INT8 W8A8 linear, kernel == reference == released kernel.

Parts (``--parts``):

* ``synthetic``: every released layer shape and group size, odd shapes, three dtypes, extreme
  activations, batch / order / tile / context-parallel invariance;
* ``weights``: every INT8 layer of one released export (``--export``) on seeded activations;
* ``recorded``: the activations ``row22_int8_record.py`` saved from the released engine;
* ``gap``: INT8 against the BF16 weights on those activations. This is a **measured mismatch**,
  never a pass: its checks are ``gated=False``. The refiners have no published BF16 weights, so
  they have no such row.

``bitwise`` compares raw bytes with the released kernel; against the PyTorch reference a NaN
matches any NaN (PyTorch writes another payload).
"""

from __future__ import annotations

import argparse
import math

import torch
import torch.nn.functional as F

from benchmarks.vidu_s3 import _int8_common as C
from benchmarks.vidu_s3._gate import Gate
from rl_engine.backends.cuda.vidu_s3 import int8_linear as K
from rl_engine.reference.vidu_s3 import int8_linear as R

BF = torch.bfloat16
ROWS = (1, 7, 27, 154, 254, 774)


def raw(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view({1: torch.int8, 2: torch.int16, 4: torch.int32}[t.element_size()])


def nan_free(t: torch.Tensor) -> torch.Tensor:
    return (
        torch.where(torch.isnan(t), torch.full_like(t, math.nan), t) if t.is_floating_point() else t
    )


def differ(a: torch.Tensor, b: torch.Tensor) -> int:
    if a.shape != b.shape or a.dtype != b.dtype:
        return max(a.numel(), 1)
    return int((raw(a) != raw(b)).sum())


class Row22(Gate):
    def three_way(self, name: str, x, weight, scale, ops, *, reference: bool = True) -> None:
        """Quantized rows, scales and outputs of the kernel, the released kernel, the reference."""
        group = weight.shape[1] // scale.shape[1]
        q, s = K.quantize(x, group)
        self.rows(name, q, s, weight, scale, x.dtype, ops, reference=reference, x=x)

    def rows(self, name, q, s, weight, scale, dtype, ops, *, reference=True, x=None) -> None:
        group = weight.shape[1] // scale.shape[1]
        y = K.linear_prequantized(q, s, weight, scale, dtype=dtype)
        bad = {
            "released": differ(y, ops.int8_linear_prequantized(q, s, weight, scale, dtype=dtype))
        }
        if x is not None:
            rel_q, rel_s = ops.int8_quantize_groups(x, group)
            bad["released_quantize"] = differ(q, rel_q) + differ(s, rel_s)
            bad["linear"] = differ(y, K.linear(x, weight, scale).reshape(y.shape))
        if reference:
            bad["reference"] = differ(nan_free(y), nan_free(R.matmul(q, s, weight, scale, dtype)))
            if x is not None:
                ref_q, ref_s = R.quantize(x, group)
                bad["reference_quantize"] = differ(q, ref_q) + differ(nan_free(s), nan_free(ref_s))
        info = {"rows": q.shape[0], "n": weight.shape[0], "k": q.shape[1], "group": group}
        self.flag(name, not any(bad.values()), kind="bitwise", mismatched=bad, **info)


def make_layer(n: int, k: int, group: int, seed: int):
    g = torch.Generator("cuda").manual_seed(seed)
    w = torch.randint(-127, 128, (n, k), generator=g, device="cuda", dtype=torch.int8)
    return w, torch.rand(n, k // group, generator=g, device="cuda") * 2e-3 + 1e-6


def make_rows(m: int, k: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    g = torch.Generator("cuda").manual_seed(seed)
    x = torch.randn(m, k, generator=g, device="cuda")
    return (x * torch.logspace(-3, 2, m, device="cuda")[:, None]).to(dtype)


def extreme_rows(k: int, dtype: torch.dtype) -> torch.Tensor:
    x = torch.zeros(12, k)
    big = torch.finfo(dtype).max
    x[1] = -0.0
    x[2], x[3], x[4], x[5] = 1e-6, 9.9e-7, 1e-40, 3.0
    x[6], x[7] = big, -big
    x[8] = torch.arange(k) - k / 2
    x[9, 5], x[10, 70], x[11, k - 1] = math.inf, -math.inf, math.nan
    x[9, 6], x[10, 71] = 1.0, -1.0
    return x.to(dtype).cuda()


def synthetic(gate: Row22, ops) -> None:
    for layer, spec in R.RELEASED_LAYERS.items():
        w, ws = make_layer(*spec, seed=1)
        for m in ROWS:
            x = make_rows(m, spec.width, BF, seed=m)
            gate.three_way(f"released_shape.{layer}.m{m}", x, w, ws, ops)
    for dtype in (BF, torch.float16, torch.float32):
        short = str(dtype).removeprefix("torch.")
        for m, n, k, g in (
            (3, 5, 64, 64),
            (33, 129, 192, 64),
            (65, 300, 640, 128),
            (257, 1, 128, 128),
        ):
            w, ws = make_layer(n, k, g, seed=n)
            gate.three_way(
                f"odd_shape.{short}.g{g}.m{m}.n{n}.k{k}", make_rows(m, k, dtype, 5), w, ws, ops
            )
        for g in R.GROUP_SIZES:
            w, ws = make_layer(300, 512, g, seed=2)
            w[0], w[1], w[2], ws[3] = 127, -127, -128, 0.0
            gate.three_way(f"extreme.{short}.g{g}", extreme_rows(512, dtype), w, ws, ops)
            ws *= 1e-36  # products below the normal FP32 range must not be flushed differently
            gate.three_way(f"subnormal_scales.{short}.g{g}", extreme_rows(512, dtype), w, ws, ops)
    spec = R.RELEASED_LAYERS["linear_fc2"]
    w, ws = make_layer(*spec, seed=3)
    invariance(gate, "synthetic.linear_fc2", make_rows(774, spec.width, BF, 9), w, ws)


def invariance(gate: Row22, name: str, x: torch.Tensor, w: torch.Tensor, ws: torch.Tensor) -> None:
    group = w.shape[1] // ws.shape[1]
    full = K.linear(x, w, ws)
    m = x.shape[0]

    def check(what: str, got: torch.Tensor, want: torch.Tensor) -> None:
        gate.flag(f"{name}.{what}", differ(got, want) == 0, kind="invariant", rows=m)

    picks = sorted({0, 1, m // 3, m // 2, m - 1})
    check("row_alone", torch.cat([K.linear(x[i : i + 1], w, ws) for i in picks]), full[picks])
    g = torch.Generator().manual_seed(0)
    order = torch.randperm(m, generator=g).cuda()
    check("row_order", K.linear(x[order], w, ws), full[order])
    q, s = K.quantize(x, group)
    for tile in (32, 64):
        got = K.linear_prequantized(q, s, w, ws, dtype=x.dtype, tile_rows=tile)
        check(f"tile_{tile}_rows", got, full)
    parts = [K.quantize(p, group) for p in x.chunk(4)]
    gathered = [torch.cat(t) for t in zip(*parts)]
    check("quantized_in_4_parts", K.linear_prequantized(*gathered, w, ws, dtype=x.dtype), full)
    n = w.shape[0]
    shards = [slice(i * n // 4, (i + 1) * n // 4) for i in range(4)]
    split = [K.linear_prequantized(q, s, w[c], ws[c], dtype=x.dtype) for c in shards]
    check("columns_in_4_shards", torch.cat(split, 1), full)
    check("repeat", K.linear(x, w, ws), full)


def every_layer(gate: Row22, ops, export: str, root: str, rows: int, part: str) -> None:
    exp = C.Export(f"{root}/{C.EXPORTS[export]}")
    layers = exp.int8_layers()
    index, count = (int(v) for v in part.split("/"))
    shapes = set()
    for i, layer in enumerate(layers):
        if i % count != index:
            continue
        w, ws = exp.int8(layer)
        shapes.add((*w.shape, w.shape[1] // ws.shape[1]))
        gate.three_way(f"{export}.{layer}", make_rows(rows, w.shape[1], BF, i), w, ws, ops)
        finite = bool(torch.isfinite(ws).all()) and int(w.min()) >= -127
        if not finite:
            gate.flag(f"{export}.{layer}.range", False, kind="check")
    known = {(s.out, s.width, s.group) for s in R.RELEASED_LAYERS.values()}
    gate.flag(f"{export}.shapes_are_the_released_ones", shapes <= known, shapes=sorted(shapes))
    gate.note(f"{export}: {len(layers)} INT8 layers in the export")


def recorded_calls(gate: Row22, ops, export: str, root: str, captures: str) -> None:
    exp = C.Export(f"{root}/{C.EXPORTS[export]}")
    role = "refiner" if export.startswith("refiner") else "backbone"
    tested: set[str] = set()
    for name, call in C.recorded(captures, role):
        w, ws = exp.int8(call["layer"])
        w, ws = (t[call["first"] : call["first"] + call["n"]] for t in (w, ws))
        # The reference is slow in FP64 at refiner size: check it on the first 512 rows.
        if "x" in call:
            x = call["x"].cuda()
            gate.three_way(f"{export}.{name}", x, w, ws, ops, reference=x.shape[0] <= 1024)
            stream = C.stream_of(call["layer"])
            if x.shape[0] >= 7 and stream not in tested:
                tested.add(stream)
                invariance(gate, f"{export}.{name}", x, w, ws)
        else:
            q, s = call["q"].cuda(), call["s"].cuda()
            gate.rows(f"{export}.{name}", q, s, w, ws, BF, ops, reference=False)
            x = None
        if (x if x is not None else q).shape[0] > 1024 or "q" in call:
            if x is not None:
                gate.three_way(f"{export}.{name}.first512", x[:512], w, ws, ops)
            else:
                gate.rows(f"{export}.{name}.first512", q[:512], s[:512], w, ws, BF, ops)


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def gap(gate: Row22, export: str, root: str, bf16_root: str, captures: str) -> None:
    """INT8 layer against the BF16 layer on the same recorded input: how far apart, and why."""
    exp = C.Export(f"{root}/{C.EXPORTS[export]}")
    bf16 = C.Export(f"{bf16_root}/{export}/backbone/bf16")
    for name, call in C.recorded(captures, "backbone"):
        if "x" not in call:
            continue
        layer = call["layer"]
        w, ws = exp.int8(layer)
        ref_w, x = bf16.get(layer + ".weight"), call["x"].cuda()
        group = w.shape[1] // ws.shape[1]
        want = F.linear(x, ref_w)
        got = K.linear(x, w, ws)
        exact = x.double() @ ref_w.double().t()
        deq = R.dequantize(w, ws)
        q, s = K.quantize(x, group)
        x_deq = q.float() * s.repeat_interleave(group, dim=1)
        own = ref_w.float().view(w.shape[0], -1, group).abs().amax(-1) / 127.0
        step = (deq - ref_w.float()).abs() / ws.repeat_interleave(group, dim=1)
        gate.flag(
            f"{export}.{name}",
            False,
            kind="mismatch",
            gated=False,
            stream=C.stream_of(layer),
            block=int(layer.split(".")[1]),
            rows=x.shape[0],
            rel_l2=rel(got, want),
            bf16_rounding_rel_l2=rel(want, exact),
            weight_only_rel_l2=rel(x.double() @ deq.double().t(), exact),
            activation_only_rel_l2=rel(x_deq.double() @ ref_w.double().t(), exact),
            equal_fraction=(got == want).float().mean().item(),
            max_abs=(got.float() - want.float()).abs().max().item(),
            want_max=want.float().abs().max().item(),
            weight_rel_l2=rel(deq, ref_w),
            weight_max_steps=step.max().item(),
            weight_scale_rel_diff=((ws - own).abs() / ws).max().item(),
        )


def model_gap(gate: Row22, name: str, int8_dir: str, bf16_dir: str) -> None:
    """The released backbone in INT8 and in BF16, same request and noise: velocities and latents."""
    a, b = (torch.load(f"{d}/latents.pt", weights_only=True) for d in (int8_dir, bf16_dir))
    if len(a["velocities"]) != len(b["velocities"]) or len(a["latents"]) != len(b["latents"]):
        raise ValueError("the two recordings are not the same rollout")

    def add(what: str, x: torch.Tensor, y: torch.Tensor, **info) -> None:
        equal = (x == y).float().mean().item()
        info.update(rel_l2=rel(x, y), max_abs=(x - y).abs().max().item(), equal_fraction=equal)
        gate.flag(f"{name}.{what}", False, kind="mismatch", gated=False, **info)

    for i, (x, y) in enumerate(zip(a["velocities"], b["velocities"])):
        same_input = torch.equal(x["input"], y["input"])
        add(f"velocity{i}", x["velocity"], y["velocity"], step=x["step"], same_input=same_input)
    for i, (x, y) in enumerate(zip(a["latents"], b["latents"])):
        add(f"latent{i}", x, y, chunk=i)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--upstream", required=True, help="released source checkout")
    ap.add_argument("--parts", nargs="+", default=["synthetic"])
    ap.add_argument("--export", choices=sorted(C.EXPORTS))
    ap.add_argument("--weights", help="model root holding the quantized exports")
    ap.add_argument("--bf16-weights", help="root holding <variant>/backbone/bf16")
    ap.add_argument("--captures", help="folder written by row22_int8_record.py")
    ap.add_argument("--latents", nargs=2, metavar=("INT8_DIR", "BF16_DIR"), help="gap part")
    ap.add_argument("--rows", type=int, default=96, help="rows per layer in the weights part")
    ap.add_argument("--slice", default="0/1", help="i/n: every n-th layer of the weights part")
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    ops = C.released_ops(a.upstream)
    gate = Row22("vidu_s3.int8_w8a8_linear (RFC #1015 row 22)")
    if "synthetic" in a.parts:
        synthetic(gate, ops)
    if "weights" in a.parts:
        every_layer(gate, ops, a.export, a.weights, a.rows, a.slice)
    if "recorded" in a.parts:
        recorded_calls(gate, ops, a.export, a.weights, a.captures)
    if "gap" in a.parts:
        if a.export.startswith("refiner"):
            ap.error("no BF16 refiner weights are published, so the refiner has no gap to measure")
        gap(gate, a.export, a.weights, a.bf16_weights, a.captures)
        if a.latents:
            model_gap(gate, f"{a.export}.rollout", *a.latents)
    code = gate.finish(a.out)
    raise SystemExit(0 if a.parts == ["gap"] else code)


if __name__ == "__main__":
    main()
