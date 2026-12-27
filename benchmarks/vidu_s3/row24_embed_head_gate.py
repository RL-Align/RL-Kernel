# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""RFC #1015 row 24 gate: video patch embed, audio embed, velocity head, unpatchify.

For every backbone (real weights with ``--checkpoint``, synthetic ones without), on one frame
(1560 tokens, an Editing chunk) and three frames (4680 tokens, an Avatar chunk) of a 30 x 52
latent, and on 8 and 25 audio tokens:

* ``accuracy``: output and every gradient against fp64, no worse than the eager BF16 path;
* ``deterministic``: forward and backward repeat bit for bit;
* ``invariant``: a row alone, in a slice, or in a permuted batch keeps its output and input
  gradient (the eager path is measured the same way and only reported);
* ``bitwise``: the fused kernels against the chain ``strict_linear`` + strict norm (gated for
  Pro; Mini adds its statistics in another order), and the scale table against the release's
  CPU arithmetic;
* patchify / unpatchify: exact inverses, bit patterns included.

``timings_ms`` holds two numbers per operator and path. ``gpu``: event time behind a long
matmul, so that the queue is full and host launches do not count, which is the situation inside
a streaming chunk. ``wall``: the same calls on an idle GPU, launches included.

Usage: ``python benchmarks/vidu_s3/row24_embed_head_gate.py --out r.json [--checkpoint ROOT]
[--variants avatar-mini ...]`` with ``ROOT/<variant>/backbone/bf16``. No weight-derived value
but error norms and mismatch counts leaves the process.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

_HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE.parents[1]), str(_HERE)]

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from _gate import Gate, rand  # noqa: E402

from rl_engine.backends.cuda.vidu_s3 import dense_mlp, embed_head  # noqa: E402
from rl_engine.models.vidu_s3 import streaming as S  # noqa: E402
from rl_engine.models.vidu_s3 import strict_kernels as SK  # noqa: E402
from rl_engine.models.vidu_s3.config import preset  # noqa: E402
from rl_engine.reference.vidu_s3 import block as B  # noqa: E402
from rl_engine.reference.vidu_s3 import ops  # noqa: E402

BF = torch.bfloat16
VARIANTS = ("avatar-mini", "avatar-pro", "editing-mini", "editing-pro")
GRID = (30, 52)
CHAIN = B.Kernels(linear=dense_mlp.strict_linear, norm=SK._norm)
STRICT = SK.with_embed_head(B.Kernels())


def weights(root: str | None, variant: str, cfg) -> dict[str, torch.Tensor]:
    if root is None:
        return S.random_global_weights(cfg, seed=1, device="cuda")
    from safetensors import safe_open

    ckpt = pathlib.Path(root) / variant / "backbone" / "bf16"
    index = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for name in S.global_weight_shapes(cfg):
        with safe_open(str(ckpt / index[name]), framework="pt", device="cpu") as src:
            out[name] = src.get_tensor(name).cuda()
    return out


class Op:
    """One operator with fixed inputs: ``run(kernels)`` -> output, dx and weight gradients."""

    def __init__(self, cfg, w, kind: str, tokens: int, table, step: int = 2):
        self.cfg, self.w, self.table, self.step, self.kind = cfg, w, table, step, kind
        self.prefix = {"patch": "patch_embed", "audio": "a_embed", "head": "final_layer.linear"}[
            kind
        ]
        width = cfg.hidden_size if kind == "head" else w[f"{self.prefix}.0.weight"].shape[1]
        out = cfg.video_channels if kind == "head" else cfg.hidden_size
        self.x = rand(tokens, width, seed=11, scale=3.0 if kind == "head" else 1.0)
        self.g = rand(tokens, out, seed=12)
        self.names = [n for n in w if n.startswith(self.prefix)]

    def call(self, kernels, x, w, table):
        if self.kind == "head":
            return B.final_layer(self.cfg, w, table, x, self.step, kernels=kernels)
        return B.patch_embed(self.cfg, w, x, self.prefix, kernels=kernels)

    def leaves(self, x, *, table: bool):
        w = {n: self.w[n].clone().requires_grad_(True) for n in self.names}
        t = self.table.clone().requires_grad_(True) if table and self.kind == "head" else self.table
        return x.clone().requires_grad_(True), w, t

    def run(self, kernels, rows=None) -> dict[str, torch.Tensor]:
        x, g = (self.x, self.g) if rows is None else (self.x[rows], self.g[rows])
        x, w, t = self.leaves(x, table=True)
        y = self.call(kernels, x, w, t)
        y.backward(g)
        grads = {n.removeprefix(self.prefix): v.grad for n, v in w.items()}
        if self.kind == "head":
            grads["scale"] = t.grad
        return {"y": y.detach(), "dx": x.grad, **grads}

    def exact(self) -> dict[str, torch.Tensor]:
        x = self.x.double().requires_grad_(True)
        w = {n: self.w[n].double().requires_grad_(True) for n in self.names}
        t = self.table.double().requires_grad_(True)

        def norm(z):
            return z * torch.rsqrt(z.square().mean(-1, keepdim=True) + self.cfg.rms_norm_eps)

        p = self.prefix
        if self.kind == "head":
            y = F.linear(norm(x) * t[self.step], w[f"{p}.weight"], w[f"{p}.bias"])
        else:
            y = norm(F.linear(x, w[f"{p}.0.weight"], w[f"{p}.0.bias"])) * w[f"{p}.1.weight"]
        y.backward(self.g.double())
        grads = {n.removeprefix(p): v.grad for n, v in w.items()}
        if self.kind == "head":
            grads["scale"] = t.grad
        return {"y": y.detach(), "dx": x.grad, **grads}


def timed(fn, *, iters: int = 20, repeats: int = 5) -> dict[str, float]:
    """Median GPU time behind a full queue, and median wall time on an idle GPU."""
    blocker = torch.randn(8192, 8192, device="cuda")
    for _ in range(5):
        fn()
    out: dict[str, float] = {}
    for mode in ("gpu", "wall"):
        ms = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            if mode == "gpu":
                for _ in range(6):
                    blocker @ blocker
            start.record()
            for _ in range(iters):
                fn()
            if mode == "gpu" and start.query():
                raise RuntimeError("the queue ran dry: the GPU time would include launches")
            end.record()
            torch.cuda.synchronize()
            ms.append(start.elapsed_time(end) / iters)
        out[mode] = statistics.median(ms)
    return out


def check_op(gate: Gate, tag: str, op: Op, *, pro: bool) -> None:
    ours, eager, exact = op.run(STRICT), op.run(B.GOLDEN), op.exact()
    for name, value in ours.items():
        gate.accuracy(f"{tag} {name}", value, exact[name], eager[name])
    gate.deterministic(f"{tag} forward and gradients", lambda: list(op.run(STRICT).values()))
    chain = op.run(CHAIN)
    gate.bitwise(f"{tag} y == strict chain", ours["y"], chain["y"], gated=pro)

    n = len(op.x)
    generator = torch.Generator().manual_seed(5)
    perm = torch.randperm(n, generator=generator).cuda()
    picks = {
        "one row": torch.tensor([n // 3], device="cuda"),
        "7 rows": torch.arange(1, 8, device="cuda"),
        "half": torch.arange(n // 2, n, device="cuda"),
        "permuted": perm,
    }
    for label, rows in picks.items():
        for path, kernels, ref in (("", STRICT, ours), ("eager ", B.GOLDEN, eager)):
            part = op.run(kernels, rows)
            for key in ("y", "dx"):
                gate.bitwise(
                    f"{tag} {path}{key}, {label}",
                    part[key],
                    ref[key][rows],
                    gated=not path,
                    kind="invariant",
                )


def time_op(gate: Gate, tag: str, op: Op) -> None:
    for path, kernels in (("native", B.GOLDEN), ("strict", STRICT)):
        with torch.no_grad():
            fwd = timed(lambda: op.call(kernels, op.x, op.w, op.table))
        x, w, t = op.leaves(op.x, table=False)  # the streaming tables are frozen
        both = timed(lambda: op.call(kernels, x, w, t).backward(op.g))
        for mode in ("gpu", "wall"):
            gate.timings[f"{tag} fwd {mode} {path}"] = fwd[mode]
            gate.timings[f"{tag} fwd+bwd {mode} {path}"] = both[mode]
    for part in ("fwd", "fwd+bwd"):
        for mode in ("gpu", "wall"):
            native, strict = (
                gate.timings[f"{tag} {part} {mode} {p}"] for p in ("native", "strict")
            )
            gate.flag(
                f"{tag} {part} {mode} within 10% of native",
                strict <= 1.10 * native,
                kind="speed",
                gated=False,
                native_ms=round(native, 4),
                strict_ms=round(strict, 4),
                ratio=round(strict / native, 3),
            )


def check_scale_table(gate: Gate, variant: str, cfg, w) -> torch.Tensor:
    cpu = {k: v.cpu() for k, v in w.items()}
    temb = torch.cat(B.timestep_embeddings(cfg, cpu, cfg.numerics.timesteps))
    keys = [f"final_layer.adaln_modulation.1.{n}" for n in ("weight", "bias")]
    golden = ops.final_scale_table(tuple(temb.split(1)), *(cpu[k] for k in keys)).cuda()
    dy = rand(*golden.shape, seed=21, dtype=torch.float32)

    def run():
        leaves = [t.clone().requires_grad_(True) for t in (temb.cuda(), *(w[k] for k in keys))]
        table = embed_head.final_scale_table(*leaves, dtype=torch.float32)
        table.backward(dy)
        return [table.detach(), *(t.grad for t in leaves)]

    def reference(dtype):
        # ``clone``: ``to`` hands back the shared weight itself when the dtype matches.
        sources = (temb.cuda(), *(w[k] for k in keys))
        leaves = [t.to(dtype).clone().requires_grad_(True) for t in sources]
        (1 + F.linear(F.silu(leaves[0]), leaves[1], leaves[2])).backward(dy.to(dtype))
        return [t.grad for t in leaves]

    ours = run()
    gate.bitwise(f"{variant} scale table == release", ours[0].to(BF), golden)
    gate.deterministic(f"{variant} scale table and gradients", run)
    for name, a, e, x in zip(
        ("temb", "weight", "bias"), ours[1:], reference(BF), reference(torch.float64)
    ):
        gate.accuracy(f"{variant} scale table d_{name}", a, x, e)
    return golden


def check_patchify(gate: Gate) -> None:
    for frames, h, w in ((1, 30, 52), (3, 30, 52), (3, 5, 7)):
        n = 48 * frames * h * w
        ids = torch.arange(n, device="cuda").view(1, 48, frames, h, w)
        tokens = B.patchify(ids)
        tag = f"patchify {frames}x{h}x{w}"
        gate.bitwise(
            f"{tag}: unpatchify(patchify(x)) == x", B.unpatchify(tokens, (frames, h, w)), ids
        )
        back = B.patchify(B.unpatchify(tokens, (frames, h, w)))
        gate.bitwise(f"{tag}: patchify(unpatchify(t)) == t", back, tokens)
        # Every 16-bit pattern (NaNs, infinities, denormals, -0) survives as bf16.
        bits = (ids % 65536 - 32768).to(torch.int16)
        there = B.unpatchify(B.patchify(bits.view(BF)), (frames, h, w)).view(torch.int16)
        gate.bitwise(f"{tag}: bf16 bit patterns", there, bits)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None)
    ap.add_argument("--checkpoint", default=None, help="root of <variant>/backbone/bf16")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    gate = Gate("vidu_s3.row24_embed_head")
    gate.note(f"weights: {'released bf16' if a.checkpoint else 'synthetic'}; inputs: random")
    check_patchify(gate)
    for variant in a.variants:
        cfg = preset(variant)
        w = weights(a.checkpoint, variant, cfg)
        table = check_scale_table(gate, variant, cfg, w)
        frame = GRID[0] * GRID[1]
        cases = [("patch", frame), ("patch", 3 * frame), ("head", frame), ("head", 3 * frame)]
        if cfg.is_avatar:
            cases += [("audio", 8), ("audio", 25)]
        ops_ = [(f"{variant} {kind} {n}", Op(cfg, w, kind, n, table)) for kind, n in cases]
        for tag, op in ops_:
            check_op(gate, tag, op, pro=cfg.is_pro)
        for tag, op in ops_:
            time_op(gate, tag, op)
    return gate.finish(a.out)


if __name__ == "__main__":
    raise SystemExit(main())
