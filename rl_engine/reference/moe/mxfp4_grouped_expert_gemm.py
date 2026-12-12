# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Independent, deliberately slow K3.1 oracles. Only tests may expand a base weight."""
from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.contracts.operators.mxfp4_grouped_gemm import (
    W4A8,
    W4A16,
    K31ExpertLoRASpec,
    K31GroupedWeight,
)
from rl_engine.moe.mx_format import (
    e2m1_decode,
    e4m3_decode,
    e8m0_decode,
    mx_quantize,
    unpack_nibbles,
)


def _tree(x: Tensor) -> Tensor:
    while x.shape[-1] > 1:
        left, right = x.chunk(2, dim=-1)
        x = left + right
    return x[..., 0]


def route_dot(v: Tensor, y: Tensor, dtype: torch.dtype = torch.float32) -> Tensor:
    """Home dot for independent arbitrary leading dimensions, including [T,16]."""
    prod = (v.to(dtype) * y.to(dtype)).unflatten(-1, (28, 32, 4))
    acc = torch.zeros_like(prod[..., 0, :, :])
    for part in prod.unbind(-3):
        acc = acc + part
    a, b, c, d = acc.unbind(-1)
    return _tree(((a + b) + c) + d)


def slot_sum(
    rows: Tensor,
    weights: Tensor | None = None,
    *,
    dtype: torch.dtype = torch.float32,
    rounded: bool = True,
) -> Tensor:
    terms = rows.reshape(-1, 16, 3584).to(dtype)
    if weights is not None:
        terms = terms * weights.to(dtype).unsqueeze(-1)
    acc = terms[:, 0]
    for slot in range(1, 16):
        acc = acc + terms[:, slot]
    return acc.bfloat16() if rounded else acc


def dot(x: Tensor, w: Tensor, *, down: bool = False) -> Tensor:
    """FP32 or FP64 row dots. Separate operations exclude autocast GEMMs and TF32."""
    acc = x.new_zeros((len(x), len(w)))
    if down:
        lanes = x.new_zeros((32, len(x), len(w)))
        for i in range(x.shape[1]):
            lane = (i // 8) % 32
            lanes[lane] += x[:, i, None] * w[:, i]
        for partial in lanes:
            acc = acc + partial
    else:
        for i in range(x.shape[1]):
            acc = acc + x[:, i, None] * w[:, i]
    return acc


def situ(
    z: Tensor, p: Tensor | None, dh: Tensor | None = None, *, dtype: torch.dtype = torch.float32
) -> dict[str, Tensor]:
    g, u = z.to(dtype).chunk(2, dim=-1)
    # CUDA scalar division by 25 can multiply by a rounded reciprocal.
    # A tensor divisor preserves the single IEEE division of SiTU-GLU.
    tg, tu = torch.tanh(g / 4), torch.tanh(u / torch.full_like(u, 25))
    sig = 1 / (1 + torch.exp(-g))
    a, b = (4 * tg) * sig, 25 * tu
    result = {"h": a * b if p is None else (a * b) * p[:, None].to(dtype)}
    if dh is not None:
        v = dh.to(dtype)
        weighted = v if p is None else v * p[:, None].to(dtype)
        dg = (weighted * b) * ((1 - tg * tg) * sig + a * (1 - sig))
        du = (weighted * a) * (1 - tu * tu)
        result["dz1"] = torch.cat((dg, du), dim=-1)
        if p is not None:
            terms = ((v * a) * b).reshape(len(z), 384, 8)
            partial = terms.new_zeros((len(z), 256))
            for start in (0, 256):
                for group in terms[:, start : start + 256].unbind(-1):
                    partial[:, : group.shape[1]] += group
            result["dp"] = _tree(partial)
    return result


def _decode(bank: K31GroupedWeight, e: int, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    w = bank.weight
    return (
        e2m1_decode(unpack_nibbles(w._packed[e])).to(dtype),
        e8m0_decode(w._scales[e]).to(dtype),
    )


def _base(x: Tensor, w: Tensor, scales: Tensor, profile: str) -> Tensor:
    if profile == W4A16:
        return dot(x, w * scales.repeat_interleave(32, dim=1))
    if profile != W4A8:
        raise ValueError("unknown grouped profile")
    q = mx_quantize(x, "e4m3")
    a = e4m3_decode(q.codes).to(x.dtype)
    sa = e8m0_decode(q.scales).to(x.dtype)
    out = x.new_zeros((len(x), len(w)))
    for j in range(x.shape[1] // 32):
        cols = slice(j * 32, (j + 1) * 32)
        partial = dot(a[:, cols], w[:, cols])
        out = out + (partial * sa[:, j, None]) * scales[:, j]
    return out


@torch.no_grad()
def projection(
    x: Tensor,
    bank: K31GroupedWeight,
    ids: Tensor,
    *,
    profile: str = W4A16,
    lora: K31ExpertLoRASpec | None = None,
    dtype: torch.dtype = torch.float32,
    staged: bool = True,
) -> dict[str, Tensor]:
    """Unrounded output from a staged input. Set staged=False to omit U rounding."""
    v = x.to(dtype)
    out = v.new_empty((len(v), bank.weight.shape[1]))
    result = {"base": out}
    for e in ids.unique().tolist():
        select = ids == e
        out[select] = _base(v[select], *_decode(bank, e, dtype), profile)
    if lora is None:
        result["y"] = out
        return result
    u = v.new_empty((len(v), lora.a.shape[1]))
    delta = torch.empty_like(out)
    groups = torch.zeros_like(ids) if lora.shared else ids
    for e in groups.unique().tolist():
        select = groups == e
        rank = dot(v[select], lora.a[e].to(dtype), down=True)
        u[select] = rank.bfloat16().to(dtype) if staged else rank
        delta[select] = dot(u[select], lora.b[e].to(dtype))
    result.update(u=u, delta=delta, y=out + lora.scale * delta)
    return result


@torch.no_grad()
def projection_vjp(
    g: Tensor,
    x: Tensor,
    bank: K31GroupedWeight,
    ids: Tensor,
    *,
    lora: K31ExpertLoRASpec | None = None,
    u: Tensor | None = None,
    keys: Tensor | None = None,
    dtype: torch.dtype = torch.float32,
    staged: bool = True,
) -> dict[str, Tensor]:
    """Unrounded input and leaf gradients, with keys ordering every parameter dot."""
    v = x.to(dtype)
    grad = g.to(dtype)
    dx = torch.empty_like(v)
    for e in ids.unique().tolist():
        select = ids == e
        raw, s = _decode(bank, e, dtype)
        w = raw * s.repeat_interleave(32, dim=1)
        if staged:
            w = w.bfloat16().to(dtype)
        dx[select] = dot(grad[select], w.T)
    if lora is None:
        return {"dx": dx}
    if u is None:
        raise ValueError("U is required for adapter backward")
    d = grad * lora.scale
    du = v.new_empty(u.shape)
    da, db = torch.zeros_like(lora.a, dtype=dtype), torch.zeros_like(lora.b, dtype=dtype)
    groups = torch.zeros_like(ids) if lora.shared else ids
    for e in groups.unique().tolist():
        index = torch.where(groups == e)[0]
        if keys is not None:
            index = index[keys[index].argsort()]
        du[index] = dot(d[index], lora.b[e].to(dtype).T)
        dx[index] += dot(du[index], lora.a[e].to(dtype).T)
        da[e] = dot(du[index].T, v[index].T)
        db[e] = dot(d[index].T, u[index].to(dtype).T)
    return dict(dx=dx, d=d, du=du, da=da, db=db)


@torch.no_grad()
def mlp(
    x: Tensor,
    w13: K31GroupedWeight,
    w2: K31GroupedWeight,
    ids: Tensor,
    dy: Tensor,
    *,
    p_s: Tensor | None = None,
    profile: str = W4A16,
    keys: Tensor | None = None,
    lora13: K31ExpertLoRASpec | None = None,
    lora2: K31ExpertLoRASpec | None = None,
    dtype: torch.dtype = torch.float32,
    staged: bool = True,
) -> dict[str, Tensor]:
    """Audit the owner chain. The wide diagnostic removes intermediate BF16 casts."""

    def cast(v: Tensor) -> Tensor:
        return v.bfloat16() if staged else v

    first = projection(x, w13, ids, profile=profile, lora=lora13, dtype=dtype, staged=staged)
    z = cast(first["y"])
    h = cast(situ(z, p_s, dtype=dtype)["h"])
    second = projection(h, w2, ids, profile=profile, lora=lora2, dtype=dtype, staged=staged)
    down = projection_vjp(
        dy, h, w2, ids, lora=lora2, u=second.get("u"), keys=keys, dtype=dtype, staged=staged
    )
    dh = cast(down["dx"])
    act = situ(z, p_s, dh, dtype=dtype)
    dz = cast(act["dz1"])
    up = projection_vjp(
        dz, x, w13, ids, lora=lora13, u=first.get("u"), keys=keys, dtype=dtype, staged=staged
    )
    result = dict(z1=z, h=h, y=cast(second["y"]), dh=dh, dz1=dz, dx=cast(up["dx"]))
    if "dp" in act:
        result["dp"] = act["dp"]
    for name, part in (("13", up), ("2", down)):
        if "da" in part:
            result["da" + name] = cast(part["da"])
            result["db" + name] = cast(part["db"])
    return result
