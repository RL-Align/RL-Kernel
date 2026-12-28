# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Kimi-K3.1 MXFP4 weight / MXFP8 activation train-vs-rollout ablation (RFC #924 item 49).

One factor at a time against a strict baseline (the #230 taxonomy) on two targets with the real
K3.1 widths: the routed-expert MLP block (``x -> MXFP8 act quant -> gate/up (MXFP4 weight) + LoRA
-> SwiGLU stand-in -> MXFP8 act quant -> down (MXFP4 weight) + LoRA``) and one dense all-linear
projection with LoRA. A *contract* is the tuple of numeric choices below; rows that change a
choice are different contracts and are NOT expected to match: they report their drift signature
(first divergent token/element, max_abs, max ULP, relative-error histogram, selected-logp drift on
a tiny LM-head stand-in, and the MXFP8 bytes of the output that the next layer would quantize).
No zero-mismatch claim is made across contracts; A0 and the C controls are bitwise zero under ONE
contract.

Stand-ins, not the operators of other owners (docs/contracts/mx_ablation.md):

- item 10 (MXFP4 weight dequant) and item 22 (MXFP4 grouped expert GEMM): weights are quantized
  and dequantized by the repo's ``rl_engine.moe.mx_format`` (exact), and the GEMM is the repo's
  batch-invariant FP32 row-wise GEMM (``lm_head_sm90_forward_fp32``, one output element per CTA)
  run per expert on the dequantized weights;
- item 23 (SiTU-GLU): ``BF16(silu(gate) * up)`` in FP32;
- item 26 (LM-head selected logp): the same FP32 row-wise GEMM and a log-softmax in FP32.

Reused as-is: ``mxfp8_act_quant`` (CUDA), the item-25 LoRA kernels (``grouped_expert_lora_down``,
``lora_epilogue_add``) and the new ``k31_mx_epilogue`` (this item).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any

import torch
from torch import Tensor

from rl_engine.moe.mx_format import (
    E2M1_MAX,
    E4M3_MAX,
    EMAX_ELEM,
    MX_BLOCK,
    MXTensor,
    e2m1_encode,
    e4m3_encode,
    e8m0_decode,
    floor_log2,
    mx_dequantize,
    mx_quantize,
    pack_nibbles,
)
from rl_engine.ops.quant.k31_mx_epilogue import k31_mx_epilogue

ROW_IDS = ("A0", "A1", "A2", "A3", "A4a", "A4b", "A4c", "A5", "A6", "C0", "C1", "C2")
TARGETS = ("expert_mlp", "dense_proj")
SCALE_RULES = ("floor", "ceil", "nearest")
_ELEM_MAX = {"e4m3": E4M3_MAX, "e2m1": E2M1_MAX}
REL_EDGES = (0.0, 1e-3, 1e-2, 1e-1, 1.0)
REL_LABELS = ("0", "(0,1e-3)", "[1e-3,1e-2)", "[1e-2,1e-1)", "[1e-1,1)", ">=1")


# --------------------------------------------------------------------------- config / contract


@dataclass(frozen=True)
class AblationConfig:
    """Fixture settings. Widths are Kimi-K3.1-Pro's (public HF config).

    hidden_size 7168 and moe_intermediate_size 3072 (dense intermediate_size is 33792) are from
    the HF config of Kimi-K3.1-Pro; LoRA rank 16 / alpha 32 follow the item-25 benchmark. Only
    ``num_experts`` of the 896 routed experts are materialized (the rows are expert-local).
    """

    hidden: int = 7168
    moe_intermediate: int = 3072
    dense_out: int = 2048
    num_experts: int = 4
    tokens: int = 96
    lora_rank: int = 16
    lora_alpha: float = 32.0
    vocab: int = 2048  # LM-head stand-in
    seed: int = 0
    weight_tail_sigma: float = 1.0  # log-normal per-(row, block) gain of the weights
    weight_outlier_p: float = 1e-3
    act_tail_sigma: float = 1.0
    act_outlier_p: float = 5e-4
    chunks: tuple[int, ...] = (5, 1, 7, 3, 11)  # rollout row-chunk sizes (cycled)
    alone_rows: int = 6  # C0: rows replayed with M=1
    targets: tuple[str, ...] = TARGETS

    def validate(self) -> None:
        for name in ("hidden", "moe_intermediate", "dense_out"):
            v = getattr(self, name)
            if v < MX_BLOCK or v % MX_BLOCK:
                raise ValueError(f"{name}={v} must be a positive multiple of {MX_BLOCK}")
        if min(self.num_experts, self.tokens, self.lora_rank, self.vocab, self.alone_rows) < 1:
            raise ValueError("num_experts, tokens, lora_rank, vocab and alone_rows must be >= 1")
        if self.tokens < self.alone_rows:
            raise ValueError("tokens must be >= alone_rows")
        if not self.chunks or min(self.chunks) < 1:
            raise ValueError("chunks must be positive")
        if not self.targets or any(t not in TARGETS for t in self.targets):
            raise ValueError(f"targets must be a non-empty subset of {TARGETS}")


@dataclass(frozen=True)
class MXContract:
    """The numeric choices of one execution path. ``STRICT`` is the baseline contract."""

    act: str = "mxfp8"  # mxfp8 | bf16: activation precision into the GEMM
    act_scale_rule: str = "floor"  # E8M0 rule of the activation quant
    weight_scale_rule: str = "floor"  # E8M0 rule the MXFP4 weights were quantized with
    gemm: str = "det_fp32"  # det_fp32 | bf16_tc: weight path and GEMM
    epilogue: str = "fp32"  # fp32 | bf16: single rounding vs round-then-add
    lora: str = "fp32_epilogue"  # fp32_epilogue | bf16_gemm: LoRA delta placement

    def validate(self) -> None:
        if self.act not in ("mxfp8", "bf16"):
            raise ValueError(f"bad act {self.act!r}")
        for r in (self.act_scale_rule, self.weight_scale_rule):
            if r not in SCALE_RULES:
                raise ValueError(f"bad scale rule {r!r}")
        if self.gemm not in ("det_fp32", "bf16_tc"):
            raise ValueError(f"bad gemm {self.gemm!r}")
        if self.epilogue not in ("fp32", "bf16"):
            raise ValueError(f"bad epilogue {self.epilogue!r}")
        if self.lora not in ("fp32_epilogue", "bf16_gemm"):
            raise ValueError(f"bad lora {self.lora!r}")


STRICT = MXContract()
ROW_CONTRACTS: dict[str, MXContract] = {
    "A1": replace(STRICT, gemm="bf16_tc"),
    "A2": replace(STRICT, act="bf16"),
    "A3": replace(STRICT, epilogue="bf16"),
    "A4a": replace(STRICT, act_scale_rule="ceil"),
    "A4b": replace(STRICT, act_scale_rule="nearest"),
    "A4c": replace(STRICT, weight_scale_rule="ceil"),
    "A5": replace(STRICT, lora="bf16_gemm"),
}


# --------------------------------------------------------------------------- E8M0 rule variants


def mx_quantize_rule(x: Tensor, elem_format: str, rule: str = "floor") -> MXTensor:
    """``mx_quantize`` with a selectable E8M0 shared-exponent rule.

    ``floor`` is the OCP MX rule ``floor(log2 amax) - emax_elem`` and is bit-identical to
    ``mx_format.mx_quantize`` (it saturates the block maximum whenever its mantissa exceeds
    ``elem_max / 2**emax_elem``: 1.75 for E4M3, 1.5 for E2M1). ``ceil`` picks the smallest
    exponent for which the block maximum does not saturate. ``nearest`` rounds ``log2(amax)`` to
    the nearest integer (amax mantissa > sqrt(2) goes up).
    """
    if rule not in SCALE_RULES:
        raise ValueError(f"unknown E8M0 rule {rule!r}")
    if elem_format not in EMAX_ELEM:
        raise ValueError(f"unsupported elem_format {elem_format!r}")
    x32 = x.to(torch.float32)
    if not bool(torch.isfinite(x32).all()):
        raise ValueError("non-finite values in mx_quantize_rule input; quantization is fail-closed")
    shape = tuple(x32.shape)
    if shape[-1] % MX_BLOCK:
        raise ValueError(f"last dim {shape[-1]} not divisible by MX block {MX_BLOCK}")
    blocked = x32.reshape(*shape[:-1], shape[-1] // MX_BLOCK, MX_BLOCK)
    amax = blocked.abs().amax(dim=-1)
    emax = EMAX_ELEM[elem_format]
    fl = floor_log2(torch.clamp(amax, min=torch.finfo(torch.float32).tiny))
    exp = fl - emax
    if rule != "floor":
        mant = torch.ldexp(torch.clamp(amax, min=torch.finfo(torch.float32).tiny), -fl)
        thr = _ELEM_MAX[elem_format] / 2.0**emax if rule == "ceil" else math.sqrt(2.0)
        exp = exp + (mant > thr).to(torch.int32)
    exp = torch.clamp(exp, min=-127, max=127)
    code = torch.where(amax == 0, torch.full_like(exp, 0), exp) + 127
    code = code.to(torch.uint8)
    scaled = (blocked / e8m0_decode(code).unsqueeze(-1)).reshape(shape)
    if elem_format == "e4m3":
        codes = e4m3_encode(scaled)
    else:
        codes = pack_nibbles(e2m1_encode(scaled))
    return MXTensor(codes=codes, scales=code, elem_format=elem_format, shape=shape)


def saturation_stats(x: Tensor, elem_format: str, rule: str) -> dict[str, float]:
    """Share of elements the rule clamps (|x / scale| > elem max) and of blocks that clamp."""
    x32 = x.to(torch.float32)
    t = mx_quantize_rule(x32, elem_format, rule)
    blocked = x32.reshape(*x32.shape[:-1], -1, MX_BLOCK)
    scaled = blocked / e8m0_decode(t.scales).unsqueeze(-1)
    sat = scaled.abs() > _ELEM_MAX[elem_format]
    return {
        "elem_frac": float(sat.float().mean()),
        "block_frac": float(sat.any(-1).float().mean()),
        "max_ratio": float(scaled.abs().max()),
    }


# --------------------------------------------------------------------------- fixture


def _ext() -> Any:
    from rl_engine import _C

    return _C


def harness_available() -> tuple[bool, str]:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False, "needs an NVIDIA GPU"
    try:
        ext = _ext()
    except ImportError as exc:
        return False, f"rl_engine._C not built: {exc}"
    need = (
        "k31_mx_epilogue",
        "lm_head_sm90_forward_fp32",
        "mxfp8_act_quant_forward",
        "k31_lora_epilogue_add",
        "k31_grouped_expert_lora_down",
    )
    missing = [n for n in need if not hasattr(ext, n)]
    if missing:
        return False, f"rl_engine._C lacks {missing}"
    if torch.cuda.get_device_capability()[0] != 9:
        return False, "the strict FP32 row-wise GEMM needs SM90"
    return True, ""


def _heavy_weight(g: torch.Generator, e: int, n: int, k: int, cfg: AblationConfig) -> Tensor:
    w = torch.randn(e, n, k, generator=g, device="cuda") / math.sqrt(k)
    gain = torch.exp(cfg.weight_tail_sigma * torch.randn(e, n, k // MX_BLOCK, 1, generator=g,
                                                         device="cuda"))  # fmt: skip
    w = (w.view(e, n, k // MX_BLOCK, MX_BLOCK) * gain).view(e, n, k)
    out = torch.rand(e, n, k, generator=g, device="cuda") < cfg.weight_outlier_p
    return torch.where(out, w * 20.0, w)


def _heavy_act(g: torch.Generator, m: int, k: int, cfg: AblationConfig) -> Tensor:
    x = torch.randn(m, k, generator=g, device="cuda")
    chan = torch.exp(cfg.act_tail_sigma * torch.randn(1, k // MX_BLOCK, 1, generator=g,
                                                      device="cuda"))  # fmt: skip
    x = (x.view(m, k // MX_BLOCK, MX_BLOCK) * chan).view(m, k)
    out = torch.rand(m, k, generator=g, device="cuda") < cfg.act_outlier_p
    return torch.where(out, x * 30.0, x).to(torch.bfloat16)


@dataclass
class WeightPack:
    """One layer's weights quantized with one E8M0 rule, dequantized once (exact)."""

    mx: MXTensor  # e2m1 [E, N, K]
    fp32_nk: Tensor  # [E, N, K] forward GEMM operand and the exact dequant
    fp32_kn: Tensor  # [E, K, N] backward GEMM operand (dX = dY @ W)
    bf16_kn: Tensor  # [E, K, N] tensor-core GEMM operand
    bf16_exact: bool  # BF16 dequant equals the FP32 dequant bit for bit


@dataclass
class Layer:
    """A frozen MXFP4 linear (E experts) with an unmerged BF16 LoRA adapter."""

    name: str
    src: Tensor  # FP32 source weights [E, N, K]
    lora_a: Tensor  # bf16 [E, r, K]
    lora_b: Tensor  # bf16 [E, N, r]
    lora_scale: float
    packs: dict[str, WeightPack] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return int(self.src.shape[1])

    @property
    def k(self) -> int:
        return int(self.src.shape[2])

    def pack(self, rule: str) -> WeightPack:
        if rule not in self.packs:
            parts = [mx_quantize_rule(self.src[e], "e2m1", rule) for e in range(self.src.shape[0])]
            mx = MXTensor(
                codes=torch.stack([p.codes for p in parts]),
                scales=torch.stack([p.scales for p in parts]),
                elem_format="e2m1",
                shape=tuple(self.src.shape),
            )
            fp32 = mx_dequantize(mx).contiguous()
            bf16 = fp32.to(torch.bfloat16)
            self.packs[rule] = WeightPack(
                mx=mx,
                fp32_nk=fp32,
                fp32_kn=fp32.transpose(1, 2).contiguous(),
                bf16_kn=bf16.transpose(1, 2).contiguous(),
                bf16_exact=bool(torch.equal(bf16.float(), fp32)),
            )
        return self.packs[rule]


@dataclass
class Target:
    name: str
    layers: list[Layer]
    x: Tensor  # bf16 [M, K]
    eids: Tensor  # int32 [M]
    lm_w: Tensor  # fp32 [V, H_out]
    lm_targets: Tensor  # int64 [M]
    lm_scale: float
    dy: Tensor  # fp32 [M, H_out] output gradient (for A0-bwd / A6)

    @property
    def tokens(self) -> int:
        return int(self.x.shape[0])


def _make_layer(g, name, e, n, k, cfg: AblationConfig) -> Layer:
    r = cfg.lora_rank
    a = (torch.randn(e, r, k, generator=g, device="cuda") / math.sqrt(k)).to(torch.bfloat16)
    b = (0.5 * torch.randn(e, n, r, generator=g, device="cuda") / math.sqrt(r)).to(torch.bfloat16)
    return Layer(name, _heavy_weight(g, e, n, k, cfg), a, b, cfg.lora_alpha / r)


def build_target(cfg: AblationConfig, name: str) -> Target:
    cfg.validate()
    g = torch.Generator(device="cuda").manual_seed(cfg.seed + (0 if name == "expert_mlp" else 1))
    h, f = cfg.hidden, cfg.moe_intermediate
    if name == "expert_mlp":
        e = cfg.num_experts
        layers = [
            _make_layer(g, "gate_up", e, 2 * f, h, cfg),
            _make_layer(g, "down", e, h, f, cfg),
        ]
        eids = torch.randint(0, e, (cfg.tokens,), generator=g, device="cuda").to(torch.int32)
        hid = h
    elif name == "dense_proj":
        layers = [_make_layer(g, "dense", 1, cfg.dense_out, h, cfg)]
        eids = torch.zeros(cfg.tokens, dtype=torch.int32, device="cuda")
        hid = cfg.dense_out
    else:
        raise ValueError(f"unknown target {name!r}")
    x = _heavy_act(g, cfg.tokens, h, cfg)
    lm_w = torch.randn(cfg.vocab, hid, generator=g, device="cuda") / math.sqrt(hid)
    lm_targets = torch.randint(0, cfg.vocab, (cfg.tokens,), generator=g, device="cuda")
    dy = torch.randn(cfg.tokens, hid, generator=g, device="cuda")
    tgt = Target(name, layers, x, eids, lm_w, lm_targets, 1.0, dy)
    out = forward(tgt, STRICT).out.float()
    tgt.lm_scale = float(3.0 / out.std())  # unit-ish logit scale so logp is neither 0 nor -inf
    return tgt


# --------------------------------------------------------------------------- strict-contract ops


def det_gemm(a: Tensor, w_nk: Tensor) -> Tensor:
    """Batch-invariant FP32 ``a @ w_nk.T`` (one output element per CTA, fixed reduction)."""
    return _ext().lm_head_sm90_forward_fp32(a.contiguous(), w_nk, None)


def _tc_gemm(a: Tensor, w_kn_bf16: Tensor) -> Tensor:
    """BF16 operands on tensor cores with an FP32 result (cuBLAS accumulation order)."""
    ab = a.to(torch.bfloat16)
    try:
        return torch.mm(ab, w_kn_bf16, out_dtype=torch.float32)
    except TypeError:  # torch without out_dtype: the BF16 output rounding becomes part of A1
        return torch.mm(ab, w_kn_bf16).float()


def tc_out_dtype_supported() -> bool:
    a = torch.zeros(1, 32, dtype=torch.bfloat16, device="cuda")
    try:
        torch.mm(a, a.t().contiguous(), out_dtype=torch.float32)
        return True
    except TypeError:
        return False


def act_quantize(x: Tensor, rule: str, impl: str) -> Tensor:
    """BF16 -> MXFP8 -> FP32 (exact dequant). ``floor`` uses the CUDA kernel / the golden."""
    if rule == "floor":
        if impl == "cuda":
            from rl_engine.kernels.ops.cuda.moe.mxfp8_act_quant import mxfp8_act_quant_fwd_cuda

            return mx_dequantize(mxfp8_act_quant_fwd_cuda(x))
        return mx_dequantize(mx_quantize(x, "e4m3"))
    return mx_dequantize(mx_quantize_rule(x, "e4m3", rule))


def lora_delta_fp32(h: Tensor, b: Tensor, eids: Tensor, rank_first: bool = True) -> Tensor:
    """FP32 ``sum_r h[m, r] * B[e, :, r]`` in strict ascending r (IEEE mul then add).

    This is the delta part of ``grouped_expert_lora_up_add_reference`` (item 25) without its
    BF16 residual epilogue, which the fused epilogue kernel takes over.
    """
    hf = h.float()
    bf = b[eids.long()].float()  # [M, N, r]
    acc = torch.zeros(h.shape[0], b.shape[1], dtype=torch.float32, device=h.device)
    for r in range(b.shape[2]):
        acc = acc + hf[:, r : r + 1] * bf[:, :, r]
    return acc


def lora_delta_bf16_gemm(h: Tensor, b: Tensor, eids: Tensor) -> Tensor:
    """The delta as a separate BF16-output GEMM per expert (cuBLAS), rounded to BF16."""
    out = torch.empty(h.shape[0], b.shape[1], dtype=torch.bfloat16, device=h.device)
    for e in range(b.shape[0]):
        idx = (eids == e).nonzero().squeeze(1)
        if idx.numel():
            out[idx] = torch.mm(h[idx], b[e].t().contiguous())
    return out


def grouped_gemm(xhat: Tensor, pack: WeightPack, eids: Tensor, kind: str) -> Tensor:
    m, n = xhat.shape[0], pack.fp32_nk.shape[1]
    out = torch.empty(m, n, dtype=torch.float32, device=xhat.device)
    for e in range(pack.fp32_nk.shape[0]):
        idx = (eids == e).nonzero().squeeze(1)
        if idx.numel() == 0:
            continue
        a = xhat[idx]
        out[idx] = (
            det_gemm(a, pack.fp32_nk[e]) if kind == "det_fp32" else _tc_gemm(a, pack.bf16_kn[e])
        )
    return out


@dataclass
class LinearOut:
    out: Tensor  # bf16 [M, N]
    mx: MXTensor | None


def linear_forward(
    layer: Layer, x: Tensor, eids: Tensor, c: MXContract, *, final: bool, impl: str = "cuda"
) -> LinearOut:
    """``out = Epilogue(GEMM(act(x), dequant(W)), LoRA(x))`` under contract ``c``.

    ``impl`` selects the implementation of the strict contract's fused steps: ``cuda`` (the
    MXFP8 quant kernel and ``k31_mx_epilogue``) or ``torch`` (their goldens). The two are
    byte-equal; it is not a contract choice.
    """
    from rl_engine.models.kimi_k31.lora import grouped_expert_lora_down, lora_epilogue_add

    xhat = act_quantize(x, c.act_scale_rule, impl) if c.act == "mxfp8" else x.float()
    acc = grouped_gemm(xhat, layer.pack(c.weight_scale_rule), eids, c.gemm)
    h = grouped_expert_lora_down(x.contiguous(), layer.lora_a, eids, allow_fallback=False)
    if c.lora == "fp32_epilogue":
        delta = lora_delta_fp32(h, layer.lora_b, eids)
    else:
        delta = lora_delta_bf16_gemm(h, layer.lora_b, eids)
    if c.epilogue == "fp32":
        r = k31_mx_epilogue(acc, delta, layer.lora_scale, requant=final, impl=impl)
        return LinearOut(r.out, r.mx)
    out = lora_epilogue_add(acc.to(torch.bfloat16), delta.float(), layer.lora_scale)
    return LinearOut(out, mx_quantize(out, "e4m3") if final else None)


def swiglu_standin(gu: Tensor) -> Tensor:
    """Stand-in for the item-23 SiTU-GLU: ``BF16(silu(gate) * up)``, FP32 math."""
    f = gu.shape[1] // 2
    g32 = gu[:, :f].float()
    return (torch.nn.functional.silu(g32) * gu[:, f:].float()).to(torch.bfloat16)


@dataclass
class ForwardOut:
    out: Tensor  # bf16 [M, H_out]
    mx: MXTensor | None  # MXFP8 of ``out`` (the next layer's input bytes)
    inter: Tensor | None = None  # bf16 gate/up output of the expert MLP


def forward(
    t: Target,
    c: MXContract,
    x: Tensor | None = None,
    eids: Tensor | None = None,
    impl: str = "cuda",
) -> ForwardOut:
    c.validate()
    x = t.x if x is None else x
    eids = t.eids if eids is None else eids
    if t.name == "dense_proj":
        r = linear_forward(t.layers[0], x, eids, c, final=True, impl=impl)
        return ForwardOut(r.out, r.mx)
    gu = linear_forward(t.layers[0], x, eids, c, final=False, impl=impl).out
    act = swiglu_standin(gu)
    r = linear_forward(t.layers[1], act, eids, c, final=True, impl=impl)
    return ForwardOut(r.out, r.mx, gu)


def forward_chunked(t: Target, c: MXContract, chunks: tuple[int, ...], impl: str) -> ForwardOut:
    """Rollout shape: rows replayed in small chunks, last chunk first (different batch splits)."""
    m = t.tokens
    bounds, i, pos = [], 0, 0
    while pos < m:
        step = min(chunks[i % len(chunks)], m - pos)
        bounds.append((pos, pos + step))
        pos += step
        i += 1
    outs: dict[int, ForwardOut] = {}
    for lo, hi in reversed(bounds):
        outs[lo] = forward(t, c, t.x[lo:hi], t.eids[lo:hi], impl)
    ordered = [outs[lo] for lo, _ in bounds]
    out = torch.cat([o.out for o in ordered])
    mx = None
    if ordered[0].mx is not None:
        mx = MXTensor(
            torch.cat([o.mx.codes for o in ordered]),
            torch.cat([o.mx.scales for o in ordered]),
            "e4m3",
            tuple(out.shape),
        )
    inter = None if ordered[0].inter is None else torch.cat([o.inter for o in ordered])
    return ForwardOut(out, mx, inter)


# --------------------------------------------------------------------------- backward


def linear_backward_dx(layer: Layer, dy: Tensor, eids: Tensor, c: MXContract) -> Tensor:
    """FP32 ``dX = dY @ W + scale * (dY @ B) @ A`` on the strict row-wise GEMM (no dW: frozen).

    The activation quantizer is a straight-through estimator (dX of the quantizer is the identity),
    so the quantizer adds no step here.
    """
    pack = layer.pack(c.weight_scale_rule)
    out = torch.empty(dy.shape[0], layer.k, dtype=torch.float32, device=dy.device)
    s = torch.tensor(layer.lora_scale, dtype=torch.float32, device=dy.device)
    for e in range(pack.fp32_kn.shape[0]):
        idx = (eids == e).nonzero().squeeze(1)
        if idx.numel() == 0:
            continue
        d = dy[idx]
        base = det_gemm(d, pack.fp32_kn[e])  # [m, K]
        b_rn = layer.lora_b[e].float().t().contiguous()  # [r, N]
        a_kr = layer.lora_a[e].float().t().contiguous()  # [K, r]
        hdy = det_gemm(d, b_rn)  # [m, r] = dY @ B
        out[idx] = base + s * det_gemm(hdy, a_kr)  # (dY @ B) @ A
    return out


def backward_dx(
    t: Target, c: MXContract, dy: Tensor | None = None, x: Tensor | None = None,
    eids: Tensor | None = None, ste: bool = True,
) -> Tensor:  # fmt: skip
    """Input gradient of the target. ``ste`` selects the MXFP8-forward (STE) activations.

    For the expert MLP the backward through the SwiGLU stand-in needs the forward gate/up values,
    so they come from the forward of ``c`` (``ste=True``) or of its BF16-activation counterpart.
    """
    dy = t.dy if dy is None else dy
    x = t.x if x is None else x
    eids = t.eids if eids is None else eids
    cf = c if ste else replace(c, act="bf16")
    if t.name == "dense_proj":
        return linear_backward_dx(t.layers[0], dy, eids, cf)
    gu = forward(t, cf, x, eids).inter.float()
    dact = linear_backward_dx(t.layers[1], dy, eids, cf)
    f = gu.shape[1] // 2
    gate, up = gu[:, :f], gu[:, f:]
    sg = torch.sigmoid(gate)
    silu = gate * sg
    dgate = dact * up * (sg * (1.0 + gate * (1.0 - sg)))
    dup = dact * silu
    return linear_backward_dx(t.layers[0], torch.cat([dgate, dup], dim=1), eids, cf)


# --------------------------------------------------------------------------- metrics


def _ordered_bits(t: Tensor) -> Tensor:
    """Monotone integer key of a float tensor: ULP distance is the key difference."""
    if t.dtype == torch.bfloat16:
        b = t.contiguous().view(torch.int16).to(torch.int32)
        return torch.where(b < 0, -(b & 0x7FFF), b)
    b = t.contiguous().view(torch.int32).to(torch.int64)
    return torch.where(b < 0, -(b & 0x7FFFFFFF), b)


def compare(a: Tensor, b: Tensor) -> dict[str, Any]:
    """Bitwise comparison of two same-shape float tensors (``a`` reference, ``b`` variant)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        raise ValueError(f"cannot compare {a.dtype}{tuple(a.shape)} with {b.dtype}{tuple(b.shape)}")
    ka, kb = _ordered_bits(a), _ordered_bits(b)
    raw_a = a.contiguous().view(torch.int16 if a.dtype == torch.bfloat16 else torch.int32)
    raw_b = b.contiguous().view(raw_a.dtype)
    diff = raw_a != raw_b  # raw bits: -0.0 vs +0.0 and NaN payloads count
    n = int(diff.sum())
    rep: dict[str, Any] = {
        "dtype": str(a.dtype).replace("torch.", ""),
        "numel": a.numel(),
        "bitwise_equal": n == 0,
        "n_mismatch": n,
        "mismatch_frac": n / max(a.numel(), 1),
        "first_divergent_token": None,
        "max_abs": 0.0,
        "mean_abs": 0.0,
        "max_ulp": 0,
        "median_ulp": 0.0,
        "p99_ulp": 0.0,
        "rel_hist": {"labels": list(REL_LABELS), "counts": [a.numel() - n, 0, 0, 0, 0, 0]},
    }
    if n == 0:
        return rep
    flat = diff.reshape(a.shape[0], -1)
    first = int(flat.reshape(-1).nonzero()[0])
    row, col = divmod(first, flat.shape[1])
    rep["first_divergent_token"] = {
        "token": row,
        "element": col,
        "ref": float(a.reshape(a.shape[0], -1)[row, col]),
        "variant": float(b.reshape(b.shape[0], -1)[row, col]),
        "rows_with_mismatch": int(flat.any(1).sum()),
    }
    af, bf = a.float(), b.float()
    ad = (af - bf).abs()
    fin = torch.isfinite(ad)
    rep["max_abs"] = float(ad[fin].max()) if bool(fin.any()) else float("inf")
    rep["mean_abs"] = float(ad[diff & fin].mean()) if bool((diff & fin).any()) else float("inf")
    ulp = (ka.long() - kb.long()).abs()[diff]
    rep["max_ulp"] = int(ulp.max())
    rep["median_ulp"] = float(ulp.float().median())
    rep["p99_ulp"] = float(torch.quantile(ulp.float()[:16_000_000], 0.99))
    rel = ad / torch.clamp(torch.maximum(af.abs(), bf.abs()), min=torch.finfo(torch.float32).tiny)
    rel = rel[diff]
    edges = torch.tensor(REL_EDGES[1:], device=rel.device)
    bucket = torch.bucketize(rel, edges, right=True)  # 0:(0,1e-3) ... 4: >=1
    counts = torch.bincount(bucket, minlength=len(REL_EDGES)).tolist()
    rep["rel_hist"]["counts"] = [a.numel() - n, *counts[: len(REL_EDGES)]]
    return rep


def selected_logp(t: Target, out: Tensor) -> Tensor:
    """Selected-token log-prob of the LM-head stand-in (FP32 row-wise GEMM, log-softmax)."""
    logits = det_gemm(out.float() * t.lm_scale, t.lm_w)
    logp = torch.log_softmax(logits, dim=-1)
    return logp.gather(1, t.lm_targets.view(-1, 1)).squeeze(1), logits.argmax(1)


def logp_drift(t: Target, a: Tensor, b: Tensor) -> dict[str, Any]:
    la, aa = selected_logp(t, a)
    lb, ab = selected_logp(t, b)
    d = (la - lb).abs()
    return {
        "bitwise_equal": bool(torch.equal(la.view(torch.int32), lb.view(torch.int32))),
        "max_abs": float(d.max()),
        "mean_abs": float(d.mean()),
        "argmax_flips": int((aa != ab).sum()),
        "tokens": int(d.numel()),
        "mean_logp": float(la.mean()),
    }


def mx_bytes_diff(a: MXTensor | None, b: MXTensor | None) -> dict[str, Any]:
    """Downstream MXFP8 bytes of the output (what the next layer's quant produces)."""
    if a is None or b is None:
        return {}
    cm = int((a.codes != b.codes).sum())
    sm = int((a.scales != b.scales).sum())
    return {
        "code_mismatch": cm,
        "code_mismatch_frac": cm / a.codes.numel(),
        "scale_mismatch": sm,
        "scale_mismatch_frac": sm / a.scales.numel(),
        "bitwise_equal": cm == 0 and sm == 0,
    }


def full_report(t: Target, ref: ForwardOut, var: ForwardOut) -> dict[str, Any]:
    rep = compare(ref.out, var.out)
    rep["logp"] = logp_drift(t, ref.out, var.out)
    rep["requant"] = mx_bytes_diff(ref.mx, var.mx)
    if ref.inter is not None:
        rep["inter"] = {k: v for k, v in compare(ref.inter, var.inter).items() if k != "rel_hist"}
    return rep


def grad_report(ref: Tensor, var: Tensor) -> dict[str, Any]:
    return compare(ref, var)


# --------------------------------------------------------------------------- rows


def _meta(t: Target, cfg: AblationConfig) -> dict[str, Any]:
    lay = t.layers[0]
    pk = lay.pack("floor")
    xs = {r: saturation_stats(t.x, "e4m3", r) for r in SCALE_RULES}
    ws = {r: saturation_stats(lay.src[0], "e2m1", r) for r in SCALE_RULES}
    counts = torch.bincount(t.eids.long(), minlength=lay.src.shape[0]).tolist()
    return {
        "target": t.name,
        "tokens": t.tokens,
        "hidden": cfg.hidden,
        "moe_intermediate": cfg.moe_intermediate,
        "experts_materialized": int(lay.src.shape[0]),
        "tokens_per_expert": counts,
        "lora_rank": cfg.lora_rank,
        "lora_scale": lay.lora_scale,
        "layers": [
            {
                "name": ly.name,
                "N": ly.n,
                "K": ly.k,
                "weights": f"MXFP4 [{ly.src.shape[0]},{ly.n},{ly.k}]",
            }
            for ly in t.layers
        ],
        "weight_dequant_bf16_exact": pk.bf16_exact,
        "act_saturation": xs,
        "weight_saturation": ws,
        "act_amax_decades": float(torch.log10(t.x.float().abs().amax() / t.x.float().abs().mean())),
        "tc_gemm_out_dtype_fp32": tc_out_dtype_supported(),
    }


class Ablation:
    """Runs the rows of one target; every forward is cached by contract."""

    def __init__(self, t: Target, cfg: AblationConfig):
        self.t, self.cfg = t, cfg
        self._cache: dict[Any, Any] = {}

    def _get(self, key, make):
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def fwd(self, c: MXContract, impl: str = "cuda") -> ForwardOut:
        return self._get(("fwd", c, impl), lambda: forward(self.t, c, impl=impl))

    def bwd(self, c: MXContract, ste: bool = True) -> Tensor:
        return self._get(("bwd", c, ste), lambda: backward_dx(self.t, c, ste=ste))

    def meta(self) -> dict[str, Any]:
        return self._get("meta", lambda: _meta(self.t, self.cfg))

    # --- rows
    def A0(self):
        ref = self.fwd(STRICT, "cuda")
        roll = self._get(
            "roll", lambda: forward_chunked(self.t, STRICT, self.cfg.chunks, impl="torch")
        )
        rep = full_report(self.t, ref, roll)
        gref = self.bwd(STRICT)
        gchunk = self._get("gchunk", lambda: self._chunked_bwd())
        rep["grad"] = grad_report(gref, gchunk)
        rep["bitwise_equal"] = (
            rep["bitwise_equal"]
            and rep["grad"]["bitwise_equal"]
            and rep["requant"]["bitwise_equal"]
        )
        return rep

    def _chunked_bwd(self) -> Tensor:
        t, m = self.t, self.t.tokens
        parts, pos, i = {}, 0, 0
        while pos < m:
            step = min(self.cfg.chunks[i % len(self.cfg.chunks)], m - pos)
            parts[pos] = (pos, pos + step)
            pos += step
            i += 1
        out = {}
        for lo, hi in reversed(list(parts.values())):
            out[lo] = backward_dx(t, STRICT, t.dy[lo:hi], t.x[lo:hi], t.eids[lo:hi])
        return torch.cat([out[lo] for lo in sorted(out)])

    def factor_row(self, row: str):
        ref = self.fwd(STRICT)
        var = self.fwd(ROW_CONTRACTS[row])
        rep = full_report(self.t, ref, var)
        rep["contract"] = {
            k: v for k, v in ROW_CONTRACTS[row].__dict__.items()
            if getattr(STRICT, k) != v
        }  # fmt: skip
        return rep

    def A6(self):
        g_ste = self.bwd(STRICT, ste=True)
        g_bf16 = self.bwd(STRICT, ste=False)
        rep = grad_report(g_ste, g_bf16)
        rep["note"] = "dX of the MXFP8 forward with STE vs dX of the BF16-activation forward; " + (
            "a linear layer's input gradient does not depend on the forward activations"
            if self.t.name == "dense_proj"
            else "the SwiGLU backward reads the forward gate/up values"
        )
        return rep

    def C0(self):
        t, ref = self.t, self.fwd(STRICT)
        parts = {}
        n_alone = self.cfg.alone_rows
        alone = [forward(t, STRICT, t.x[i : i + 1], t.eids[i : i + 1]) for i in range(n_alone)]
        alone_out = torch.cat([a.out for a in alone])
        parts["alone_rows_M1"] = compare(ref.out[:n_alone], alone_out)
        parts["alone_rows_M1"]["requant"] = mx_bytes_diff(
            MXTensor(
                ref.mx.codes[:n_alone], ref.mx.scales[:n_alone], "e4m3", tuple(alone_out.shape)
            ),
            MXTensor(
                torch.cat([a.mx.codes for a in alone]),
                torch.cat([a.mx.scales for a in alone]),
                "e4m3",
                tuple(alone_out.shape),
            ),
        )
        half = t.tokens // 2
        sub = forward(t, STRICT, t.x[:half], t.eids[:half])
        parts["half_batch"] = compare(ref.out[:half], sub.out)
        parts["half_batch"]["requant"] = mx_bytes_diff(
            MXTensor(ref.mx.codes[:half], ref.mx.scales[:half], "e4m3", tuple(sub.out.shape)),
            sub.mx,
        )
        grad_alone = torch.cat(
            [backward_dx(t, STRICT, t.dy[i : i + 1], t.x[i : i + 1], t.eids[i : i + 1])
             for i in range(n_alone)]
        )  # fmt: skip
        parts["alone_rows_grad"] = compare(self.bwd(STRICT)[:n_alone], grad_alone)
        return self._merge(parts)

    def C1(self):
        t, ref = self.t, self.fwd(STRICT)
        perm = torch.randperm(t.tokens, generator=torch.Generator().manual_seed(7)).to(t.x.device)
        out = forward(t, STRICT, t.x[perm], t.eids[perm])
        parts = {"permuted_rows": compare(ref.out[perm], out.out)}
        parts["permuted_rows"]["requant"] = mx_bytes_diff(
            MXTensor(ref.mx.codes[perm], ref.mx.scales[perm], "e4m3", tuple(out.out.shape)), out.mx
        )
        g = backward_dx(t, STRICT, t.dy[perm], t.x[perm], t.eids[perm])
        parts["permuted_grad"] = compare(self.bwd(STRICT)[perm], g)
        return self._merge(parts)

    def C2(self):
        t, ref = self.t, self.fwd(STRICT)
        parts = {}
        for i in range(2):
            rerun = forward(t, STRICT)
            parts[f"forward_rerun{i}"] = compare(ref.out, rerun.out)
            parts[f"forward_rerun{i}"]["requant"] = mx_bytes_diff(ref.mx, rerun.mx)
        parts["backward_rerun"] = compare(self.bwd(STRICT), backward_dx(t, STRICT))
        return self._merge(parts)

    @staticmethod
    def _merge(parts: dict[str, dict[str, Any]]) -> dict[str, Any]:
        worst = max(parts.values(), key=lambda p: (p["n_mismatch"], p["max_abs"]))
        rep = {k: worst[k] for k in ("n_mismatch", "max_abs", "max_ulp", "first_divergent_token")}
        rep["bitwise_equal"] = all(
            p["bitwise_equal"] and p.get("requant", {}).get("bitwise_equal", True)
            for p in parts.values()
        )
        rep["numel"] = sum(p["numel"] for p in parts.values())
        rep["mismatch_frac"] = sum(p["n_mismatch"] for p in parts.values()) / rep["numel"]
        rep["parts"] = parts
        return rep

    def run(self, rows: tuple[str, ...] = ROW_IDS) -> dict[str, Any]:
        out = {}
        for r in rows:
            if r == "A0":
                out[r] = self.A0()
            elif r in ROW_CONTRACTS:
                out[r] = self.factor_row(r)
            else:
                out[r] = getattr(self, r)()
        return out


def run_ablation(cfg: AblationConfig | None = None, rows: tuple[str, ...] = ROW_IDS):
    """``{target: {"meta": ..., "rows": {row: report}}}`` for every configured target."""
    cfg = cfg or AblationConfig()
    cfg.validate()
    ok, why = harness_available()
    if not ok:
        raise RuntimeError(f"MX ablation harness unavailable: {why}")
    res = {}
    for name in cfg.targets:
        t = build_target(cfg, name)
        ab = Ablation(t, cfg)
        res[name] = {"meta": ab.meta(), "rows": ab.run(rows)}
        del ab, t
        torch.cuda.empty_cache()
    return res


# --------------------------------------------------------------------------- signature checker


def check_row(row_id: str, rep: dict[str, Any], meta: dict[str, Any]) -> list[str]:
    """Problems of one row against its required signature (empty list = as required)."""
    bad: list[str] = []
    if row_id in ("A0", "C0", "C1", "C2"):
        if not rep["bitwise_equal"]:
            bad.append(f"{row_id}: not bitwise equal ({rep['n_mismatch']} mismatching elements)")
        if rep.get("max_abs", 0.0) != 0.0:
            bad.append(f"{row_id}: max_abs {rep['max_abs']:.3g} != 0")
        if rep.get("first_divergent_token") is not None:
            bad.append(f"{row_id}: a divergent token was found")
        if row_id == "A0":
            if not rep["requant"]["bitwise_equal"]:
                bad.append("A0: MXFP8 bytes of the output differ")
            if not rep["grad"]["bitwise_equal"]:
                bad.append("A0: gradients differ")
            if not rep["logp"]["bitwise_equal"]:
                bad.append("A0: selected logp differs")
        return bad
    if row_id == "A6":
        if meta["target"] == "dense_proj":
            if not rep["bitwise_equal"]:
                bad.append("A6 dense: a linear layer's dX must not depend on the activations")
        elif rep["bitwise_equal"] or rep["max_abs"] <= 0:
            bad.append("A6 expert_mlp: expected a gradient drift through the SwiGLU backward")
        return bad
    # root-cause rows: a different contract must show its drift (never claimed equal)
    if rep["bitwise_equal"] or rep["first_divergent_token"] is None:
        return [f"{row_id}: no divergence found; the fixture does not expose this factor"]
    if rep["max_abs"] <= 0 or rep["max_ulp"] < 1:
        bad.append(f"{row_id}: expected a nonzero max_abs and ULP distance")
    if row_id != "A1" and rep["logp"]["max_abs"] <= 0 and rep["logp"]["bitwise_equal"]:
        bad.append(f"{row_id}: expected selected-logp drift")
    if row_id == "A1" and not meta.get("weight_dequant_bf16_exact", True):
        bad.append("A1: BF16 dequant of the weights was inexact; drift is not the GEMM path alone")
    if row_id in ("A4a", "A4b"):
        sat = meta["act_saturation"]["floor"]["elem_frac"]
        if sat <= 0:
            bad.append(f"{row_id}: the fixture has no activation saturation under the floor rule")
        if row_id == "A4a" and meta["act_saturation"]["ceil"]["elem_frac"] != 0:
            bad.append("A4a: the ceil rule must not saturate")
    if row_id == "A4c" and meta["weight_saturation"]["ceil"]["elem_frac"] != 0:
        bad.append("A4c: the ceil rule must not saturate the weights")
    return bad
