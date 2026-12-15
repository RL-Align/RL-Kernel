# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Kimi-K3.1-Pro unmerged all-linear and routed-expert LoRA (RFC #924 item 25).

Numeric profile ``k31-lora-v1`` covers every linear family in Kimi-K3.1-Pro:
  - KDA attention targets: ``q_proj, k_proj, v_proj, g_proj, o_proj``
  - Gated MLA / DSA attention targets: ``q_a_proj, q_b_proj, kv_a_proj, kv_b_proj,
    o_proj, o_gate_proj``
  - Layer-0 dense MLP targets: ``gate_proj, up_proj, down_proj``
  - MoE shared-expert targets (2 shared experts): ``shared_gate_up_proj, shared_down_proj``
  - MoE routed-expert targets (896 routed experts, top-16): ``routed_fc1, routed_fc2``
    supporting both per-expert independent adapters ``[E, r, in] / [E, out, r]``
    and shared-across-experts adapters ``[1, r, in] / [1, out, r]``.

Strict contract invariants:
  1. Frozen base weights (MXFP4/FP8/BF16) are NEVER merged or modified. Calling
     :meth:`K31LoraAdapter.merge_into_base` or :meth:`K31RoutedExpertLoraAdapter.merge_into_base`
     always fails closed with :class:`BaseWeightMergeForbiddenError`.
  2. Forward arithmetic is strictly row-independent (batch-size and permutation
     invariant) and bitwise identical between training and rollout.
  3. Autograd backward produces deterministic FP32 gradients ``(dx, dA, dB)``
     with fixed ascending reduction order over tokens per expert.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

PROFILE = "k31-lora-v1"

KDA_ATTN_TARGETS = ("q_proj", "k_proj", "v_proj", "g_proj", "o_proj")
GATED_MLA_ATTN_TARGETS = (
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj",
    "kv_b_proj",
    "o_proj",
    "o_gate_proj",
)
DENSE_MLP_TARGETS = ("gate_proj", "up_proj", "down_proj")
SHARED_EXPERT_TARGETS = ("shared_gate_up_proj", "shared_down_proj")
ROUTED_EXPERT_TARGETS = ("routed_fc1", "routed_fc2")

K31_NUM_ROUTED_EXPERTS = 896
K31_NUM_EXPERTS_PER_TOK = 16


class BaseWeightMergeForbiddenError(RuntimeError):
    """Fail-closed error: LoRA adapters must never be merged into frozen K3.1 base weights."""


def _get_cuda_ext():
    try:
        from rl_engine import _C
    except ImportError:
        return None
    if not hasattr(_C, "k31_lora_epilogue_add"):
        return None
    return _C


def lora_epilogue_add_reference(y_base: Tensor, delta: Tensor, scale: float) -> Tensor:
    """Bit-exact FP32 reference for ``BF16(FP32(y_base) + scale * delta)``."""
    base_f = y_base.to(torch.float32)
    scale_t = torch.tensor(float(scale), dtype=torch.float32, device=delta.device)
    scaled = delta.to(torch.float32) * scale_t
    return (base_f + scaled).to(torch.bfloat16)


def lora_epilogue_add(
    y_base: Tensor,
    delta: Tensor,
    scale: float,
    *,
    allow_fallback: bool = True,
) -> Tensor:
    """Fused unmerged LoRA epilogue: ``BF16(FP32(y_base) + scale * delta)``."""
    yb = y_base.contiguous()
    dl = delta.float().contiguous()
    if yb.is_cuda:
        ext = _get_cuda_ext()
        if ext is not None:
            return ext.k31_lora_epilogue_add(yb, dl, float(scale))
        if not allow_fallback:
            raise RuntimeError("CUDA k31_lora_epilogue_add unavailable")
    return lora_epilogue_add_reference(yb, dl, scale)


def grouped_expert_lora_down_reference(
    x: Tensor,
    lora_a: Tensor,
    expert_ids: Tensor,
) -> Tensor:
    """Bit-exact reference matching the 32-lane x 8-elem + ascending fold CUDA kernel."""
    m, k = int(x.shape[0]), int(x.shape[1])
    e_cnt, r, k_a = int(lora_a.shape[0]), int(lora_a.shape[1]), int(lora_a.shape[2])
    if k != k_a:
        raise ValueError(f"x K={k} != lora_a K={k_a}")
    out = torch.zeros((m, r), dtype=torch.bfloat16, device=x.device)
    if m == 0 or r == 0:
        return out

    xf = x.to(torch.float32)
    af = lora_a.to(torch.float32)
    eids = expert_ids.to(torch.int64)
    valid = (eids >= 0) & (eids < e_cnt)

    valid_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return out

    sel_e = eids[valid_idx]
    num_v8 = k >> 3
    tail_start = num_v8 << 3

    lane_acc = torch.zeros((valid_idx.numel(), r, 32), dtype=torch.float32, device=x.device)
    if num_v8 > 0:
        xv_main = xf[valid_idx, :tail_start]
        av_main = af[sel_e, :, :tail_start]
        pad_v8 = (-num_v8) % 32
        if pad_v8 > 0:
            xv_main = torch.nn.functional.pad(xv_main, (0, pad_v8 * 8))
            av_main = torch.nn.functional.pad(av_main, (0, pad_v8 * 8))
        n_steps = (num_v8 + pad_v8) // 32
        xv = xv_main.view(-1, 1, n_steps, 32, 8)
        av = av_main.view(-1, r, n_steps, 32, 8)
        # Strict step-by-step, j=0..7 ascending order per lane matching CUDA dot8_exact.
        for s in range(n_steps):
            for j in range(8):
                lane_acc = lane_acc + xv[:, :, s, :, j] * av[:, :, s, :, j]

    if tail_start < k:
        for ki in range(tail_start, k):
            lane_acc[:, :, 0] = lane_acc[:, :, 0] + xf[valid_idx, ki : ki + 1] * af[sel_e, :, ki]

    # Deterministic ascending lane 0..31 fold.
    total = torch.zeros((valid_idx.numel(), r), dtype=torch.float32, device=x.device)
    for lane in range(32):
        total = total + lane_acc[:, :, lane]
    out[valid_idx] = total.to(torch.bfloat16)
    return out


def grouped_expert_lora_up_add_reference(
    y_base: Tensor,
    h: Tensor,
    lora_b: Tensor,
    expert_ids: Tensor,
    scale: float,
) -> Tensor:
    """Bit-exact reference matching the ascending r=0..R-1 CUDA up+epilogue kernel."""
    m, n = int(y_base.shape[0]), int(y_base.shape[1])
    e_cnt, n_b, r = int(lora_b.shape[0]), int(lora_b.shape[1]), int(lora_b.shape[2])
    if n != n_b or int(h.shape[1]) != r:
        raise ValueError("Shape mismatch in grouped_expert_lora_up_add_reference")
    base_f = y_base.to(torch.float32)
    if m == 0 or n == 0:
        return base_f.to(torch.bfloat16)

    out = base_f.to(torch.bfloat16).clone()
    eids = expert_ids.to(torch.int64)
    valid = (eids >= 0) & (eids < e_cnt)
    valid_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        return out

    hf = h[valid_idx].to(torch.float32)  # [Mv, R]
    bf = lora_b[eids[valid_idx]].to(torch.float32)  # [Mv, N, R]
    acc = torch.zeros((valid_idx.numel(), n), dtype=torch.float32, device=y_base.device)
    for ri in range(r):
        acc = acc + hf[:, ri : ri + 1] * bf[:, :, ri]
    scale_t = torch.tensor(float(scale), dtype=torch.float32, device=y_base.device)
    out[valid_idx] = (base_f[valid_idx] + scale_t * acc).to(torch.bfloat16)
    return out


def grouped_expert_lora_down(
    x: Tensor,
    lora_a: Tensor,
    expert_ids: Tensor,
    *,
    allow_fallback: bool = True,
) -> Tensor:
    """Batch-invariant grouped routed-expert down projection ``h = BF16(x @ A[e]^T)``."""
    xc = x.contiguous()
    ac = lora_a.contiguous()
    ec = expert_ids.to(torch.int32).contiguous()
    if xc.is_cuda:
        ext = _get_cuda_ext()
        if ext is not None:
            return ext.k31_grouped_expert_lora_down(xc, ac, ec)
        if not allow_fallback:
            raise RuntimeError("CUDA k31_grouped_expert_lora_down unavailable")
    return grouped_expert_lora_down_reference(xc, ac, ec)


def grouped_expert_lora_up_add(
    y_base: Tensor,
    h: Tensor,
    lora_b: Tensor,
    expert_ids: Tensor,
    scale: float,
    *,
    allow_fallback: bool = True,
) -> Tensor:
    """Batch-invariant grouped routed-expert up projection fused with residual add."""
    ybc = y_base.contiguous()
    hc = h.contiguous()
    bc = lora_b.contiguous()
    ec = expert_ids.to(torch.int32).contiguous()
    if ybc.is_cuda:
        ext = _get_cuda_ext()
        if ext is not None:
            return ext.k31_grouped_expert_lora_up_add(ybc, hc, bc, ec, float(scale))
        if not allow_fallback:
            raise RuntimeError("CUDA k31_grouped_expert_lora_up_add unavailable")
    return grouped_expert_lora_up_add_reference(ybc, hc, bc, ec, scale)


def grouped_expert_lora_backward(
    dy: Tensor,
    x: Tensor,
    h: Tensor,
    lora_a: Tensor,
    lora_b: Tensor,
    expert_ids: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Deterministic FP32 backward for grouped routed-expert unmerged LoRA.

    Returns ``(dx [M, K] FP32, dA [E, R, K] FP32, dB [E, N, R] FP32)``.
    Weight gradients reduce over each expert's routed rows in ascending row
    index order so results are deterministic run-to-run.
    """
    m, k = int(x.shape[0]), int(x.shape[1])
    e_cnt, r = int(lora_a.shape[0]), int(lora_a.shape[1])
    n = int(lora_b.shape[1])
    dev = x.device

    dx = torch.zeros((m, k), dtype=torch.float32, device=dev)
    da = torch.zeros((e_cnt, r, k), dtype=torch.float32, device=dev)
    db = torch.zeros((e_cnt, n, r), dtype=torch.float32, device=dev)
    if m == 0:
        return dx, da, db

    eids = expert_ids.to(torch.int64)
    dd = dy.to(torch.float32) * float(scale)  # [M, N]
    xf = x.to(torch.float32)
    hf = h.to(torch.float32)
    af = lora_a.detach().to(torch.float32)
    bf = lora_b.detach().to(torch.float32)

    # Identify active experts in deterministic ascending expert ID order.
    unique_experts = torch.unique(eids[(eids >= 0) & (eids < e_cnt)], sorted=True)
    for e_t in unique_experts.tolist():
        idx = torch.nonzero(eids == e_t, as_tuple=False).squeeze(-1)  # sorted ascending
        dd_e = dd[idx]  # [Me, N]
        h_e = hf[idx]  # [Me, R]
        x_e = xf[idx]  # [Me, K]
        # Reduce outer products in ascending routed row order, independent of GEMM tiling.
        # dh_e = dd_e @ B[e]    -> [Me, R]
        dh_e = dd_e @ bf[e_t]
        for row in range(idx.numel()):
            db[e_t].add_(torch.outer(dd_e[row], h_e[row]))
            da[e_t].add_(torch.outer(dh_e[row], x_e[row]))
        # dx_e = dh_e @ A[e]    -> [Me, K]
        dx[idx] = dh_e @ af[e_t]

    return dx, da, db


class _K31GroupedExpertLoraFn(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        y_base: Tensor,
        x: Tensor,
        lora_a: Tensor,
        lora_b: Tensor,
        expert_ids: Tensor,
        scale: float,
        allow_fallback: bool,
    ) -> Tensor:
        h = grouped_expert_lora_down(x, lora_a, expert_ids, allow_fallback=allow_fallback)
        out = grouped_expert_lora_up_add(
            y_base, h, lora_b, expert_ids, scale, allow_fallback=allow_fallback
        )
        ctx.save_for_backward(x, h, lora_a, lora_b, expert_ids)
        ctx.scale = float(scale)
        ctx.y_base_dtype = y_base.dtype
        return out

    @staticmethod
    def backward(ctx, grad_output: Tensor):  # type: ignore[override]
        x, h, lora_a, lora_b, expert_ids = ctx.saved_tensors
        dx, da, db = grouped_expert_lora_backward(
            grad_output, x, h, lora_a, lora_b, expert_ids, ctx.scale
        )
        dy_base = grad_output.to(ctx.y_base_dtype)
        return (
            dy_base,
            dx.to(x.dtype),
            da.to(lora_a.dtype),
            db.to(lora_b.dtype),
            None,
            None,
            None,
        )


@dataclass
class K31LoraAdapter:
    """Single-linear unmerged BF16 LoRA adapter (attention / dense MLP / shared expert)."""

    a: Tensor  # BF16 [r, in]
    b: Tensor  # BF16 [out, r]
    alpha: float
    target_name: str = ""

    def __post_init__(self) -> None:
        if self.a.dtype != torch.bfloat16 or self.b.dtype != torch.bfloat16:
            raise TypeError("K31LoraAdapter A and B must be BF16")
        if self.a.dim() != 2 or self.b.dim() != 2 or self.b.shape[1] != self.a.shape[0]:
            raise ValueError(
                f"Mismatched LoRA shapes: A={tuple(self.a.shape)}, B={tuple(self.b.shape)}"
            )

    @property
    def rank(self) -> int:
        return int(self.a.shape[0])

    @property
    def scale(self) -> float:
        return float(self.alpha) / self.rank

    @property
    def in_features(self) -> int:
        return int(self.a.shape[1])

    @property
    def out_features(self) -> int:
        return int(self.b.shape[0])

    @classmethod
    def init(
        cls,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float,
        *,
        target_name: str = "",
        device: torch.device | str = "cuda",
        seed: int = 0,
        zero_b: bool = False,
        requires_grad: bool = False,
    ) -> "K31LoraAdapter":
        g = torch.Generator(device="cpu").manual_seed(seed)
        a = torch.randn((rank, in_features), generator=g, dtype=torch.float32) / (in_features**0.5)
        a = a.to(device=device, dtype=torch.bfloat16)
        if zero_b:
            b = torch.zeros((out_features, rank), dtype=torch.bfloat16, device=device)
        else:
            b = torch.randn((out_features, rank), generator=g, dtype=torch.float32) / (rank**0.5)
            b = b.to(device=device, dtype=torch.bfloat16)
        if requires_grad:
            a = a.detach().requires_grad_(True)
            b = b.detach().requires_grad_(True)
        return cls(a=a, b=b, alpha=alpha, target_name=target_name)

    def merge_into_base(self, base_weight: Tensor) -> None:  # noqa: ARG002
        """Fail closed: K3.1 frozen MXFP4/FP8 base weights must never be merged."""
        raise BaseWeightMergeForbiddenError(
            f"Refusing to merge LoRA adapter {self.target_name!r} into frozen base weight "
            "(profile k31-lora-v1 requires unmerged train+rollout parity)"
        )

    def apply(
        self,
        y_base: Tensor,
        x: Tensor,
        *,
        allow_fallback: bool = True,
    ) -> Tensor:
        """Apply unmerged LoRA: ``BF16(FP32(y_base) + scale * (BF16(x @ A^T) @ B^T))``."""
        if x.dtype != torch.bfloat16 or x.shape[-1] != self.in_features:
            raise ValueError(
                f"Expected BF16 x[..., {self.in_features}], got {x.dtype} {tuple(x.shape)}"
            )
        if y_base.shape != (*x.shape[:-1], self.out_features):
            raise ValueError("y_base leading dimensions must match x and width must match B")
        lead_shape = x.shape[:-1]
        x2d = x.reshape(-1, self.in_features)
        y2d = y_base.reshape(-1, self.out_features)
        eids = torch.zeros((x2d.shape[0],), dtype=torch.int32, device=x.device)
        out2d = _K31GroupedExpertLoraFn.apply(
            y2d,
            x2d,
            self.a.unsqueeze(0),
            self.b.unsqueeze(0),
            eids,
            self.scale,
            allow_fallback,
        )
        return out2d.reshape(*lead_shape, self.out_features)


@dataclass
class K31RoutedExpertLoraAdapter:
    """Unmerged BF16 LoRA for Kimi-K3.1 896 routed experts (per-expert or shared-expert)."""

    a: Tensor  # BF16 [E, r, in] (or E=1 when shared_across_experts=True)
    b: Tensor  # BF16 [E, out, r]
    alpha: float
    target_name: str = "routed_fc1"
    shared_across_experts: bool = False

    def __post_init__(self) -> None:
        if self.a.dtype != torch.bfloat16 or self.b.dtype != torch.bfloat16:
            raise TypeError("K31RoutedExpertLoraAdapter A and B must be BF16")
        if self.a.dim() != 3 or self.b.dim() != 3:
            raise ValueError("Routed expert LoRA A and B must be 3D [E, r, in] / [E, out, r]")
        if self.a.shape[0] != self.b.shape[0] or self.a.shape[1] != self.b.shape[2]:
            raise ValueError(
                f"Mismatched routed LoRA shapes: A={tuple(self.a.shape)}, B={tuple(self.b.shape)}"
            )
        if self.shared_across_experts and self.a.shape[0] != 1:
            raise ValueError("shared_across_experts=True requires E=1")

    @property
    def num_experts(self) -> int:
        return int(self.a.shape[0])

    @property
    def rank(self) -> int:
        return int(self.a.shape[1])

    @property
    def scale(self) -> float:
        return float(self.alpha) / self.rank

    @property
    def in_features(self) -> int:
        return int(self.a.shape[2])

    @property
    def out_features(self) -> int:
        return int(self.b.shape[1])

    @classmethod
    def init(
        cls,
        num_experts: int,
        in_features: int,
        out_features: int,
        rank: int,
        alpha: float,
        *,
        target_name: str = "routed_fc1",
        shared_across_experts: bool = False,
        device: torch.device | str = "cuda",
        seed: int = 0,
        zero_b: bool = False,
        requires_grad: bool = False,
    ) -> "K31RoutedExpertLoraAdapter":
        e_dim = 1 if shared_across_experts else num_experts
        g = torch.Generator(device="cpu").manual_seed(seed)
        a = torch.randn((e_dim, rank, in_features), generator=g, dtype=torch.float32) / (
            in_features**0.5
        )
        a = a.to(device=device, dtype=torch.bfloat16)
        if zero_b:
            b = torch.zeros((e_dim, out_features, rank), dtype=torch.bfloat16, device=device)
        else:
            b = torch.randn((e_dim, out_features, rank), generator=g, dtype=torch.float32) / (
                rank**0.5
            )
            b = b.to(device=device, dtype=torch.bfloat16)
        if requires_grad:
            a = a.detach().requires_grad_(True)
            b = b.detach().requires_grad_(True)
        return cls(
            a=a,
            b=b,
            alpha=alpha,
            target_name=target_name,
            shared_across_experts=shared_across_experts,
        )

    def merge_into_base(self, base_weights: Tensor) -> None:  # noqa: ARG002
        """Fail closed: frozen MXFP4 expert weights must never be merged."""
        raise BaseWeightMergeForbiddenError(
            f"Refusing to merge routed expert LoRA {self.target_name!r} into frozen MXFP4 experts"
        )

    def apply(
        self,
        y_base: Tensor,
        x: Tensor,
        expert_ids: Tensor,
        *,
        allow_fallback: bool = True,
    ) -> Tensor:
        """Apply routed expert LoRA to ``M`` token-expert pairs ``x[M, K]``, ``expert_ids[M]``."""
        if x.dtype != torch.bfloat16 or x.dim() != 2 or x.shape[1] != self.in_features:
            raise ValueError(
                f"Expected BF16 x[M, {self.in_features}], got {x.dtype} {tuple(x.shape)}"
            )
        if y_base.dim() != 2 or y_base.shape != (x.shape[0], self.out_features):
            raise ValueError(
                f"Expected y_base[{x.shape[0]}, {self.out_features}], got {tuple(y_base.shape)}"
            )
        if expert_ids.shape != (x.shape[0],) or expert_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("expert_ids must be integer IDs of shape [M]")
        limit = K31_NUM_ROUTED_EXPERTS if self.shared_across_experts else self.num_experts
        if ((expert_ids < 0) | (expert_ids >= limit)).any().item():
            raise ValueError("expert_ids out of range")
        eids = (
            torch.zeros((x.shape[0],), dtype=torch.int32, device=x.device)
            if self.shared_across_experts
            else expert_ids.to(torch.int32)
        )
        return _K31GroupedExpertLoraFn.apply(
            y_base, x, self.a, self.b, eids, self.scale, allow_fallback
        )


@dataclass
class K31LayerLoraBundle:
    """All unmerged LoRA adapters attached to one Kimi-K3.1-Pro decoder layer."""

    layer_idx: int
    layer_kind: str  # "kda" or "dsa"
    is_dense_layer: bool
    attention: dict[str, K31LoraAdapter] = field(default_factory=dict)
    dense_mlp: dict[str, K31LoraAdapter] = field(default_factory=dict)
    shared_experts: dict[str, K31LoraAdapter] = field(default_factory=dict)
    routed_experts: dict[str, K31RoutedExpertLoraAdapter] = field(default_factory=dict)
    policy_version: str = "v0"

    def export_sync_tensors(self) -> dict[str, Tensor]:
        """Export adapter-only tensors for train -> rollout weight sync (never base weights)."""
        prefix = f"layers.{self.layer_idx}"
        out: dict[str, Tensor] = {}
        # Legacy A/B-only payloads have one externally configured alpha per layer.
        groups = (self.attention, self.dense_mlp, self.shared_experts, self.routed_experts)
        if len({adapter.alpha for group in groups for adapter in group.values()}) > 1:
            raise ValueError("mixed alpha cannot be represented by a single layer sync alpha")
        for name, ad in self.attention.items():
            out[f"{prefix}.attn.{name}.lora_A"] = ad.a.detach().clone()
            out[f"{prefix}.attn.{name}.lora_B"] = ad.b.detach().clone()
        for name, ad in self.dense_mlp.items():
            out[f"{prefix}.dense_mlp.{name}.lora_A"] = ad.a.detach().clone()
            out[f"{prefix}.dense_mlp.{name}.lora_B"] = ad.b.detach().clone()
        for name, ad in self.shared_experts.items():
            out[f"{prefix}.shared_mlp.{name}.lora_A"] = ad.a.detach().clone()
            out[f"{prefix}.shared_mlp.{name}.lora_B"] = ad.b.detach().clone()
        for name, routed_ad in self.routed_experts.items():
            out[f"{prefix}.routed_moe.{name}.lora_A"] = routed_ad.a.detach().clone()
            out[f"{prefix}.routed_moe.{name}.lora_B"] = routed_ad.b.detach().clone()
        return out

    @classmethod
    def from_sync_tensors(
        cls,
        *,
        layer_idx: int,
        layer_kind: str,
        is_dense_layer: bool,
        tensors: dict[str, Tensor],
        alpha: float,
        policy_version: str = "v0",
    ) -> "K31LayerLoraBundle":
        """Reconstruct a rollout-side layer bundle from exported adapter-only sync tensors."""
        prefix = f"layers.{layer_idx}."
        used: set[str] = set()

        def _take_linear(group: str, targets: tuple[str, ...]) -> dict[str, K31LoraAdapter]:
            res: dict[str, K31LoraAdapter] = {}
            for t in targets:
                ka = f"{prefix}{group}.{t}.lora_A"
                kb = f"{prefix}{group}.{t}.lora_B"
                if ka in tensors or kb in tensors:
                    if ka not in tensors or kb not in tensors:
                        raise ValueError(f"Incomplete LoRA pair for {prefix}{group}.{t}")
                    used.update((ka, kb))
                    res[t] = K31LoraAdapter(
                        a=tensors[ka], b=tensors[kb], alpha=alpha, target_name=t
                    )
            return res

        attn_targets = KDA_ATTN_TARGETS if layer_kind == "kda" else GATED_MLA_ATTN_TARGETS
        attn = _take_linear("attn", attn_targets)
        dense = _take_linear("dense_mlp", DENSE_MLP_TARGETS)
        shared = _take_linear("shared_mlp", SHARED_EXPERT_TARGETS)

        routed: dict[str, K31RoutedExpertLoraAdapter] = {}
        for t in ROUTED_EXPERT_TARGETS:
            ka = f"{prefix}routed_moe.{t}.lora_A"
            kb = f"{prefix}routed_moe.{t}.lora_B"
            if ka in tensors or kb in tensors:
                if ka not in tensors or kb not in tensors:
                    raise ValueError(f"Incomplete routed LoRA pair for {prefix}routed_moe.{t}")
                used.update((ka, kb))
                a_t, b_t = tensors[ka], tensors[kb]
                routed[t] = K31RoutedExpertLoraAdapter(
                    a=a_t,
                    b=b_t,
                    alpha=alpha,
                    target_name=t,
                    shared_across_experts=(a_t.shape[0] == 1),
                )

        leftover = [k for k in tensors if k.startswith(prefix) and k not in used]
        if leftover:
            raise ValueError(f"Unexpected or unconsumed adapter tensors: {sorted(leftover)[:4]}")

        return cls(
            layer_idx=layer_idx,
            layer_kind=layer_kind,
            is_dense_layer=is_dense_layer,
            attention=attn,
            dense_mlp=dense,
            shared_experts=shared,
            routed_experts=routed,
            policy_version=policy_version,
        )

    def parameters(self) -> list[Tensor]:
        params: list[Tensor] = []
        for d in (self.attention, self.dense_mlp, self.shared_experts):
            for ad in d.values():
                params.extend((ad.a, ad.b))
        for routed_ad in self.routed_experts.values():
            params.extend((routed_ad.a, routed_ad.b))
        return params

    def metadata(self) -> dict[str, Any]:
        return {
            "profile": PROFILE,
            "layer_idx": self.layer_idx,
            "layer_kind": self.layer_kind,
            "is_dense_layer": self.is_dense_layer,
            "policy_version": self.policy_version,
            "attention_targets": sorted(self.attention.keys()),
            "dense_mlp_targets": sorted(self.dense_mlp.keys()),
            "shared_expert_targets": sorted(self.shared_experts.keys()),
            "routed_expert_targets": sorted(self.routed_experts.keys()),
        }
