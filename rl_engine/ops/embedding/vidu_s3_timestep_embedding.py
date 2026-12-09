# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Vidu S3 timestep embedding and its pinned table (RFC #1015 item 25 ``timestep_embedding_table``).

Semantics (clean-room, from the released inference code ``engine/transformer/modules/layers.py``
``TimestepEmbedding`` and the table precompute in ``models/{dense,moe}_backbone.py``,
GensPI/Vidu-S3 commit ``8bbc0e7f``):

``tm = bf16(t_bf16 * 1000)``; ``freq[i] = exp(-ln(10000) * i / 128)`` (fp32, ``i = 0..127``);
``phase = float(tm) * freq``; ``feat = bf16([cos(phase), sin(phase)])`` (256);
``pre = Linear1(feat)``;
``hid = silu(pre)`` (evaluated in fp32 and rounded once, for both values of the ``fp32_silu``
flag); ``out = Linear2(hid)``. The released model evaluates this ONCE at load, on the CPU in
BF16, for the schedule ``timesteps (+ i0_renoise_t)`` and bakes the result into the AdaLN /
FinalLayer tables. :func:`build_released_table` reproduces that path; :class:`PinnedTimestepTable`
carries it with a runtime ``table_identity``. The strict training contract is to *look the table
up by step index* instead of recomputing it (:meth:`PinnedTimestepTable.lookup`), because a GPU
recomputation is not bitwise equal to the CPU table
(see ``docs/contracts/vidu_s3_timestep_embedding.md``).

:func:`vidu_s3_timestep_embedding` is the batch-invariant, deterministic CUDA op
(``vidu-s3-temb-cuda-v1``) with autograd for the time-MLP weights/biases;
Its accumulation order is fixed by construction (see the .cu header and the contract).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from typing import Sequence

import torch
import torch.nn.functional as F

__all__ = [
    "AVATAR_TIMESTEPS",
    "EDITING_TIMESTEPS",
    "PinnedTimestepTable",
    "TableIdentity",
    "TEMB_PROFILE",
    "build_released_table",
    "released_schedule",
    "table_identity",
    "timestep_embedding_reference",
    "timestep_features_reference",
    "vidu_s3_timestep_embedding",
]

TEMB_PROFILE = "vidu-s3-temb-cuda-v1"
AVATAR_TIMESTEPS = (0.0, 0.75, 0.953125, 1.0)
EDITING_TIMESTEPS = (0.0, 0.75, 1.0)
_FEAT = 256


def released_schedule(task: str, i0_renoise_t: float = 0.0) -> tuple[float, ...]:
    """Timestep schedule of the released table: ``timesteps`` plus ``i0_renoise_t`` when nonzero
    (Avatar only; Editing has no re-noise entry)."""
    if task == "avatar":
        base = AVATAR_TIMESTEPS
    elif task == "editing":
        base = EDITING_TIMESTEPS
        if i0_renoise_t:
            raise ValueError("i0_renoise_t applies to Avatar only")
    else:
        raise ValueError(f"task must be 'avatar' or 'editing', got {task!r}")
    return (*base, float(i0_renoise_t)) if i0_renoise_t else base


def _check_weights(w1, b1, w2, b2):
    for name, p in (("w1", w1), ("b1", b1), ("w2", w2), ("b2", b2)):
        if p.dtype != torch.bfloat16:
            raise TypeError(f"{name} must be bfloat16, got {p.dtype}")
    h = w1.shape[0]
    if w1.shape != (h, _FEAT) or w2.shape != (h, h) or b1.shape != (h,) or b2.shape != (h,):
        raise ValueError(
            f"expected w1 [H,256], b1 [H], w2 [H,H], b2 [H]; got {tuple(w1.shape)}, "
            f"{tuple(b1.shape)}, {tuple(w2.shape)}, {tuple(b2.shape)}"
        )


def _check_t(t: torch.Tensor) -> None:
    if t.dtype != torch.bfloat16 or t.dim() != 1:
        raise TypeError(
            f"t must be a 1-D bfloat16 tensor (the released path rounds t to bf16 before the "
            f"x1000 scale); got dtype={t.dtype}, dim={t.dim()}. "
            "Cast explicitly with .to(torch.bfloat16)."
        )


def timestep_features_reference(t: torch.Tensor) -> torch.Tensor:
    """Sinusoidal features ``[M, 256]`` bf16 of a bf16 time vector, torch ops on ``t.device``."""
    _check_t(t)
    index = torch.arange(128, device=t.device, dtype=torch.float32)
    freq = torch.exp(-math.log(10000) * index / 128)
    phase = (t * 1000).float()[:, None] * freq
    return torch.cat((phase.cos(), phase.sin()), dim=-1).to(torch.bfloat16)


def timestep_embedding_reference(t, w1, b1, w2, b2, *, fp32_silu: bool = False) -> torch.Tensor:
    """Plain-torch evaluation on the tensors' device (the released module semantics)."""
    _check_weights(w1, b1, w2, b2)
    feat = timestep_features_reference(t)
    hidden = F.linear(feat, w1, b1)
    hidden = F.silu(hidden.float()).to(hidden.dtype) if fp32_silu else F.silu(hidden)
    return F.linear(hidden, w2, b2)


_DET_READY = False


def _require_det_cublaslt(ref: torch.Tensor) -> None:
    """The det profile runs on the repo's cuBLASLt no-split-K contract (batch invariant)."""
    global _DET_READY
    if _DET_READY:
        return
    from rl_engine.backends.cuda.gemm import det_gemm as dg

    if dg.det_gemm_backend() != dg._CUBLASLT_BACKEND:
        raise RuntimeError(
            "gemm='det' needs the det_gemm cuBLASLt no-split-K startup contract "
            "(CUBLAS_WORKSPACE_CONFIG=:16:8 and CUBLASLT_WORKSPACE_SIZE=1 before the process "
            "starts, sm_90); use gemm='fused' otherwise"
        )
    dg._configure_cublaslt_nosplitk(ref)
    _DET_READY = True


class _TembFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, t, w1, b1, w2, b2, gemm):
        from rl_engine.backends.cuda.embedding import vidu_s3_timestep_embedding as be

        impl = be.backend()
        need = any(ctx.needs_input_grad[1:5])
        if gemm == "fused":
            out, hid, pre = impl.vidu_s3_temb_forward(t, w1, b1, w2, b2, bool(need))
        else:
            _require_det_cublaslt(w1)
            feat = impl.vidu_s3_temb_features(t)
            pre = torch.addmm(b1, feat, w1.t())  # cuBLASLt bias epilogue, one rounding
            hid = impl.vidu_s3_temb_silu(pre)
            out = torch.addmm(b2, hid, w2.t())
        if need:
            ctx.save_for_backward(t, w1, w2, hid, pre)
        return out

    @staticmethod
    def backward(ctx, dout):
        from rl_engine.backends.cuda.embedding import vidu_s3_timestep_embedding as be
        from rl_engine.ops.gemm.det_gemm import (
            det_gemm_linear_input_gradient,
            det_gemm_linear_weight_gradient,
        )

        impl = be.backend()
        t, w1, w2, hid, pre = ctx.saved_tensors
        dout = dout.contiguous()
        # The GEMMs go through the repo's strict det_gemm (fails closed when its startup contract
        # is not met); the elementwise / bias-gradient pieces are fixed-order kernels.
        dh = det_gemm_linear_input_gradient(dout, w2)
        dpre = impl.vidu_s3_temb_silu_bwd(dh.contiguous(), pre)
        dw2 = det_gemm_linear_weight_gradient(hid, dout)
        dw1 = det_gemm_linear_weight_gradient(impl.vidu_s3_temb_features(t), dpre)
        db2 = impl.vidu_s3_temb_colsum(dout)
        db1 = impl.vidu_s3_temb_colsum(dpre)
        return None, dw1, db1, dw2, db2, None


def vidu_s3_timestep_embedding(
    t: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    *,
    fp32_silu: bool = False,
    impl: str = "cuda",
    gemm: str = "det",
) -> torch.Tensor:
    """Timestep embeddings ``[M, H]`` bf16 for a bf16 time vector ``t`` ``[M]``.

    ``impl="cuda"`` runs the batch-invariant op (``vidu-s3-temb-cuda-v1``); ``impl="reference"``
    is plain torch. ``gemm`` selects the profile of the two linear layers (each profile is
    batch invariant by itself; the two profiles are not bitwise equal to each other):

    * ``"det"`` (default, training / large M): features kernel, the repo's strict det_gemm
      (cuBLASLt no-split-K; needs ``CUBLAS_WORKSPACE_CONFIG=:16:8`` and
      ``CUBLASLT_WORKSPACE_SIZE=1`` at process start, else it raises), then a
      silu kernel (the linears are `addmm`s with the cuBLASLt bias epilogue: one rounding).
    * ``"fused"`` (latency, M <= ~16): one fixed split-K tensor-core kernel per linear.

    Backward (autograd for ``w1, b1, w2, b2``) always uses the det_gemm GEMMs plus fixed-order
    elementwise / column-sum kernels. The ``fp32_silu`` flag is validated and accepted for API
    parity; the SiLU is bit-identical either way. ``t`` carries no gradient.
    """
    if not isinstance(fp32_silu, bool):
        raise TypeError("fp32_silu must be a bool")
    _check_weights(w1, b1, w2, b2)
    _check_t(t)
    if impl == "reference":
        return timestep_embedding_reference(t, w1, b1, w2, b2, fp32_silu=fp32_silu)
    if impl != "cuda":
        raise ValueError(f"unknown impl {impl!r}; expected 'cuda' or 'reference'")
    if gemm not in ("det", "fused"):
        raise ValueError(f"unknown gemm profile {gemm!r}; expected 'det' or 'fused'")
    for name, x in (("t", t), ("w1", w1), ("b1", b1), ("w2", w2), ("b2", b2)):
        if not x.is_cuda:
            raise ValueError(f"{name} must be a CUDA tensor for impl='cuda'")
    if t.requires_grad:
        raise ValueError("t is non-differentiable")
    return _TembFn.apply(
        t.contiguous(),
        w1.contiguous(),
        b1.contiguous(),
        w2.contiguous(),
        b2.contiguous(),
        gemm,
    )


# ---------------------------------------------------------------------------------------------
# Pinned table contract
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TableIdentity:
    """Runtime identity of a released timestep table (computed at runtime, never committed)."""

    task: str
    schedule: tuple[float, ...]
    dtype: str
    shape: tuple[int, int]
    fp32_silu: bool
    sha256: str
    producer: str  # "cpu-bf16-torch" -- the released load-time path
    torch_version: str
    cpu_capability: (
        str  # torch.backends.cpu.get_cpu_capability(); the CPU bf16 GEMM kernel is ISA dependent
    )

    def asdict(self) -> dict:
        d = asdict(self)
        d["schedule"] = list(self.schedule)
        d["shape"] = list(self.shape)
        return d


def _table_sha256(table: torch.Tensor) -> str:
    return hashlib.sha256(
        table.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def build_released_table(
    w1, b1, w2, b2, schedule: Sequence[float], *, fp32_silu: bool = False
) -> torch.Tensor:
    """Embeddings ``[len(schedule), H]`` bf16 built exactly as the released model does at load:
    on the CPU, one time per call (batch of 1), bf16 time tensor, autocast disabled."""
    _check_weights(w1, b1, w2, b2)
    w1, b1, w2, b2 = (p.detach().to("cpu") for p in (w1, b1, w2, b2))
    rows = []
    with torch.no_grad(), torch.autocast("cpu", enabled=False):
        for time in schedule:
            t = torch.tensor([float(time)], dtype=torch.bfloat16, device="cpu")
            rows.append(timestep_embedding_reference(t, w1, b1, w2, b2, fp32_silu=fp32_silu))
    return torch.cat(rows, dim=0)


def table_identity(
    table: torch.Tensor, schedule: Sequence[float], *, task: str, fp32_silu: bool
) -> TableIdentity:
    if table.dtype != torch.bfloat16 or table.dim() != 2 or table.shape[0] != len(schedule):
        raise ValueError("table must be bf16 [len(schedule), H]")
    return TableIdentity(
        task=task,
        schedule=tuple(float(s) for s in schedule),
        dtype="bfloat16",
        shape=(int(table.shape[0]), int(table.shape[1])),
        fp32_silu=bool(fp32_silu),
        sha256=_table_sha256(table),
        producer="cpu-bf16-torch",
        torch_version=torch.__version__,
        cpu_capability=torch.backends.cpu.get_cpu_capability(),
    )


class PinnedTimestepTable:
    """The released timestep embeddings, looked up by step index.

    Strict mode: training must consume exactly the tensor rollout consumed, so the table is
    built once (or loaded), its sha256 is recorded, and :meth:`lookup` returns rows of it. A
    different producer (a GPU recomputation) is *not* accepted as bitwise equal.
    """

    def __init__(self, table: torch.Tensor, identity: TableIdentity):
        if _table_sha256(table) != identity.sha256:
            raise ValueError("table bytes do not match the recorded sha256")
        self.table = table.detach().contiguous()
        self.identity = identity
        self._index = {float(s): i for i, s in enumerate(identity.schedule)}

    @classmethod
    def build(cls, w1, b1, w2, b2, *, task: str, i0_renoise_t: float = 0.0, fp32_silu=None):
        """Build with the released CPU path. ``fp32_silu`` defaults to the released choice
        (Avatar True, Editing False)."""
        if fp32_silu is None:
            fp32_silu = task == "avatar"
        schedule = released_schedule(task, i0_renoise_t)
        table = build_released_table(w1, b1, w2, b2, schedule, fp32_silu=fp32_silu)
        return cls(table, table_identity(table, schedule, task=task, fp32_silu=fp32_silu))

    def step_index(self, time: float) -> int:
        try:
            return self._index[float(time)]
        except KeyError:
            raise KeyError(
                f"time {time!r} is not in the pinned schedule {self.identity.schedule}"
            ) from None

    def lookup(self, step_index: int | torch.Tensor) -> torch.Tensor:
        """Rows of the pinned table (a view; do not mutate). ``step_index``: int or int tensor."""
        if isinstance(step_index, int):
            if not 0 <= step_index < self.table.shape[0]:
                raise IndexError(
                    f"step index {step_index} out of range for {self.table.shape[0]} entries"
                )
        return self.table[step_index]

    def to(self, device) -> "PinnedTimestepTable":
        out = object.__new__(PinnedTimestepTable)
        out.table = self.table.to(device)
        out.identity = self.identity
        out._index = self._index
        return out

    def verify(self) -> bool:
        return _table_sha256(self.table) == self.identity.sha256


def recompute_difference(table: torch.Tensor, recomputed: torch.Tensor) -> dict:
    """Bitwise comparison of a recomputed table with the pinned one."""
    if table.shape != recomputed.shape:
        raise ValueError("shape mismatch")
    a, b = table.cpu(), recomputed.cpu()
    neq = a.view(torch.int16) != b.view(torch.int16)
    diff = (a.float() - b.float()).abs()
    return {
        "bitwise_equal": bool(not neq.any()),
        "mismatch_elements": int(neq.sum()),
        "total_elements": int(neq.numel()),
        "max_abs_diff": float(diff.max()),
        "rows_mismatching": [int(i) for i in neq.any(dim=1).nonzero().flatten()],
    }


__all__ += ["recompute_difference"]
