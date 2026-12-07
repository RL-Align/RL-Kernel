# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Trainable LoRA state of the item-60 RL step: adapters, ordered gradients, AdamW, adapter sync.

* The frozen base is the real-tensor chain of item 27. Adapters are unmerged (#968,
  ``rl_engine.models.kimi_k31.lora``): ``y = BF16(y_base + scale * (BF16(x A^T) B^T))`` through the
  #968 CUDA kernels (``k31_grouped_expert_lora_down`` / ``_up_add``, one adapter = expert 0).
* The trainable tensors are FP32 masters; the BF16 copies the model sees are their single rounding
  (and are exactly what the adapter-only sync carries).
* Backward is written here (the #968 autograd function reduces over the whole packed batch, so its
  weight gradients depend on the pack): ``dX`` is row-local (strict det-GEMMs), the weight
  gradients ``dA, dB`` are produced PER SEQUENCE (own rows only, one strict BF16 -> FP32 GEMM
  each) and
  stored by canonical sequence index. :func:`ordered_tree_sum` then reduces them in a fixed tree
  over the canonical index, so the update does not depend on pack order, micro-batching or which
  data-parallel rank computed which sequence.
"""

from __future__ import annotations

import ast
import hashlib
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from rl_engine.models.kimi_k31.lora import grouped_expert_lora_down, grouped_expert_lora_up_add
from rl_engine.validation.k31_chain.chain import StrictOps
from rl_engine.validation.k31_chain.ops import det_linear

PROFILE = "k31-mmrl-lora-v1"

#: (layer index, weight key inside the layer's tensor dict)
Target = Tuple[int, str]

#: default adapter placement: strict-path projections of every layer family of the 4-layer chain.
DEFAULT_TARGETS: Tuple[Target, ...] = (
    (0, "self_attn.q_proj.weight"),
    (0, "self_attn.v_proj.weight"),
    (0, "self_attn.o_proj.weight"),
    (0, "mlp.down_proj.weight"),
    (1, "self_attn.q_proj.weight"),
    (1, "self_attn.o_proj.weight"),
    (1, "block_sparse_moe.shared_experts.down_proj.weight"),
    (2, "self_attn.v_proj.weight"),
    (2, "self_attn.o_proj.weight"),
    (3, "self_attn.q_b_proj.weight"),
    (3, "self_attn.o_proj.weight"),
)


def target_name(layer: int, key: str) -> str:
    return f"layers.{layer}.{key[: -len('.weight')]}"


# --------------------------------------------------------------------------- ordered reduction


def ordered_tree_sum(x: Tensor) -> Tensor:
    """Adjacent-pair binary tree over dim 0 (zero padded to a power of two), FP32 IEEE adds.

    The tree depends only on the canonical index, so any contiguous power-of-two block of the
    index range is a subtree: a rank that owns such a block returns exactly the subtree value and
    the final cross-rank add is the tree root.
    """
    n = x.shape[0]
    m = 1 << max(0, (n - 1).bit_length())
    if m != n:
        x = torch.cat([x, x.new_zeros((m - n,) + tuple(x.shape[1:]))], dim=0)
    while x.shape[0] > 1:
        x = x[0::2] + x[1::2]
    return x[0]


# --------------------------------------------------------------------------- adapters


@dataclass
class AdapterSet:
    """BF16 adapters as the model sees them (``a [r, in]``, ``b [out, r]``), one policy version."""

    version: int
    rank: int
    alpha: float
    a: Dict[str, Tensor]
    b: Dict[str, Tensor]

    @property
    def scale(self) -> float:
        return float(self.alpha) / self.rank

    def names(self) -> List[str]:
        return sorted(self.a)

    def clone(self) -> "AdapterSet":
        return AdapterSet(
            self.version, self.rank, self.alpha,
            {k: v.clone() for k, v in self.a.items()},
            {k: v.clone() for k, v in self.b.items()},
        )  # fmt: skip


def adapter_bytes(ad: AdapterSet) -> bytes:
    """Canonical byte image of the adapter set: sorted names, shapes, then raw BF16 bytes."""
    parts: List[bytes] = [struct.pack("<qqd", ad.version, ad.rank, ad.alpha)]
    for name in ad.names():
        for tag, t in (("A", ad.a[name]), ("B", ad.b[name])):
            head = f"{name}.{tag}|{tuple(t.shape)}|{t.dtype}".encode()
            parts.append(struct.pack("<I", len(head)) + head)
            parts.append(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return b"".join(parts)


def adapter_checksum(ad: AdapterSet) -> str:
    return hashlib.sha256(adapter_bytes(ad)).hexdigest()


def adapters_equal(a: AdapterSet, b: AdapterSet) -> bool:
    if a.names() != b.names() or a.version != b.version:
        return False
    for n in a.names():
        for x, y in ((a.a[n], b.a[n]), (a.b[n], b.b[n])):
            if x.shape != y.shape or not torch.equal(x.view(torch.int16), y.view(torch.int16)):
                return False
    return True


# --------------------------------------------------------------------------- gradient store


@dataclass
class GradStore:
    """Per-sequence weight gradients written by the LoRA backward (FP32, canonical sequence id)."""

    grads: Dict[str, Dict[int, Tuple[Tensor, Tensor]]] = field(default_factory=dict)
    #: rows of the CURRENT packed forward: list of (sequence id, start row, end row)
    rows: List[Tuple[int, int, int]] = field(default_factory=list)

    def set_segments(self, lengths: Sequence[int], reqs: Sequence[int]) -> None:
        self.rows, off = [], 0
        for n, r in zip(lengths, reqs):
            self.rows.append((int(r), off, off + int(n)))
            off += int(n)

    def put(self, name: str, seq: int, da: Tensor, db: Tensor) -> None:
        slot = self.grads.setdefault(name, {})
        if seq in slot:
            raise RuntimeError(f"gradient of {name} for sequence {seq} written twice")
        slot[seq] = (da, db)

    def clear(self) -> None:
        self.grads.clear()

    def merge(self, other: "GradStore") -> None:
        """Union of per-sequence gradients (data-parallel 'all-gather' in canonical order)."""
        for name, per in other.grads.items():
            for seq, (da, db) in per.items():
                self.put(name, seq, da, db)

    def reduce(self, names: Sequence[str], num_seq: int) -> Dict[str, Tuple[Tensor, Tensor]]:
        """Fixed-tree reduction over canonical sequence ids ``0..num_seq-1`` (missing = zeros)."""
        out = {}
        for name in names:
            per = self.grads.get(name, {})
            if not per:
                raise RuntimeError(f"no gradient recorded for {name}")
            ref_a, ref_b = next(iter(per.values()))
            da = torch.stack(
                [per[s][0] if s in per else torch.zeros_like(ref_a) for s in range(num_seq)]
            )
            db = torch.stack(
                [per[s][1] if s in per else torch.zeros_like(ref_b) for s in range(num_seq)]
            )
            out[name] = (ordered_tree_sum(da), ordered_tree_sum(db))
        return out


# --------------------------------------------------------------------------- the op


class _LoraLinear(torch.autograd.Function):
    """``y_base + LoRA`` with an own backward (dX row-local, dA/dB per sequence)."""

    @staticmethod
    def forward(ctx, y_base, x, a, b, scale, name, store):
        eids = torch.zeros(x.shape[0], dtype=torch.int32, device=x.device)
        h = grouped_expert_lora_down(x, a.unsqueeze(0), eids, allow_fallback=False)
        out = grouped_expert_lora_up_add(
            y_base.contiguous(), h, b.unsqueeze(0), eids, scale, allow_fallback=False
        )
        ctx.save_for_backward(x, h, a, b)
        ctx.scale, ctx.name, ctx.store = float(scale), name, store
        ctx.rows = list(store.rows) if store is not None else []
        return out

    @staticmethod
    def backward(ctx, dy):
        from rl_engine.ops.gemm.det_gemm import det_gemm_linear_input_gradient

        x, h, a, b = ctx.saved_tensors
        dy = dy.contiguous()
        scale = ctx.scale
        dys = dy * scale  # scale is a power of two: exact in BF16
        dh = det_gemm_linear_input_gradient(dys, b)  # [M, r] bf16: scale * dY B
        dx = det_gemm_linear_input_gradient(dh, a)  # [M, K] bf16
        if ctx.store is not None:
            for seq, r0, r1 in ctx.rows:
                dy_s = dys[r0:r1].contiguous()
                h_s = h[r0:r1].contiguous()
                dh_s = dh[r0:r1].contiguous()
                x_s = x[r0:r1].contiguous()
                db = torch.mm(dy_s.t(), h_s, out_dtype=torch.float32)  # [N, r]
                da = torch.mm(dh_s.t(), x_s, out_dtype=torch.float32)  # [r, K]
                ctx.store.put(ctx.name, seq, da, db)
        return dy, dx, None, None, None, None, None


class LoraOps(StrictOps):
    """Strict ops whose registered projections carry the adapters (matched by weight identity)."""

    name = "strict+lora"

    def __init__(
        self,
        adapters: Optional[AdapterSet],
        registry: Dict[int, str],
        store: Optional[GradStore] = None,
    ):
        self.adapters = adapters
        self.registry = registry
        self.store = store

    def linear(self, x: Tensor, w: Tensor) -> Tensor:
        y = det_linear(x, w)
        name = self.registry.get(id(w))
        if name is None or self.adapters is None:
            return y
        return _LoraLinear.apply(
            y, x.contiguous(), self.adapters.a[name], self.adapters.b[name],
            self.adapters.scale, name, self.store,
        )  # fmt: skip


def build_registry(layers, targets: Sequence[Target]) -> Dict[int, str]:
    reg = {}
    for li, key in targets:
        reg[id(layers[li].t[key])] = target_name(li, key)
    return reg


# --------------------------------------------------------------------------- trainable state


class LoraTrainState:
    """FP32 masters + AdamW; produces the BF16 adapter set of each policy version."""

    def __init__(
        self,
        layers,
        targets: Sequence[Target] = DEFAULT_TARGETS,
        rank: int = 16,
        alpha: float = 32.0,
        seed: int = 20261207,
        b_std: float = 0.02,
        lr: float = 5e-3,
        weight_decay: float = 0.01,
    ):
        scale = alpha / rank
        if scale <= 0 or (scale != 2.0 ** round(torch.log2(torch.tensor(scale)).item())):
            raise ValueError("alpha / rank must be a power of two (exact BF16 backward scaling)")
        self.targets = tuple(targets)
        self.rank, self.alpha = rank, alpha
        self.names = [target_name(li, k) for li, k in self.targets]
        self.registry = build_registry(layers, self.targets)
        dev = layers[0].t[self.targets[0][1]].device
        g = torch.Generator().manual_seed(seed)
        self.master: Dict[str, Tensor] = {}
        for (li, key), name in zip(self.targets, self.names):
            out_f, in_f = layers[li].t[key].shape
            a = torch.randn(rank, in_f, generator=g) / (in_f**0.5)
            b = torch.randn(out_f, rank, generator=g) * b_std
            self.master[name + ".A"] = a.to(dev).float().contiguous().requires_grad_(True)
            self.master[name + ".B"] = b.to(dev).float().contiguous().requires_grad_(True)
        self.opt = torch.optim.AdamW(
            list(self.master.values()), lr=lr, weight_decay=weight_decay, foreach=False
        )
        self.version = 0
        self.steps = 0

    def adapters(self) -> AdapterSet:
        return AdapterSet(
            self.version, self.rank, self.alpha,
            {n: self.master[n + ".A"].detach().to(torch.bfloat16).contiguous() for n in self.names},
            {n: self.master[n + ".B"].detach().to(torch.bfloat16).contiguous() for n in self.names},
        )  # fmt: skip

    def snapshot(self) -> dict:
        return {
            "master": {k: v.detach().clone() for k, v in self.master.items()},
            "opt": self.opt.state_dict(),
            "version": self.version,
            "steps": self.steps,
        }

    def reset(self, snap: dict) -> None:
        """Restore masters from ``snapshot()`` and start a fresh AdamW (snapshot taken at v0)."""
        for k, v in snap["master"].items():
            self.master[k].data.copy_(v)
        lr = self.opt.param_groups[0]["lr"]
        wd = self.opt.param_groups[0]["weight_decay"]
        self.opt = torch.optim.AdamW(
            list(self.master.values()), lr=lr, weight_decay=wd, foreach=False
        )
        self.version, self.steps = snap["version"], snap["steps"]

    def master_bytes(self) -> bytes:
        parts = []
        for k in sorted(self.master):
            parts.append(
                self.master[k].detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
            )
        return b"".join(parts)

    def master_digest(self) -> str:
        return hashlib.sha256(self.master_bytes()).hexdigest()

    def step(self, reduced: Dict[str, Tuple[Tensor, Tensor]]) -> dict:
        """One AdamW step from the tree-reduced FP32 gradients; version v -> v + 1."""
        before = {k: v.detach().clone() for k, v in self.master.items()}
        sq = torch.zeros((), dtype=torch.float32, device=next(iter(self.master.values())).device)
        for n in self.names:
            da, db = reduced[n]
            self.master[n + ".A"].grad = da.contiguous()
            self.master[n + ".B"].grad = db.contiguous()
            sq = sq + (da * da).sum() + (db * db).sum()
        self.opt.step()
        for p in self.master.values():
            p.grad = None
        self.version += 1
        self.steps += 1
        delta = torch.zeros((), dtype=torch.float32, device=sq.device)
        norm = torch.zeros((), dtype=torch.float32, device=sq.device)
        for k, v in self.master.items():
            d = v.detach() - before[k]
            delta = delta + (d * d).sum()
            norm = norm + (before[k] * before[k]).sum()
        return {
            "grad_norm": float(sq.sqrt()),
            "adapter_delta_l2": float(delta.sqrt()),
            "adapter_l2_before": float(norm.sqrt()),
            "adapter_delta_rel": float(delta.sqrt() / norm.sqrt()),
        }


# --------------------------------------------------------------------------- adapter-only sync


def sync_adapters(ad: AdapterSet, device) -> Tuple[AdapterSet, str, int]:
    """Trainer -> rollout: serialise the adapter-only payload (no base weights), checksum it, and
    rebuild an independent adapter set on the rollout side.
    Returns ``(rollout_set, sha256, nbytes)``.
    """
    payload = adapter_bytes(ad)
    digest = hashlib.sha256(payload).hexdigest()
    # rollout side: parse the byte image back into fresh tensors
    off = 0
    version, rank, alpha = struct.unpack_from("<qqd", payload, off)
    off += struct.calcsize("<qqd")
    a, b = {}, {}
    for name in ad.names():
        for tag, store in (("A", a), ("B", b)):
            (hl,) = struct.unpack_from("<I", payload, off)
            off += 4
            head = payload[off : off + hl].decode()
            off += hl
            shape = ast.literal_eval(head.split("|")[1])
            n = 2
            for d in shape:
                n *= d
            buf = torch.frombuffer(bytearray(payload[off : off + n]), dtype=torch.bfloat16)
            off += n
            store[name] = buf.view(*shape).to(device).contiguous()
            assert head.startswith(f"{name}.{tag}|")
    if off != len(payload):
        raise RuntimeError("adapter payload has unconsumed bytes")
    out = AdapterSet(version, rank, alpha, a, b)
    if hashlib.sha256(adapter_bytes(out)).hexdigest() != digest:
        raise RuntimeError("adapter sync checksum mismatch")
    return out, digest, len(payload)
