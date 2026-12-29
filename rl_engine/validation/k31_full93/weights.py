# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Stage weights for the full 93-layer chain, read straight from the released shards (item 29).

Duck-types :class:`rl_engine.validation.k31_chain.weights.ChainWeights` so the item 27/28
:class:`~rl_engine.validation.k31_chain.chain.K31Chain` runs unchanged on top of it:

* ``layers`` has all 93 :class:`LayerWeights`; only the stage's own ``[lo, hi)`` range carries
  tensors, the others only their kind (KDA/DSA, dense/MoE) for the cache schedule;
* every MoE layer keeps **all 896 routed experts** (no subset, no expert mask): the packed MXFP4
  bytes of each projection are stacked on the device as ``[896, rows, cols]`` and an expert is
  dequantised to BF16 when the dispatch reaches it (the item-27 ``jit`` mode; the bytes are those
  of the checkpoint, ``E2M1 x 2^k`` is exact in BF16);
* stage 0 holds the full ``163840 x 7168`` embedding, the last stage the final norm, the output
  AttnRes and the LM head.

No tensor is synthesised or reshaped beyond what item 27 does (``A_log`` drops its 32 zero pad
heads after checking they are zero; AttnRes projections are flattened).
"""

from __future__ import annotations

import os
import time
from typing import Dict, List, Optional, Tuple

import torch

from rl_engine.validation.k31_chain.config import DIMS, layer_kind, layer_mlp_kind
from rl_engine.validation.k31_chain.weights import LayerWeights
from rl_engine.validation.k31_full93.checkpoint import (
    EMBED,
    LM_HEAD,
    NUM_LAYERS,
    TEXT_PREFIX,
    CheckpointError,
    CheckpointIndex,
    load_weight_map,
    shards_for_layers,
)

EXPERT_PROJ = ("w1", "w3", "w2")
EXPERT_SHAPE = {
    "w1": (DIMS.moe_inter, DIMS.routed_hidden),
    "w3": (DIMS.moe_inter, DIMS.routed_hidden),
    "w2": (DIMS.routed_hidden, DIMS.moe_inter),
}
HEAD_NAMES = (
    TEXT_PREFIX + "norm.weight",
    TEXT_PREFIX + "output_attn_res_norm.weight",
    TEXT_PREFIX + "output_attn_res_proj.weight",
    LM_HEAD,
)
#: E2M1 magnitudes (OCP MX v1.0), index = code & 0x7; sign bit 0x8
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_LUT: Dict[torch.device, torch.Tensor] = {}


def _byte_lut(device: torch.device) -> torch.Tensor:
    """``[256, 2]`` FP32: the two E2M1 values (low nibble first) of every packed byte."""
    lut = _LUT.get(device)
    if lut is None:
        vals = [(-1.0 if c & 8 else 1.0) * _E2M1[c & 7] for c in range(16)]
        v = torch.tensor(vals, dtype=torch.float32)
        b = torch.arange(256)
        lut = torch.stack((v[b & 0xF], v[b >> 4]), dim=-1).to(device)
        _LUT[device] = lut
    return lut


def dequant_mxfp4(packed: torch.Tensor, scale: torch.Tensor, shape) -> torch.Tensor:
    """BF16 weight of one MXFP4 matrix: ``E2M1 x 2^(scale - 127)`` per 32-element group.

    Same values as ``mx_dequantize`` + ``.to(bfloat16)`` (both are exact: every E2M1 value times
    a power of two in range is representable in BF16), without its per-call host-synchronising
    NaN-code check; :meth:`StageWeights._load_layer` rejects scale code 255 once per layer.
    """
    rows, cols = shape
    elems = _byte_lut(packed.device)[packed.long()].reshape(rows, cols // 32, 32)
    sc = torch.ldexp(
        torch.ones(scale.shape, dtype=torch.float32, device=packed.device),
        scale.to(torch.int32) - 127,
    )
    return (elems * sc.unsqueeze(-1)).reshape(rows, cols).to(torch.bfloat16)


class FullLayerWeights(LayerWeights):
    """:class:`LayerWeights` whose experts are dequantised with :func:`dequant_mxfp4`."""

    def expert(self, e: int) -> Dict[str, torch.Tensor]:
        return {w: dequant_mxfp4(*self.packed[e][w]) for w in EXPERT_PROJ}


def _packed_shape(w: str, part: str) -> Tuple[int, int]:
    rows, cols = EXPERT_SHAPE[w]
    return (rows, cols // 2) if part == "weight_packed" else (rows, cols // 32)


class _Reader:
    """One ``safe_open`` handle per shard; tensors are copied to the device on read."""

    def __init__(self, ckpt: str, device: str):
        self.ckpt, self.device = ckpt, device
        self._open: dict = {}
        self.bytes = 0

    def handle(self, shard: str):
        from safetensors import safe_open

        if shard not in self._open:
            self._open[shard] = safe_open(os.path.join(self.ckpt, shard), framework="pt")
        return self._open[shard]

    def get(self, shard: str, name: str, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        t = self.handle(shard).get_tensor(name)
        self.bytes += t.numel() * t.element_size()
        if out is not None:
            out.copy_(t, non_blocking=False)
            return out
        return t.to(self.device)

    def close(self):
        self._open.clear()


class StageWeights:
    """Weights of one pipeline stage (``[lo, hi)``) of the released 93-layer text decoder."""

    def __init__(
        self,
        ckpt: str,
        lo: int,
        hi: int,
        *,
        device: str = "cuda",
        index: Optional[CheckpointIndex] = None,
        end: int = NUM_LAYERS,
        log=None,
    ):
        """``end`` < 93 builds a truncated debug chain (layers ``[0, end)`` + head); every
        item-29 result uses the full ``end = 93``."""
        if not 0 <= lo < hi <= end <= NUM_LAYERS:
            raise ValueError(f"bad stage range [{lo}, {hi}) of [0, {end})")
        self.path, self.device = ckpt, device
        self.lo, self.hi, self.end = lo, hi, end
        self.first, self.last = lo == 0, hi == end
        self.num_layers = NUM_LAYERS
        self.experts_mode = "jit"
        self.index = index or CheckpointIndex(
            ckpt, shards=shards_for_layers(load_weight_map(ckpt), lo, hi, head=self.last)
        )
        self._r = _Reader(ckpt, device)
        t0 = time.time()
        self.layers: List[LayerWeights] = [
            FullLayerWeights(index=i, kind=layer_kind(i), mlp=layer_mlp_kind(i))
            for i in range(NUM_LAYERS)
        ]
        self.embed_window: Tuple[int, int] = (0, DIMS.vocab)
        self.embed_table: Optional[torch.Tensor] = None
        if self.first:
            self.embed_table = self._get(EMBED)
            if tuple(self.embed_table.shape) != (DIMS.vocab, DIMS.hidden):
                raise CheckpointError(f"embedding shape {tuple(self.embed_table.shape)}")
        if self.last:
            self.final_norm = self._get(HEAD_NAMES[0])
            self.out_res_norm = self._get(HEAD_NAMES[1])
            self.out_res_proj = self._get(HEAD_NAMES[2]).reshape(-1).contiguous()
            self.lm_head = self._get(HEAD_NAMES[3])
        for i in range(lo, hi):
            self._load_layer(i)
            if log is not None:
                log(f"[weights] layer {i} loaded ({self._r.bytes / 1e9:.1f} GB so far)")
        self._r.close()
        torch.cuda.synchronize()
        self.load_seconds = time.time() - t0
        self.loaded_bytes = self._r.bytes

    # ------------------------------------------------------------------ helpers
    def _get(self, name: str, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        ref = self.index.refs.get(name)
        if ref is None:
            raise CheckpointError(f"{name} not in the checkpoint index")
        t = self._r.get(ref.shard, name, out)
        return t if out is not None else t.contiguous()

    def _load_layer(self, i: int) -> None:
        lw = self.layers[i]
        p = f"{TEXT_PREFIX}layers.{i}."
        exp = f"{p}block_sparse_moe.experts."
        names = self.index.layer_names(i)
        expert_names = [n for n in names if n.startswith(exp)]
        for n in names:
            if not n.startswith(exp):
                lw.t[n[len(p) :]] = self._get(n)
        a_log = lw.t.get("self_attn.A_log")
        if a_log is not None:
            if a_log.numel() < DIMS.heads or bool((a_log[DIMS.heads :] != 0).any()):
                raise CheckpointError(f"layer {i}: A_log padding region is not zero")
            lw.t["self_attn.A_log"] = a_log[: DIMS.heads].contiguous()
        for k in ("mlp_res_proj.weight", "self_attention_res_proj.weight"):
            lw.t[k] = lw.t[k].reshape(-1).contiguous()
        if lw.mlp != "moe":
            if expert_names:
                raise CheckpointError(f"dense layer {i} has routed experts")
            return
        n_exp = len(expert_names) // (2 * len(EXPERT_PROJ))
        if n_exp != DIMS.experts or len(expert_names) != n_exp * 2 * len(EXPERT_PROJ):
            raise CheckpointError(f"layer {i}: {len(expert_names)} expert tensors, want 896 x 6")
        stacks: Dict[str, Dict[str, torch.Tensor]] = {}
        for w in EXPERT_PROJ:
            stacks[w] = {}
            for part in ("weight_packed", "weight_scale"):
                ref = self.index.refs[f"{exp}0.{w}.{part}"]
                if ref.dtype != "U8":
                    raise CheckpointError(f"{ref.name}: dtype {ref.dtype}, want U8 (MXFP4)")
                stacks[w][part] = torch.empty(
                    (DIMS.experts,) + ref.shape, dtype=torch.uint8, device=self.device
                )
                if ref.shape != _packed_shape(w, part):
                    raise CheckpointError(f"{ref.name}: shape {ref.shape}")
        for e in range(DIMS.experts):
            for w in EXPERT_PROJ:
                for part in ("weight_packed", "weight_scale"):
                    name = f"{exp}{e}.{w}.{part}"
                    ref = self.index.refs[name]
                    dst = stacks[w][part][e]
                    if ref.shape != tuple(dst.shape):
                        raise CheckpointError(f"{name}: shape {ref.shape} != {tuple(dst.shape)}")
                    self._get(name, out=dst)
        for w in EXPERT_PROJ:  # E8M0 code 255 is NaN: never a valid scale
            if bool((stacks[w]["weight_scale"] == 255).any()):
                raise CheckpointError(f"layer {i}: {w} has E8M0 NaN scale codes")
        for e in range(DIMS.experts):
            lw.packed[e] = {
                w: (stacks[w]["weight_packed"][e], stacks[w]["weight_scale"][e], EXPERT_SHAPE[w])
                for w in EXPERT_PROJ
            }
        lw.expert_ids = list(range(DIMS.experts))
        lw.expert_mask = torch.ones(DIMS.experts, dtype=torch.bool, device=self.device)

    # ------------------------------------------------------------------ ChainWeights API
    @property
    def expert_subsets(self) -> Dict[int, List[int]]:
        """Every MoE layer keeps all 896 experts (no restricted subset)."""
        return {i: list(range(DIMS.experts)) for i in range(self.lo, self.hi) if i >= 1}

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        if self.embed_table is None:
            raise RuntimeError("embedding lives on stage 0")
        if bool(((ids < 0) | (ids >= DIMS.vocab)).any()):
            raise ValueError("token id out of the vocabulary")
        return self.embed_table[ids.long()]

    def owned(self, layer: int) -> bool:
        return self.lo <= layer < self.hi

    def resident_bytes(self) -> int:
        seen, total = set(), 0
        tensors: List[torch.Tensor] = []
        for lw in self.layers[self.lo : self.hi]:
            tensors += list(lw.t.values())
            for ew in lw.packed.values():
                for packed, scale, _ in ew.values():
                    tensors += [packed, scale]
        for name in ("embed_table", "final_norm", "out_res_norm", "out_res_proj", "lm_head"):
            t = getattr(self, name, None)
            if isinstance(t, torch.Tensor):
                tensors.append(t)
        for t in tensors:
            st = t.untyped_storage()
            if st.data_ptr() in seen:
                continue
            seen.add(st.data_ptr())
            total += st.nbytes()
        return total
