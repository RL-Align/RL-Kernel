# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Strict, batch-invariant Kimi-K3.1 MoonViT-V2 vision path (RFC #924 item 58).

``k31-moonvit-strict-v1``: the bytes of every image's features are a function of that image and
the weights only. They do not depend on which other images share the pack, on their order or
count, or on the run. Each stage is row-local or image-local:

* patchify / pos-emb / 2D RoPE / merge pool: the new CUDA kernels of
  ``csrc/cuda/multimodal/k31_moonvit.cu`` (gathers and elementwise math, fixed temporal sum order);
* GEMMs: ``rl_engine.ops.gemm.det_gemm.det_gemm_linear`` (no split-K, fixed K order);
* RMSNorm: ``_C.rmsnorm_forward`` (one block per row, fixed block reduction);
* attention: ``_C.deterministic_attention_forward`` run once per image on that image's own
  contiguous ``[1, H, S, D]`` tensors (so a packed batch is a loop over images); long images are
  split into query chunks whose size depends on S only;
* GELU / residual adds: torch elementwise ops.

Every wrapper fails closed: a missing extension symbol, an unmet GEMM contract or an
inconsistent grid raises instead of falling back to another implementation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import torch
import torch.nn.functional as F

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.contracts.operators.k31_moonvit import (
    ATTENTION_QUERY_CHUNK,
    GEMM_K_ALIGN,
    GEMM_K_PAD,
    META_FIELDS,
    STRICT_MOONVIT_ID,
    VISION_RMS_EPS,
    StrictConfig,
)
from rl_engine.reference.multimodal.moonvit3d import (
    MoonViTConfig,
    PreparedImage,
    normalization_lut,
    rope2d_axis_tables,
    time_weight_table,
)

LayerHook = Callable[[str, torch.Tensor, Sequence[tuple[int, int]]], None]

_DEFAULT_VISION = MoonViTConfig()
_DEFAULT_STRICT = StrictConfig()

_REQUIRED_OPS = (
    "k31_moonvit_patchify",
    "k31_moonvit_pos_add",
    "k31_moonvit_rope2d",
    "k31_moonvit_merge_pool",
    "rmsnorm_forward",
    "deterministic_attention_forward",
)


def _require_extension() -> None:
    if not _EXT_AVAILABLE or _C is None:
        raise RuntimeError("k31 MoonViT strict path needs the rl_engine._C extension; no fallback")
    missing = [name for name in _REQUIRED_OPS if not hasattr(_C, name)]
    if missing:
        raise RuntimeError(f"rl_engine._C lacks {missing}; rebuild the extension, no fallback")


# ---------------------------------------------------------------------------------------------
# metadata
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PackMeta:
    """Host + device description of a pack of images (grids in ``(t, h, w)`` patch units)."""

    grids: tuple[tuple[int, int, int], ...]
    meta: torch.Tensor  # int64 [N, 8] on the device (see META_FIELDS)
    in_rows: int  # sum t*h*w
    soft_tokens: int  # sum (h/2)*(w/2)
    row_ranges: tuple[tuple[int, int], ...]  # [start, end) of each image in the packed rows
    soft_counts: tuple[int, ...]


def build_meta(
    grids: Sequence[Sequence[int]],
    device: torch.device,
    pix_bytes: Optional[Sequence[int]] = None,
    merge: tuple[int, int] = (2, 2),
) -> PackMeta:
    """Validate the grids and build the int64 meta table used by all four kernels."""
    if len(grids) == 0:
        raise ValueError("at least one image is required")
    rows, soft, tab, ranges, counts = 0, 0, [], [], []
    if pix_bytes is not None and len(pix_bytes) != len(grids):
        raise ValueError("pix_bytes must have one entry per image")
    patch_elems = _DEFAULT_VISION.patch_elems
    pix_off = 0
    norm: list[tuple[int, int, int]] = []
    for i, g in enumerate(grids):
        if len(g) != 3:
            raise ValueError(f"grid {g!r} must be (t, h, w)")
        t, h, w = (int(v) for v in g)
        if t < 1 or h < 1 or w < 1:
            raise ValueError(f"grid {(t, h, w)} must be positive")
        if h % merge[0] or w % merge[1]:
            raise ValueError(f"grid {(t, h, w)} is not divisible by the merge kernel {merge}")
        n = t * h * w
        nsoft = (h // merge[0]) * (w // merge[1])
        row = [0] * META_FIELDS
        row[0], row[1], row[2], row[3] = rows, t, h, w
        row[4] = pix_off
        row[5] = soft
        tab.append(row)
        ranges.append((rows, rows + n))
        counts.append(nsoft)
        norm.append((t, h, w))
        rows += n
        soft += nsoft
        expected = n * patch_elems
        if pix_bytes is not None and pix_bytes[i] != expected:
            raise ValueError(f"pix_bytes[{i}] must equal {expected}")
        pix_off += expected
    meta = torch.tensor(tab, dtype=torch.int64).to(device)
    return PackMeta(tuple(norm), meta, rows, soft, tuple(ranges), tuple(counts))


# ---------------------------------------------------------------------------------------------
# fail-closed kernel wrappers
# ---------------------------------------------------------------------------------------------


def _check(tensor: torch.Tensor, dtype: torch.dtype, ndim: int, name: str) -> None:
    if not tensor.is_cuda or tensor.dtype != dtype or tensor.dim() != ndim:
        raise ValueError(f"{name} must be a CUDA {dtype} {ndim}-D tensor, got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def k31_moonvit_patchify(pix: torch.Tensor, lut: torch.Tensor, pack: PackMeta) -> torch.Tensor:
    """uint8 pixels (concatenated ``[T,H,W,3]`` images) -> bf16 ``[rows, 588]`` patch rows."""
    _require_extension()
    _check(pix, torch.uint8, 1, "pix")
    _check(lut, torch.bfloat16, 2, "lut")
    expect = pack.in_rows * _DEFAULT_VISION.patch_elems
    if pix.numel() != expect:
        raise ValueError(f"pix has {pix.numel()} bytes, the grids need {expect}")
    return _C.k31_moonvit_patchify(pix, lut, pack.meta, pack.in_rows)


def k31_moonvit_pos_add(
    x: torch.Tensor,
    table: torch.Tensor,
    time_w: torch.Tensor,
    pack: PackMeta,
    align_corners: bool = False,
) -> torch.Tensor:
    _require_extension()
    _check(x, torch.bfloat16, 2, "x")
    _check(table, torch.bfloat16, 3, "table")
    _check(time_w, torch.bfloat16, 2, "time_w")
    if x.shape[0] != pack.in_rows:
        raise ValueError(f"x has {x.shape[0]} rows, the grids need {pack.in_rows}")
    if max(t for t, _, _ in pack.grids) > time_w.shape[0]:
        raise ValueError("a grid exceeds the temporal embedding table")
    return _C.k31_moonvit_pos_add(x, table, time_w, pack.meta, bool(align_corners))


def k31_moonvit_rope2d(
    qkv: torch.Tensor,
    tables: tuple[torch.Tensor, torch.Tensor],
    pack: PackMeta,
    heads: int,
    head_dim: int,
) -> torch.Tensor:
    """packed qkv [L, 3*H*D] -> per-image head-major blocks [3][H][S_i][D] (flat [L, 3HD])."""
    _require_extension()
    _check(qkv, torch.bfloat16, 2, "qkv")
    cos, sin = tables
    if qkv.shape[0] != pack.in_rows:
        raise ValueError(f"qkv has {qkv.shape[0]} rows, the grids need {pack.in_rows}")
    if head_dim != 128:
        raise ValueError("the strict attention core needs head_dim == 128")
    limit = cos.shape[0]
    if any(h > limit or w > limit for _, h, w in pack.grids):
        raise ValueError(f"a grid exceeds the {limit} rope table")
    return _C.k31_moonvit_rope2d(qkv, cos, sin, cos, sin, pack.meta, heads, head_dim)


def k31_moonvit_merge_pool(h: torch.Tensor, pack: PackMeta) -> torch.Tensor:
    _require_extension()
    _check(h, torch.bfloat16, 2, "h")
    if h.shape[0] != pack.in_rows:
        raise ValueError(f"h has {h.shape[0]} rows, the grids need {pack.in_rows}")
    return _C.k31_moonvit_merge_pool(h, pack.meta, pack.soft_tokens)


# ---------------------------------------------------------------------------------------------
# strict building blocks
# ---------------------------------------------------------------------------------------------


def strict_linear(x: torch.Tensor, weight: torch.Tensor, gemm: str = "strict") -> torch.Tensor:
    """``x @ weight.T`` through the strict deterministic GEMM (``gemm='cublas'`` is a control)."""
    if gemm == "cublas":
        return F.linear(x, weight)
    if gemm != "strict":
        raise ValueError(f"unknown gemm {gemm!r}")
    from rl_engine.ops.gemm.det_gemm import det_gemm_linear

    if x.shape[1] % GEMM_K_ALIGN:
        # Measured on the H20: cuBLASLt no-split-K picks an M-dependent kernel when K is not a
        # multiple of 8 (K=588 patch embed). Aligned K is M-invariant; zero-padding K adds exact
        # zero products, so callers pad (see ``pad_k``) instead of relying on the unaligned shape.
        raise ValueError(
            f"strict GEMM needs K % {GEMM_K_ALIGN} == 0 (got K={x.shape[1]}); use pad_k()"
        )
    return det_gemm_linear(x.contiguous(), weight)


def pad_k(x: torch.Tensor, multiple: int = GEMM_K_PAD) -> torch.Tensor:
    """Zero-pad the last dim to a multiple of ``multiple`` (exact: adds zero products)."""
    k = x.shape[-1]
    padded = -(-k // multiple) * multiple
    return x if padded == k else F.pad(x, (0, padded - k))


def strict_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    _require_extension()
    y, _ = _C.rmsnorm_forward(x.contiguous(), weight.contiguous(), float(eps))
    return y


def strict_attention_image(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    backend: str = "flash",
) -> None:
    """Full attention of one image. q/k/v: ``[1, H, S, 128]``; writes ``out[S, H*128]``.

    ``flash``: ``F.scaled_dot_product_attention`` with the backend pinned to FLASH_ATTENTION
    (raises if flash cannot run this shape / dtype: no silent fallback), no dropout, no split-KV
    selection that depends on anything but this image's own shape. ``deterministic``: the repo's
    ``_C.deterministic_attention_forward`` core (FP32 scores materialised), queries chunked by
    ``ATTENTION_QUERY_CHUNK`` when S is larger.
    """
    if backend == "flash":
        from torch.nn.attention import SDPBackend, sdpa_kernel

        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            o = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        out.view(q.shape[2], q.shape[1], q.shape[3]).copy_(o[0].transpose(0, 1))
        return
    if backend != "deterministic":
        raise ValueError(f"unknown attention backend {backend!r}")
    _require_extension()
    s = q.shape[2]
    scale = 1.0 / math.sqrt(q.shape[3])
    chunk = s if s <= ATTENTION_QUERY_CHUNK else ATTENTION_QUERY_CHUNK
    for s0 in range(0, s, chunk):
        s1 = min(s, s0 + chunk)
        qc = q if (s0 == 0 and s1 == s) else q[:, :, s0:s1].contiguous()
        o = _C.deterministic_attention_forward(qc, k, v, False, scale, None)[0]
        out[s0:s1].view(s1 - s0, q.shape[1], q.shape[3]).copy_(o[0].transpose(0, 1))


def _posadd_fp32_control(
    x: torch.Tensor, table: torch.Tensor, time_w: torch.Tensor, pack: PackMeta, cfg: MoonViTConfig
) -> torch.Tensor:
    """Negative control (c): interpolate in FP32 and add once, instead of the BF16 pos tensor."""
    from rl_engine.reference.multimodal.moonvit3d import pos_emb_tokens

    pos = pos_emb_tokens(table.float(), time_w.float(), pack.grids, cfg)
    return (x.float() + pos).to(torch.bfloat16)


def _merge_transposed_control(h: torch.Tensor, pack: PackMeta) -> torch.Tensor:
    """Negative control (d): the 2x2 blocks in (kx, ky) order instead of (ky, kx)."""
    outs = []
    c = h.shape[1]
    for (t, gh, gw), (r0, r1) in zip(pack.grids, pack.row_ranges, strict=True):
        seq = h[r0:r1].view(t, gh // 2, 2, gw // 2, 2, c)
        outs.append(seq.permute(0, 1, 3, 4, 2, 5).contiguous().mean(dim=0).reshape(-1, 4 * c))
    return torch.cat(outs)


# ---------------------------------------------------------------------------------------------
# the encoder
# ---------------------------------------------------------------------------------------------


class K31MoonViTStrict:
    """Strict MoonViT-V2 + patch-merger projector. Output: [num_soft_tokens, 7168] BF16."""

    contract_id = STRICT_MOONVIT_ID

    def __init__(
        self,
        weights: dict[str, torch.Tensor],
        cfg: MoonViTConfig = _DEFAULT_VISION,
        device: str | torch.device = "cuda",
    ) -> None:
        _require_extension()
        self.cfg = cfg
        self.device = torch.device(device)
        self.w = {k: v.to(self.device).contiguous() for k, v in weights.items()}
        p = "vision_tower."
        self.conv_w = self.w[p + "patch_embed.proj.weight"].view(cfg.hidden_size, cfg.patch_elems)
        self.conv_w_pad = pad_k(self.conv_w).contiguous()
        self.pos_table = self.w[p + "patch_embed.pos_emb.weight"]
        self.time_w = time_weight_table(cfg.hidden_size, cfg.pos_emb_time, torch.bfloat16).to(
            self.device
        )
        self.rope = rope2d_axis_tables(
            cfg.head_dim, cfg.rope_max_width, cfg.rope_theta, self.device
        )
        self.lut = normalization_lut(cfg.media).to(self.device)

    # -- stages ---------------------------------------------------------------------------

    def patch_embed(
        self, patches: torch.Tensor, pack: PackMeta, conf: StrictConfig
    ) -> torch.Tensor:
        if conf.gemm == "strict":
            x = strict_linear(pad_k(patches), self.conv_w_pad, conf.gemm)
        else:
            x = strict_linear(patches, self.conv_w, conf.gemm)
        if conf.posadd == "fp32":
            return _posadd_fp32_control(x, self.pos_table, self.time_w, pack, self.cfg)
        return k31_moonvit_pos_add(x, self.pos_table, self.time_w, pack, conf.align_corners)

    def layer(self, x: torch.Tensor, i: int, pack: PackMeta, conf: StrictConfig) -> torch.Tensor:
        cfg = self.cfg
        heads, hd = cfg.num_heads, cfg.head_dim
        b = f"vision_tower.encoder.blocks.{i}."
        g = conf.gemm
        h = strict_rmsnorm(x, self.w[b + "norm0.weight"], VISION_RMS_EPS)
        qkv = strict_linear(h, self.w[b + "wqkv.weight"], g)
        blk = k31_moonvit_rope2d(qkv, self.rope, pack, heads, hd).view(-1)
        attn = torch.empty((x.shape[0], heads * hd), device=x.device, dtype=torch.bfloat16)
        for r0, r1 in pack.row_ranges:
            s = r1 - r0
            img = blk[r0 * 3 * heads * hd : r1 * 3 * heads * hd].view(3, 1, heads, s, hd)
            strict_attention_image(img[0], img[1], img[2], attn[r0:r1], conf.attention)
        x = x + strict_linear(attn, self.w[b + "wo.weight"], g)
        h = strict_rmsnorm(x, self.w[b + "norm1.weight"], VISION_RMS_EPS)
        h = F.gelu(strict_linear(h, self.w[b + "mlp.fc0.weight"], g), approximate="tanh")
        return x + strict_linear(h, self.w[b + "mlp.fc1.weight"], g)

    def merge(self, hidden: torch.Tensor, pack: PackMeta, conf: StrictConfig) -> torch.Tensor:
        if conf.merge_order == "transposed":
            return _merge_transposed_control(hidden, pack)
        return k31_moonvit_merge_pool(hidden, pack)

    def project(self, merged: torch.Tensor, conf: StrictConfig) -> torch.Tensor:
        g = conf.gemm
        x = strict_linear(merged, self.w["mm_projector.proj.0.weight"], g)
        x = F.gelu(x)  # exact erf, as nn.GELU()
        x = strict_linear(x, self.w["mm_projector.proj.2.weight"], g)
        return strict_rmsnorm(x, self.w["mm_projector.post_norm.weight"], self.cfg.projector_ln_eps)

    # -- entry points ---------------------------------------------------------------------

    def encode_patches(
        self,
        patches: torch.Tensor,
        pack: PackMeta,
        conf: StrictConfig = _DEFAULT_STRICT,
        hook: Optional[LayerHook] = None,
    ) -> torch.Tensor:
        """bf16 patch rows ``[L, 588]`` -> projected soft tokens ``[N, 7168]``."""
        if patches.shape != (pack.in_rows, self.cfg.patch_elems) or patches.dtype != torch.bfloat16:
            raise ValueError("patches must be bf16 [sum(t*h*w), 588] matching the grids")
        x = self.patch_embed(patches, pack, conf)
        if hook:
            hook("patch_embed", x, pack.row_ranges)
        for i in range(self.cfg.num_layers):
            x = self.layer(x, i, pack, conf)
            if hook:
                hook(f"layer{i}", x, pack.row_ranges)
        x = strict_rmsnorm(x, self.w["vision_tower.encoder.final_layernorm.weight"], VISION_RMS_EPS)
        if hook:
            hook("final_norm", x, pack.row_ranges)
        merged = self.merge(x, pack, conf)
        feats = self.project(merged, conf)
        if hook:
            soft_ranges, o = [], 0
            for n in pack.soft_counts:
                soft_ranges.append((o, o + n))
                o += n
            hook("projector", feats, soft_ranges)
        return feats

    def pack_images(self, images: Sequence[PreparedImage]) -> tuple[torch.Tensor, PackMeta]:
        """Upload the processed uint8 images and patchify them on the GPU."""
        pack = build_meta(
            [im.grid_thw for im in images], self.device, [im.pixels.size for im in images]
        )
        import numpy as np

        buf = np.concatenate([im.pixels.reshape(-1) for im in images])
        pix = torch.from_numpy(buf).to(self.device)
        return k31_moonvit_patchify(pix, self.lut, pack), pack

    def encode_images(
        self,
        images: Sequence[PreparedImage],
        conf: StrictConfig = _DEFAULT_STRICT,
        hook: Optional[LayerHook] = None,
    ) -> tuple[torch.Tensor, list[int]]:
        patches, pack = self.pack_images(images)
        feats = self.encode_patches(patches, pack, conf, hook)
        return feats, list(pack.soft_counts)


__all__ = [
    "K31MoonViTStrict",
    "PackMeta",
    "build_meta",
    "k31_moonvit_merge_pool",
    "k31_moonvit_patchify",
    "k31_moonvit_pos_add",
    "k31_moonvit_rope2d",
    "strict_attention_image",
    "strict_linear",
    "strict_rmsnorm",
]
