# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Torch reference of the Kimi-K3.1 MoonViT-V2 vision path (RFC #924 item 58).

Everything here is a re-expression of the public Moonshot reference code, read as data and
never imported or executed:

* ``moonshotai/Kimi-K3`` ``modeling_kimi_k3.py`` (the K3.1-Pro repo ships no modeling file; its
  ``vision_config`` and the 168 vision / projector weight keys are identical, see
  ``docs/contracts/moonvit_vision_trace.md``). Line numbers below refer to that file.
* ``moonshotai/Kimi-K3.1-Pro`` ``kimi_k3_vision_processing.py`` / ``media_utils.py`` /
  ``preprocessor_config.json`` (the processor).

The functions follow the HF op order and dtypes literally (BF16 module weights, BF16 activations,
FP32 only where the HF code casts) so this file is the *HF-transcription reference* of the
strict path in ``rl_engine.ops.multimodal.moonvit3d``; the two are different numeric contracts
and their drift is measured, not assumed zero.

Documented ambiguities (HF behaviour that depends on the runtime, with the choice made here):

1. ``get_rope_shape`` (l.162-169) is ``torch.compile(dynamic=True)``; the reference runs the same
   ``F.interpolate(mode="bilinear")`` eagerly in BF16.
2. ``nn.RMSNorm(hidden_dim)`` (l.490-491, 591) is built without ``eps``: PyTorch then uses
   an epsilon decided by ATen: the documentation says ``finfo(x.dtype).eps`` (2**-7 for BF16) but
   PyTorch 2.8 measurably runs the FP32 opmath epsilon 2**-23 (tests pin this). The projector's
   ``post_norm`` (l.795) is given ``eps=projector_ln_eps`` = 1e-5. Both are reproduced.
3. The vision attention (l.83-93) is ``flash_attn_varlen_func`` (not installed on every box); the
   reference uses ``F.scaled_dot_product_attention`` per image, which is the same math
   (BF16 q/k/v, FP32 softmax) with a different summation order.
4. ``nn.GELU()`` in the projector (l.792) is the exact erf GELU while the vision MLP uses
   ``PytorchGELUTanh`` (l.686). ``projector_hidden_act='gelu'`` is not consulted by the code.
5. The model casts the processor's FP32 ``pixel_values`` to the conv weight dtype (l.1107-1108)
   *after* the processor normalised in FP32: ``bf16(float32(...))`` (two roundings).
6. The processor can only produce images (t == 1; ``get_resize_config`` raises for any other
   type). The encoder code supports t > 1 (time weight + temporal mean) and is transcribed too.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------------------------
# Configuration (preprocessor_config.json media_proc_cfg + config.json vision_config)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class MediaProcConfig:
    """``preprocessor_config.json`` ``media_proc_cfg`` of Kimi-K3.1-Pro."""

    in_patch_limit: int = 65536
    patch_size: int = 14
    image_mean: tuple[float, ...] = (0.5, 0.5, 0.5)
    image_std: tuple[float, ...] = (0.5, 0.5, 0.5)
    merge_kernel_size: int = 2
    fixed_output_tokens: Optional[int] = None
    patch_limit_on_one_side: int = 512
    transparent_bg_pattern: str = "chessboard"
    chessboard_square_size: int = 8
    chessboard_square_on_top_left: bool = True
    chessboard_white_value: int = 255
    chessboard_gray_value: int = 180
    transparent_bg_fill_stage: str = "after_resize"


@dataclass(frozen=True)
class MoonViTConfig:
    """``config.json`` ``vision_config`` of Kimi-K3.1-Pro (identical to Kimi-K3)."""

    hidden_size: int = 1024
    num_layers: int = 27
    num_heads: int = 12
    qkv_hidden_size: int = 1536
    intermediate_size: int = 4096
    patch_size: int = 14
    in_channels: int = 3
    pos_emb_height: int = 64
    pos_emb_width: int = 64
    pos_emb_time: int = 4
    pos_emb_interpolation_mode: str = "bilinear"
    merge_kernel_size: tuple[int, int] = (2, 2)
    merge_type: str = "sd2_tpool"
    norm_type: str = "rmsnorm"
    attn_bias: bool = False
    linear_bias: bool = False
    patch_embed_proj_bias: bool = False
    text_hidden_size: int = 7168
    projector_ln_eps: float = 1e-5
    rope_max_height: int = (
        512  # MoonViT3dEncoder.__init__ hard-codes Rope2DPosEmbRepeated(.., 512, 512)
    )
    rope_max_width: int = 512
    rope_theta: float = 10000.0
    media: MediaProcConfig = field(default_factory=MediaProcConfig)

    @property
    def head_dim(self) -> int:
        return self.qkv_hidden_size // self.num_heads

    @property
    def patch_elems(self) -> int:
        return self.in_channels * self.patch_size * self.patch_size

    @property
    def merged_dim(self) -> int:
        return self.hidden_size * self.merge_kernel_size[0] * self.merge_kernel_size[1]

    @classmethod
    def from_model_config(cls, path: str) -> "MoonViTConfig":
        """Read ``vision_config`` from a checkpoint ``config.json`` and fail closed on drift."""
        with open(path, "r", encoding="utf-8") as fh:
            vc = json.load(fh)["vision_config"]
        cfg = cls(
            hidden_size=vc["vt_hidden_size"],
            num_layers=vc["vt_num_hidden_layers"],
            num_heads=vc["vt_num_attention_heads"],
            qkv_hidden_size=vc["qkv_hidden_size"],
            intermediate_size=vc["vt_intermediate_size"],
            patch_size=vc["patch_size"],
            pos_emb_height=vc["init_pos_emb_height"],
            pos_emb_width=vc["init_pos_emb_width"],
            pos_emb_time=vc["init_pos_emb_time"],
            pos_emb_interpolation_mode=vc["pos_emb_interpolation_mode"],
            merge_kernel_size=tuple(vc["merge_kernel_size"]),
            merge_type=vc["merge_type"],
            norm_type=vc["norm_type"],
            attn_bias=vc["attn_bias"],
            linear_bias=vc["linear_bias"],
            patch_embed_proj_bias=vc["patch_embed_proj_bias"],
            text_hidden_size=vc["text_hidden_size"],
            projector_ln_eps=vc["projector_ln_eps"],
        )
        expect = {
            "mm_hidden_size": cfg.hidden_size,
            "mm_projector_type": "patchmergerv2",
            "mlp_type": "mlp2",
            "pos_emb_type": "divided_fixed",
            "activation_func": "gelu_pytorch_tanh",
            "projector_hidden_act": "gelu",
        }
        for key, value in expect.items():
            if vc.get(key) != value:
                raise ValueError(f"vision_config[{key!r}]={vc.get(key)!r}, expected {value!r}")
        if cfg != cls():
            raise ValueError("vision_config differs from the transcribed K3.1 defaults")
        return cfg


# ---------------------------------------------------------------------------------------------
# Processor (kimi_k3_vision_processing.py + media_utils.py, images only)
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ResizeConfig:
    num_tokens: int
    new_width: int
    new_height: int
    pad_width: int
    pad_height: int


def navit_resize_config(width: int, height: int, media: MediaProcConfig) -> ResizeConfig:
    """media_utils.navit_resize_image (l.109-157): patch limits, resize, pad to 2*14."""
    patch = media.patch_size
    merge = media.merge_kernel_size
    s1 = math.sqrt(media.in_patch_limit / (max(1.0, width // patch) * max(1.0, height // patch)))
    s2 = media.patch_limit_on_one_side * patch / width
    s3 = media.patch_limit_on_one_side * patch / height
    scale = min(1.0, s1, s2, s3)
    new_w, new_h = max(1, int(width * scale)), max(1, int(height * scale))
    new_w = min(new_w, media.patch_limit_on_one_side * patch)
    new_h = min(new_h, media.patch_limit_on_one_side * patch)
    factor = merge * patch
    pad_height = (factor - new_h % factor) % factor
    pad_width = (factor - new_w % factor) % factor
    if media.fixed_output_tokens is not None:
        num_tokens = media.fixed_output_tokens
    else:
        token_height = (new_h + pad_height) // factor
        token_width = (new_w + pad_width) // factor
        if (
            token_height * merge > media.patch_limit_on_one_side
            or token_width * merge > media.patch_limit_on_one_side
        ):
            raise AssertionError("token grid exceeds patch_limit_on_one_side")
        num_tokens = token_height * token_width
    return ResizeConfig(num_tokens, new_w, new_h, pad_width, pad_height)


def _chessboard_background(h: int, w: int, media: MediaProcConfig) -> np.ndarray:
    bg = np.ones((h, w, 3), dtype=np.uint8) * media.chessboard_white_value
    sq = media.chessboard_square_size
    start = 1 if media.chessboard_square_on_top_left else 0
    for y in range(0, h, sq):
        for x in range(0, w, sq):
            if (y // sq + x // sq) % 2 == start:
                bg[y : y + sq, x : x + sq] = media.chessboard_gray_value
    return bg


def fill_transparent_bg(image, media: MediaProcConfig):
    """media_utils.fill_transparent_bg_with (l.59-106) with the K3.1 chessboard config."""
    if image.mode == "RGB":
        return image
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    if not has_alpha:
        return image.convert("RGB")
    from PIL import Image

    img = np.array(image.convert("RGBA"))
    h, w = img.shape[:2]
    pattern = media.transparent_bg_pattern
    if pattern == "white":
        bg = np.full((h, w, 3), 255, dtype=np.uint8)
    elif pattern == "black":
        bg = np.zeros((h, w, 3), dtype=np.uint8)
    elif pattern == "gray":
        bg = np.full((h, w, 3), 128, dtype=np.uint8)
    elif pattern == "chessboard":
        bg = _chessboard_background(h, w, media)
    else:
        raise ValueError(f"Invalid background pattern: {pattern}")
    alpha = img[:, :, 3]
    rgb = img[:, :, :3]
    a = np.stack([alpha.astype(np.float32) / 255.0] * 3, axis=2)
    result = (a * rgb + (1 - a) * bg).astype(np.uint8)
    return Image.fromarray(result)


@dataclass(frozen=True)
class PreparedImage:
    """One image after resize + pad: what ``preprocess`` holds before normalisation."""

    pixels: np.ndarray  # uint8 [T, H, W, 3], zero padded on the right / bottom
    grid_thw: tuple[int, int, int]
    resize: ResizeConfig
    source_size: tuple[int, int]  # (width, height) as seen by the placeholder prompt

    @property
    def num_soft_tokens(self) -> int:
        t, h, w = self.grid_thw
        return (h // 2) * (w // 2)


def prepare_image(image, media: MediaProcConfig = MediaProcConfig()) -> PreparedImage:
    """Resize (PIL bicubic) + transparent-background fill + zero pad, as ``preprocess`` does.

    ``image`` is a PIL image or an ``np.uint8`` array ``[H, W, 3]`` (RGB).
    """
    from PIL import Image

    if isinstance(image, np.ndarray):
        image = Image.fromarray(image)
    source_size = image.size
    if media.transparent_bg_fill_stage == "before_resize":
        image = fill_transparent_bg(image, media)
    else:
        # ``ensure_media_type`` keeps the raw image; the width/height used for the prompt and the
        # resize config are the raw image's.
        pass
    w, h = image.size
    rc = navit_resize_config(w, h, media)
    resized = image.resize((rc.new_width, rc.new_height), resample=Image.Resampling.BICUBIC)
    if media.transparent_bg_fill_stage == "after_resize":
        resized = fill_transparent_bg(resized, media)
    arr = np.asarray(resized)
    arr = np.pad(
        arr,
        ((0, rc.pad_height), (0, rc.pad_width), (0, 0)),
        mode="constant",
        constant_values=0,
    )
    patch = media.patch_size
    if arr.shape[0] % patch or arr.shape[1] % patch:
        raise AssertionError("padded image is not a multiple of the patch size")
    grid = (1, arr.shape[0] // patch, arr.shape[1] // patch)
    return PreparedImage(np.ascontiguousarray(arr[None]), grid, rc, source_size)


def normalize_reference(x: np.ndarray, mean: np.ndarray, std_inv: np.ndarray) -> np.ndarray:
    """media_utils.normalize (l.340-357): float64 divide, float32 store, in-place float64 ops."""
    x = (x / 255.0).astype(np.float32)
    x -= mean
    x *= std_inv
    return x


def patchify_reference(pixels: np.ndarray, patch: int) -> tuple[np.ndarray, np.ndarray]:
    """media_utils.navit_patchify (l.315-337): [T,H,W,3] -> [T*gh*gw, 3, patch, patch]."""
    t, h, w, c = pixels.shape
    if c != 3:
        raise AssertionError("pixel_values must have 3 channels")
    p = pixels.reshape(t, h // patch, patch, w // patch, patch, c)
    p = p.transpose(0, 1, 3, 5, 2, 4).reshape(-1, c, patch, patch)
    return p, np.array([t, h // patch, w // patch])


def processor_pixel_values(
    prepared: Sequence[PreparedImage], media: MediaProcConfig = MediaProcConfig()
) -> tuple[torch.Tensor, torch.Tensor]:
    """``KimiK3VisionProcessor.preprocess`` tail: FP32 ``pixel_values`` and int64 ``grid_thws``."""
    std_inv = 1.0 / np.array(media.image_std)
    mean = np.array(media.image_mean)
    values, grids = [], []
    for item in prepared:
        pixels = normalize_reference(item.pixels, mean, std_inv)
        patches, grid = patchify_reference(pixels, media.patch_size)
        values.append(torch.from_numpy(patches))
        grids.append(torch.from_numpy(grid).to(torch.int64).unsqueeze(0))
    return torch.cat(values), torch.cat(grids)


def normalization_lut(media: MediaProcConfig = MediaProcConfig()) -> torch.Tensor:
    """BF16 ``[3, 256]`` table: ``bf16(normalize(u))`` per channel, same numpy chain as above.

    The columns are produced with the processor's own arithmetic on a ``[256, 3]`` array so
    that per-channel mean / std broadcast exactly as in ``preprocess``.
    """
    std_inv = 1.0 / np.array(media.image_std)
    mean = np.array(media.image_mean)
    ramp = np.broadcast_to(np.arange(256, dtype=np.uint8)[:, None], (256, 3)).copy()
    norm = normalize_reference(ramp, mean, std_inv)  # [256, 3] float32
    return torch.from_numpy(np.ascontiguousarray(norm.T)).to(torch.bfloat16).contiguous()


# ---------------------------------------------------------------------------------------------
# Weights
# ---------------------------------------------------------------------------------------------

VISION_PREFIXES = ("vision_tower.", "mm_projector.")


def expected_weight_shapes(cfg: MoonViTConfig) -> dict[str, tuple[int, ...]]:
    d, q, m = cfg.hidden_size, cfg.qkv_hidden_size, cfg.intermediate_size
    shapes: dict[str, tuple[int, ...]] = {
        "vision_tower.patch_embed.proj.weight": (
            d,
            cfg.in_channels,
            cfg.patch_size,
            cfg.patch_size,
        ),
        "vision_tower.patch_embed.pos_emb.weight": (cfg.pos_emb_height, cfg.pos_emb_width, d),
        "vision_tower.encoder.final_layernorm.weight": (d,),
        "mm_projector.proj.0.weight": (cfg.merged_dim, cfg.merged_dim),
        "mm_projector.proj.2.weight": (cfg.text_hidden_size, cfg.merged_dim),
        "mm_projector.post_norm.weight": (cfg.text_hidden_size,),
    }
    for i in range(cfg.num_layers):
        p = f"vision_tower.encoder.blocks.{i}."
        shapes[p + "norm0.weight"] = (d,)
        shapes[p + "norm1.weight"] = (d,)
        shapes[p + "wqkv.weight"] = (3 * q, d)
        shapes[p + "wo.weight"] = (d, q)
        shapes[p + "mlp.fc0.weight"] = (m, d)
        shapes[p + "mlp.fc1.weight"] = (d, m)
    return shapes


def load_vision_weights(
    weights_dir: str,
    cfg: MoonViTConfig = MoonViTConfig(),
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Load the 168 vision-tower / projector tensors of a K3.1 checkpoint (BF16, HF key names)."""
    from safetensors import safe_open

    with open(
        os.path.join(weights_dir, "model.safetensors.index.json"), "r", encoding="utf-8"
    ) as fh:
        weight_map = json.load(fh)["weight_map"]
    wanted = {k: v for k, v in weight_map.items() if k.startswith(VISION_PREFIXES)}
    shapes = expected_weight_shapes(cfg)
    if set(wanted) != set(shapes):
        missing = sorted(set(shapes) - set(wanted))[:3]
        extra = sorted(set(wanted) - set(shapes))[:3]
        raise ValueError(
            f"vision weight keys differ from the config: missing={missing} extra={extra}"
        )
    out: dict[str, torch.Tensor] = {}
    by_file: dict[str, list[str]] = {}
    for key, fname in wanted.items():
        by_file.setdefault(fname, []).append(key)
    for fname, keys in sorted(by_file.items()):
        with safe_open(os.path.join(weights_dir, fname), framework="pt", device=str(device)) as fh:
            for key in sorted(keys):
                tensor = fh.get_tensor(key)
                if tuple(tensor.shape) != shapes[key] or tensor.dtype != torch.bfloat16:
                    raise ValueError(
                        f"{key}: got {tuple(tensor.shape)} {tensor.dtype}, "
                        f"expected {shapes[key]} bfloat16"
                    )
                out[key] = tensor
    return out


# ---------------------------------------------------------------------------------------------
# Position embeddings and RoPE tables
# ---------------------------------------------------------------------------------------------


def time_weight_table(
    dim: int, num_frames: int, dtype: torch.dtype = torch.bfloat16
) -> torch.Tensor:
    """``get_1d_sincos_pos_embed`` (l.196-232) as a ``[num_frames, dim]`` table in ``dtype``.

    NumPy float32 chain exactly as in the HF code; the model's ``.to(bfloat16)`` then casts the
    (non-persistent) buffer, which is the final ``dtype`` cast here.
    """
    omega = np.arange(dim // 2, dtype=np.float32)
    omega /= dim / 2.0
    omega = 1.0 / 10000**omega
    pos = np.arange(num_frames, dtype=np.float32).reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    emb = np.concatenate([np.sin(out), np.cos(out)], axis=1)
    return torch.from_numpy(emb).float().to(dtype)


def interpolate_pos_emb(
    table: torch.Tensor,
    h: int,
    w: int,
    mode: str = "bilinear",
    align_corners: Optional[bool] = None,
) -> torch.Tensor:
    """``get_rope_shape`` (l.164-169): [Hp, Wp, C] -> [h*w, C] via ``F.interpolate`` (eager)."""
    if (h, w) == tuple(table.shape[:-1]):
        return table.flatten(end_dim=1)
    kwargs = {} if align_corners is None else {"align_corners": align_corners}
    return (
        F.interpolate(table.permute((2, 0, 1)).unsqueeze(0), size=(h, w), mode=mode, **kwargs)
        .squeeze(0)
        .permute((1, 2, 0))
        .flatten(end_dim=1)
    )


def pos_emb_tokens(
    table: torch.Tensor,
    time_w: torch.Tensor,
    grid_thws: Sequence[Sequence[int]],
    cfg: MoonViTConfig,
) -> torch.Tensor:
    """``Learnable2DInterpPosEmbDivided_fixed.forward`` (l.~255-283) positional rows."""
    rows = []
    for t, h, w in grid_thws:
        if t > cfg.pos_emb_time:
            raise ValueError(f"t:{t} > num_frames:{cfg.pos_emb_time}")
        emb2d = interpolate_pos_emb(table, h, w, cfg.pos_emb_interpolation_mode)
        if t == 1:
            emb3d = emb2d
        else:
            emb3d = emb2d.unsqueeze(0).repeat(t, 1, 1) + time_w[0:t].unsqueeze(1)
        rows.append(emb3d.reshape(-1, emb3d.shape[-1]))
    return torch.cat(rows)


def rope2d_axis_tables(
    head_dim: int, max_len: int, theta: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rope2DPosEmbRepeated._precompute_freqs_cis (l.~350-380): per-axis (cos, sin) tables.

    The HF table for (y, x) is ``polar(1, y * f)`` / ``polar(1, x * f)`` with the same ``f``; the
    x and y axes therefore share one table, and ``torch.polar`` is called exactly as in HF.
    """
    pos = torch.arange(0, max_len).float().to(device)
    dim_range = torch.arange(0, head_dim, 4)[: head_dim // 4].float().to(device)
    freqs = 1.0 / (theta ** (dim_range / head_dim))
    angle = torch.outer(pos, freqs).float()
    cis = torch.polar(torch.ones_like(angle), angle)
    return cis.real.contiguous(), cis.imag.contiguous()


def rope2d_freqs_cis(
    grid_thws: Sequence[Sequence[int]], cfg: MoonViTConfig, device: torch.device
) -> torch.Tensor:
    """``get_freqs_cis`` (l.~385-410): complex64 [sum(t*h*w), head_dim/2], pairs (x_i, y_i)."""
    cos, sin = rope2d_axis_tables(cfg.head_dim, cfg.rope_max_width, cfg.rope_theta, device)
    cis = torch.complex(cos, sin)  # [max, hd/4]
    out = []
    for t, h, w in grid_thws:
        if not (1 <= h <= cfg.rope_max_height and 1 <= w <= cfg.rope_max_width):
            raise ValueError(f"grid {(t, h, w)} exceeds the {cfg.rope_max_height} rope table")
        x_cis = cis[:w].unsqueeze(0).expand(h, w, -1)
        y_cis = cis[:h].unsqueeze(1).expand(h, w, -1)
        f = torch.stack([x_cis, y_cis], dim=-1).reshape(h, w, -1)  # [h, w, hd/2]
        out.append(f.reshape(-1, cfg.head_dim // 2).repeat(t, 1))
    return torch.cat(out, dim=0)


def apply_rope_complex(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``apply_rope`` (l.172-193): FP32 complex multiply, cast back to the input dtype."""
    fc = freqs_cis.unsqueeze(-2)
    xq_ = torch.view_as_complex(xq.float().view(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().view(*xq.shape[:-1], -1, 2))
    xq_out = torch.view_as_real(xq_ * fc).flatten(-2)
    xk_out = torch.view_as_real(xk_ * fc).flatten(-2)
    return xq_out.type_as(xq), xk_out.type_as(xk)


# ---------------------------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------------------------


def rms_norm_hf(x: torch.Tensor, weight: torch.Tensor, eps: Optional[float]) -> torch.Tensor:
    """``nn.RMSNorm``: ``eps=None`` means whatever ATen picks, 2**-23 on torch 2.8 (ambiguity 2)."""
    return F.rms_norm(x, (x.shape[-1],), weight, eps)


def split_rows(x: torch.Tensor, grid_thws: Sequence[Sequence[int]]) -> list[torch.Tensor]:
    out, pos = [], 0
    for t, h, w in grid_thws:
        n = t * h * w
        out.append(x[pos : pos + n])
        pos += n
    return out


def sdpa_varlen(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, grid_thws: Sequence[Sequence[int]]
) -> torch.Tensor:
    """Per-image full (non-causal) attention over packed [L, H, D]; returns [L, H*D]."""
    outs = []
    for qi, ki, vi in zip(
        split_rows(q, grid_thws), split_rows(k, grid_thws), split_rows(v, grid_thws)
    ):
        o = F.scaled_dot_product_attention(
            qi.transpose(0, 1).unsqueeze(0),
            ki.transpose(0, 1).unsqueeze(0),
            vi.transpose(0, 1).unsqueeze(0),
        )
        outs.append(o.squeeze(0).transpose(0, 1).reshape(qi.shape[0], -1))
    return torch.cat(outs)


def eager_attention_varlen(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, grid_thws: Sequence[Sequence[int]]
) -> torch.Tensor:
    """``eager_attention`` (l.102-133): dense mask over the packed sequence, BF16 matmuls."""
    seq = q.shape[0]
    mask = torch.zeros([1, seq, seq], device=q.device, dtype=torch.bool)
    pos = 0
    for t, h, w in grid_thws:
        n = t * h * w
        mask[..., pos : pos + n, pos : pos + n] = True
        pos += n
    qt, kt, vt = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
    weight = qt @ kt.transpose(-2, -1) / math.sqrt(qt.shape[-1])
    weight = weight.masked_fill(~mask, torch.finfo(weight.dtype).min)
    weight = torch.softmax(weight, dim=-1, dtype=torch.float32).to(qt.dtype)
    return (weight @ vt).transpose(0, 1).reshape(seq, -1)


LayerHook = Callable[[str, torch.Tensor], None]


def encoder_reference(
    weights: dict[str, torch.Tensor],
    cfg: MoonViTConfig,
    pixel_values: torch.Tensor,
    grid_thws: Sequence[Sequence[int]],
    *,
    attention: str = "sdpa",
    hook: Optional[LayerHook] = None,
) -> torch.Tensor:
    """``MoonViT3dPretrainedModel`` up to the final norm: packed [L, 1024] hidden states.

    ``pixel_values``: [L, 3, 14, 14] (any float dtype; cast to the conv weight dtype, l.1107).
    """
    p = "vision_tower."
    device = pixel_values.device
    heads, hd = cfg.num_heads, cfg.head_dim
    x = pixel_values.to(weights[p + "patch_embed.proj.weight"].dtype)
    x = F.conv2d(x, weights[p + "patch_embed.proj.weight"], None, stride=cfg.patch_size)
    x = x.view(x.size(0), -1)
    table = weights[p + "patch_embed.pos_emb.weight"]
    tw = time_weight_table(cfg.hidden_size, cfg.pos_emb_time, table.dtype).to(device)
    x = x + pos_emb_tokens(table, tw, grid_thws, cfg)
    if hook:
        hook("patch_embed", x)
    freqs_cis = rope2d_freqs_cis(grid_thws, cfg, device)
    for i in range(cfg.num_layers):
        b = f"{p}encoder.blocks.{i}."
        res = x
        h = rms_norm_hf(x, weights[b + "norm0.weight"], None)
        qkv = F.linear(h, weights[b + "wqkv.weight"]).view(h.shape[0], 3, heads, hd)
        xq, xk, xv = torch.unbind(qkv, dim=-3)
        xq, xk = apply_rope_complex(xq, xk, freqs_cis)
        attn_fn = sdpa_varlen if attention == "sdpa" else eager_attention_varlen
        a = attn_fn(xq, xk, xv, grid_thws)
        x = res + F.linear(a, weights[b + "wo.weight"])
        res = x
        h = rms_norm_hf(x, weights[b + "norm1.weight"], None)
        h = F.linear(
            F.gelu(F.linear(h, weights[b + "mlp.fc0.weight"]), approximate="tanh"),
            weights[b + "mlp.fc1.weight"],
        )
        x = res + h
        if hook:
            hook(f"layer{i}", x)
    x = rms_norm_hf(x, weights[p + "encoder.final_layernorm.weight"], None)
    if hook:
        hook("final_norm", x)
    return x


def tpool_patch_merger(
    x: torch.Tensor,
    grid_thws: Sequence[Sequence[int]],
    merge: tuple[int, int] = (2, 2),
) -> list[torch.Tensor]:
    """``tpool_patch_merger`` (l.621-646): per image [(h/2)*(w/2), 4, C] with temporal mean."""
    d = x.size(-1)
    outputs, pre = [], 0
    for t, h, w in grid_thws:
        seq = x[pre : pre + t * h * w]
        kh, kw = merge
        nh, nw = h // kh, w // kw
        r = seq.view(t, nh, kh, nw, kw, d).permute(0, 1, 3, 2, 4, 5).contiguous().mean(dim=0)
        outputs.append(r.view(nh * nw, kh * kw, -1))
        pre += t * h * w
    return outputs


def projector_reference(
    weights: dict[str, torch.Tensor], cfg: MoonViTConfig, merged: Sequence[torch.Tensor]
) -> torch.Tensor:
    """``PatchMergerMLPV2.forward`` (l.783-815) on a list of [n, 4, C]; returns [sum n, 7168]."""
    x = torch.cat([item.reshape(item.shape[0], -1) for item in merged], dim=0)
    x = F.linear(x, weights["mm_projector.proj.0.weight"])
    x = F.gelu(x)  # nn.GELU(): exact erf
    x = F.linear(x, weights["mm_projector.proj.2.weight"])
    return rms_norm_hf(x, weights["mm_projector.post_norm.weight"], cfg.projector_ln_eps)


def vision_reference(
    weights: dict[str, torch.Tensor],
    cfg: MoonViTConfig,
    pixel_values: torch.Tensor,
    grid_thws: Sequence[Sequence[int]],
    *,
    attention: str = "sdpa",
    hook: Optional[LayerHook] = None,
) -> tuple[torch.Tensor, list[int]]:
    """pixel_values -> projected soft tokens [sum n, 7168] and the per-image token counts."""
    hidden = encoder_reference(
        weights, cfg, pixel_values, grid_thws, attention=attention, hook=hook
    )
    merged = tpool_patch_merger(hidden, grid_thws, cfg.merge_kernel_size)
    feats = projector_reference(weights, cfg, merged)
    if hook:
        hook("projector", feats)
    return feats, [m.shape[0] for m in merged]


__all__ = [
    "MediaProcConfig",
    "MoonViTConfig",
    "PreparedImage",
    "ResizeConfig",
    "apply_rope_complex",
    "encoder_reference",
    "expected_weight_shapes",
    "fill_transparent_bg",
    "interpolate_pos_emb",
    "load_vision_weights",
    "navit_resize_config",
    "normalization_lut",
    "normalize_reference",
    "patchify_reference",
    "pos_emb_tokens",
    "prepare_image",
    "processor_pixel_values",
    "projector_reference",
    "rope2d_axis_tables",
    "rope2d_freqs_cis",
    "time_weight_table",
    "tpool_patch_merger",
    "vision_reference",
]
