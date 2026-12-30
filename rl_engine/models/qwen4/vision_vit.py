# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Qwen4-35B-A3B 27-layer ViT (QW4-57).

Topology matches Hugging Face ``Qwen4MoeVisionModel`` up to (but not including)
the 2×2 merger / projector, which is QW4-58:

  Flattened patch embed (Conv3d weight layout, linear forward; T=2, P=16)
  → learned pos-emb 2304 with bilinear interpolation
  → 27 × (LN → attn → residual → LN → MLP → residual).

Default attention uses the deterministic attention *semantics*
(``NativeAttentionOp``): the CUDA SM90 kernel on main is fixed at head dim
128, while this ViT uses head dim 72 (1152/16), so the shared PyTorch
deterministic reference is the attention path here.

Strict default is ``linear_backend="det_gemm"`` (RFC §5.1): every QKV /
out-proj / MLP / patch-embed matmul goes through CUDA ``DetGemmOp``. There is
**no** silent Triton fallback — missing ``_C`` fails closed. Keep
``linear_backend="pytorch"`` (``F.linear``) only as the HF-eager gold path.

On the PyTorch backend, hf_reference=True preserves segmented calls with
Transformers input arithmetic. hf_reference="packed" uses joint projections
and FP32 softmax within each frame. Its BF16 results can depend on packing.

Det-GEMM is BF16 + CUDA only. Freeze policy is explicit: ``frozen=True``
(default) puts the module in eval mode and disables ``requires_grad``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from rl_engine.models.qwen4.spec import VISION_PROFILE, Qwen4VisionSpec
from rl_engine.models.qwen4.vision_geometry import (
    vision_cu_seqlens,
    vision_interpolation_indices_and_weights,
    vision_position_ids,
)
from rl_engine.reference.attention.standard_attn import NativeAttentionOp

LinearBackend = Literal["pytorch", "det_gemm"]
AttentionBackend = Literal["native_deterministic"]
HFReference = bool | Literal["packed"]


def validate_hf_reference(mode: HFReference, backend: LinearBackend) -> None:
    if not isinstance(mode, bool) and mode != "packed":
        raise ValueError("hf_reference must be False, True or 'packed'")
    if mode and backend != "pytorch":
        raise ValueError("hf_reference requires linear_backend='pytorch'")


def _gelu_pytorch_tanh(x: Tensor) -> Tensor:
    return F.gelu(x, approximate="tanh")


_DET_GEMM_OP: Any | None = None
_DET_GEMM_BACKEND_ID: str | None = None


def _load_det_gemm_op() -> Any:
    """Load CUDA ``DetGemmOp`` only; refuse Triton / non-strict fallbacks.

    Cached process-wide: a 27-layer ViT has O(100) linears; constructing the
    op once per linear would re-probe the extension on every first forward.
    """
    global _DET_GEMM_OP, _DET_GEMM_BACKEND_ID
    if _DET_GEMM_OP is not None:
        return _DET_GEMM_OP
    try:
        from rl_engine.ops.gemm.det_gemm import DetGemmOp, det_gemm_backend_id

        op = DetGemmOp()
    except Exception as cuda_exc:
        raise RuntimeError(
            "linear_backend='det_gemm' requires CUDA DetGemmOp with a compiled "
            "extension; refusing Triton/non-strict fallback"
        ) from cuda_exc
    if not getattr(op, "has_hardware_op", False):
        raise RuntimeError(
            "DetGemmOp constructed without has_hardware_op; refusing non-strict path"
        )
    _DET_GEMM_OP = op
    _DET_GEMM_BACKEND_ID = det_gemm_backend_id()
    return _DET_GEMM_OP


def det_gemm_provenance_id() -> str | None:
    """Return the resolved det-GEMM backend id after the first strict load."""
    return _DET_GEMM_BACKEND_ID


class Qwen4VisionLinear(nn.Module):
    """Dense projection with reused det-GEMM (QW4-57 / §5.1) or HF-gold F.linear."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = True,
        backend: LinearBackend = "det_gemm",
    ) -> None:
        super().__init__()
        if backend not in ("pytorch", "det_gemm"):
            raise ValueError(f"unsupported linear backend {backend!r}")
        self.in_features = in_features
        self.out_features = out_features
        self.backend: LinearBackend = backend
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        self._det_op: Any | None = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Match ``nn.Linear`` so random-init HF parity tests stay comparable.
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1 / math.sqrt(self.in_features) if self.in_features > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    def _det_matmul(self, flat: Tensor) -> Tensor:
        if flat.dtype != torch.bfloat16:
            raise TypeError(
                "linear_backend='det_gemm' requires bfloat16 activations/weights; "
                f"got {flat.dtype}"
            )
        if flat.device.type != "cuda":
            raise RuntimeError(
                "linear_backend='det_gemm' requires CUDA DetGemmOp (no CPU/Triton path)"
            )
        if self._det_op is None:
            self._det_op = _load_det_gemm_op()
        # Native-weight linear only — never materialize weight.T / Triton K-tree.
        out = self._det_op.linear(flat, self.weight)
        if self.bias is not None:
            out = out + self.bias.to(dtype=out.dtype)
        return out

    def forward(self, hidden_states: Tensor) -> Tensor:
        if self.backend == "pytorch":
            return F.linear(hidden_states, self.weight, self.bias)
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        out = self._det_matmul(flat)
        return out.reshape(*hidden_states.shape[:-1], self.out_features)


def _rotate_half(x: Tensor) -> Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb_vision(
    q: Tensor, k: Tensor, cos: Tensor, sin: Tensor
) -> tuple[Tensor, Tensor]:
    """Apply full-head vision RoPE; matches HF ``apply_rotary_pos_emb_vision``."""
    orig_q_dtype, orig_k_dtype = q.dtype, k.dtype
    q_f, k_f = q.float(), k.float()
    cos_f = cos.unsqueeze(-2).float()
    sin_f = sin.unsqueeze(-2).float()
    q_embed = (q_f * cos_f) + (_rotate_half(q_f) * sin_f)
    k_embed = (k_f * cos_f) + (_rotate_half(k_f) * sin_f)
    return q_embed.to(orig_q_dtype), k_embed.to(orig_k_dtype)


class Qwen4VisionRotaryEmbedding(nn.Module):
    """Axial 2D RoPE over the full head dim (H and W each use head_dim/2)."""

    def __init__(self, spec: Qwen4VisionSpec) -> None:
        super().__init__()
        if spec.rope_type != "axial":
            raise ValueError(f"Qwen4 vision RoPE only supports axial, got {spec.rope_type!r}")
        self.spatial_dim = spec.head_dim // 2
        self.rope_theta = float(spec.rope_theta)
        self.register_buffer("inv_freq", self._make_inv_freq(), persistent=False)

    def _make_inv_freq(self, device: torch.device | None = None) -> Tensor:
        # Always materialize in fp32: Module.to(dtype=bf16) / weight load must not
        # permanently quantize the rotary base frequencies.
        return 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.spatial_dim, 2, dtype=torch.float32, device=device)
                / self.spatial_dim
            )
        )

    def _apply(self, fn, recurse=True):  # type: ignore[override]
        out = super()._apply(fn, recurse=recurse)
        device = self.inv_freq.device
        # Rebuild after dtype casts — casting bf16→fp32 only restores the label.
        self.register_buffer("inv_freq", self._make_inv_freq(device=device), persistent=False)
        return out

    def forward(
        self, position_ids: Tensor, *, reference_dtype: torch.dtype | None = None
    ) -> tuple[Tensor, Tensor]:
        # HF Module.to(dtype) casts its buffer before FP32 angle computation.
        # Round a temporary tensor so a reference call never mutates the base.
        inv_freq = self.inv_freq
        if reference_dtype is not None:
            inv_freq = inv_freq.to(reference_dtype)
        # position_ids: [N, 2] → freqs [N, 2, F] → flatten → [N, 2F] → cat → [N, head_dim]
        freqs = position_ids[..., None].float() * inv_freq.to(
            device=position_ids.device, dtype=torch.float32
        )
        cos = freqs.cos().flatten(1)
        sin = freqs.sin().flatten(1)
        cos = torch.cat([cos, cos], dim=-1)
        sin = torch.cat([sin, sin], dim=-1)
        return cos, sin


class Qwen4VisionPatchEmbed(nn.Module):
    """Patch embed keeping HF Conv3d weight layout; forward is flattened linear.

    Input is already packed as ``[seq, C*T*P*P]``. A stride=kernel Conv3d is
    algebraically a linear over that last dim; the strict path routes that
    matmul through det-GEMM (same contract as vLLM's conv3d→linear fold).
    """

    def __init__(
        self,
        spec: Qwen4VisionSpec,
        *,
        linear_backend: LinearBackend = "det_gemm",
    ) -> None:
        super().__init__()
        if linear_backend not in ("pytorch", "det_gemm"):
            raise ValueError(f"unsupported linear backend {linear_backend!r}")
        self.linear_backend: LinearBackend = linear_backend
        kernel = (spec.temporal_patch_size, spec.patch_size, spec.patch_size)
        # Keep ``proj.weight`` as 5-D so HF ``patch_embed.proj.*`` state_dict loads.
        self.proj = nn.Conv3d(
            spec.in_channels,
            spec.hidden_size,
            kernel_size=kernel,
            stride=kernel,
            bias=True,
        )
        self._det_op: Any | None = None

    def _weight_2d(self) -> Tensor:
        weight = self.proj.weight
        return weight.view(weight.shape[0], -1)

    def forward(self, hidden_states: Tensor, *, hf_reference: bool = False) -> Tensor:
        # hidden_states: [seq, C*T*P*P] packed patches
        weight = self.proj.weight
        bias = self.proj.bias
        x = hidden_states.to(dtype=weight.dtype)
        if hf_reference:
            validate_hf_reference(hf_reference, self.linear_backend)
            # F.linear can fuse bias before BF16 rounding. Use the actual HF
            # operator rather than assuming a particular bias epilogue.
            return self.proj(x.reshape(x.shape[0], *weight.shape[1:])).flatten(1)
        w2d = self._weight_2d()
        if self.linear_backend == "pytorch":
            return F.linear(x, w2d, bias)
        if x.dtype != torch.bfloat16:
            raise TypeError(
                "linear_backend='det_gemm' patch embed requires bfloat16; " f"got {x.dtype}"
            )
        if x.device.type != "cuda":
            raise RuntimeError("linear_backend='det_gemm' patch embed requires CUDA DetGemmOp")
        if self._det_op is None:
            self._det_op = _load_det_gemm_op()
        flat = x.reshape(-1, w2d.shape[1])
        out = self._det_op.linear(flat, w2d.contiguous())
        if bias is not None:
            out = out + bias.to(dtype=out.dtype)
        return out


class Qwen4VisionMLP(nn.Module):
    def __init__(
        self,
        spec: Qwen4VisionSpec,
        *,
        linear_backend: LinearBackend = "det_gemm",
    ) -> None:
        super().__init__()
        if spec.hidden_act != "gelu_pytorch_tanh":
            raise ValueError(f"unsupported vision hidden_act {spec.hidden_act!r}")
        self.linear_fc1 = Qwen4VisionLinear(
            spec.hidden_size, spec.intermediate_size, bias=True, backend=linear_backend
        )
        self.linear_fc2 = Qwen4VisionLinear(
            spec.intermediate_size, spec.hidden_size, bias=True, backend=linear_backend
        )

    def forward(self, hidden_state: Tensor) -> Tensor:
        return self.linear_fc2(_gelu_pytorch_tanh(self.linear_fc1(hidden_state)))


def _split_by_cu_seqlens(hidden_states: Tensor, cu_seqlens: Tensor) -> list[Tensor]:
    lengths = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    return list(torch.split(hidden_states, lengths, dim=0))


class Qwen4VisionAttention(nn.Module):
    """QKV + vision RoPE + deterministic non-causal attention + out proj."""

    def __init__(
        self,
        spec: Qwen4VisionSpec,
        *,
        attention_backend: AttentionBackend = "native_deterministic",
        linear_backend: LinearBackend = "det_gemm",
    ) -> None:
        super().__init__()
        self.num_heads = spec.num_heads
        self.head_dim = spec.head_dim
        self.scaling = self.head_dim**-0.5
        self.qkv = Qwen4VisionLinear(
            spec.hidden_size, spec.hidden_size * 3, bias=True, backend=linear_backend
        )
        self.proj = Qwen4VisionLinear(
            spec.hidden_size, spec.hidden_size, bias=True, backend=linear_backend
        )
        if attention_backend != "native_deterministic":
            raise ValueError(
                f"unsupported attention backend {attention_backend!r}; "
                "CUDA det-attn is head_dim=128 only, ViT uses head_dim="
                f"{self.head_dim}"
            )
        self._attn = NativeAttentionOp()

    def _forward_segment(
        self,
        hidden_states: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
    ) -> Tensor:
        seq_len = hidden_states.shape[0]
        q, k, v = (
            self.qkv(hidden_states)
            .reshape(seq_len, 3, self.num_heads, self.head_dim)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)
        # NativeAttentionOp layout: [B, H, S, D].
        q = q.transpose(0, 1).unsqueeze(0).contiguous()
        k = k.transpose(0, 1).unsqueeze(0).contiguous()
        v = v.transpose(0, 1).unsqueeze(0).contiguous()
        attn_out = self._attn(q, k, v, causal=False, scale=self.scaling)
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(seq_len, -1)
        return self.proj(attn_out)

    def _packed_reference(
        self,
        hidden_states: Tensor,
        cu_seqlens: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
    ) -> Tensor:
        # Match the row count of both eager projections. Attention itself
        # remains per frame, including for consecutive frames of one video.
        q, k, v = (
            self.qkv(hidden_states)
            .reshape(len(hidden_states), 3, self.num_heads, self.head_dim)
            .unbind(1)
        )
        q, k = apply_rotary_pos_emb_vision(q, k, *position_embeddings)
        lengths = cu_seqlens.diff().tolist()
        contexts = []
        for frame in zip(*(x.split(lengths) for x in (q, k, v)), strict=True):
            query, key, value = (x.transpose(0, 1).unsqueeze(0).contiguous() for x in frame)
            scores = (query @ key.transpose(-1, -2)) * self.scaling
            # Backward needs the unrounded probabilities saved by softmax.
            probs = scores.softmax(-1, dtype=torch.float32).to(value.dtype)
            context = (probs @ value).transpose(1, 2).reshape(len(frame[0]), -1)
            contexts.append(context)
        return self.proj(torch.cat(contexts, dim=0))

    def forward(
        self,
        hidden_states: Tensor,
        cu_seqlens: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        *,
        packed_reference: bool = False,
    ) -> Tensor:
        if packed_reference:
            validate_hf_reference("packed", self.qkv.backend)
            return self._packed_reference(hidden_states, cu_seqlens, position_embeddings)
        # Run each packed image/frame alone so pytorch GEMM/softmax match the
        # unpadded single-sample path bit-for-bit (batch/packing invariance).
        cos, sin = position_embeddings
        pieces = []
        for start, end, chunk in zip(
            cu_seqlens[:-1].tolist(),
            cu_seqlens[1:].tolist(),
            _split_by_cu_seqlens(hidden_states, cu_seqlens),
            strict=True,
        ):
            pieces.append(self._forward_segment(chunk, (cos[start:end], sin[start:end])))
        return torch.cat(pieces, dim=0)


class Qwen4VisionBlock(nn.Module):
    def __init__(
        self,
        spec: Qwen4VisionSpec,
        *,
        attention_backend: AttentionBackend = "native_deterministic",
        linear_backend: LinearBackend = "det_gemm",
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(spec.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(spec.hidden_size, eps=1e-6)
        self.attn = Qwen4VisionAttention(
            spec,
            attention_backend=attention_backend,
            linear_backend=linear_backend,
        )
        self.mlp = Qwen4VisionMLP(spec, linear_backend=linear_backend)

    def forward(
        self,
        hidden_states: Tensor,
        cu_seqlens: Tensor,
        position_embeddings: tuple[Tensor, Tensor],
        *,
        packed_reference: bool = False,
    ) -> Tensor:
        if packed_reference:
            mid = hidden_states + self.attn(
                self.norm1(hidden_states), cu_seqlens, position_embeddings, packed_reference=True
            )
            return mid + self.mlp(self.norm2(mid))
        # Per-segment residuals keep LN/MLP GEMM paths identical to solo runs.
        cos, sin = position_embeddings
        pieces = []
        for start, end, chunk in zip(
            cu_seqlens[:-1].tolist(),
            cu_seqlens[1:].tolist(),
            _split_by_cu_seqlens(hidden_states, cu_seqlens),
            strict=True,
        ):
            attn_in = self.norm1(chunk)
            attn_out = self.attn._forward_segment(attn_in, (cos[start:end], sin[start:end]))
            mid = chunk + attn_out
            pieces.append(mid + self.mlp(self.norm2(mid)))
        return torch.cat(pieces, dim=0)


@dataclass
class Qwen4VisionVitOutput:
    """Pre-merger ViT features (QW4-57 boundary)."""

    last_hidden_state: Tensor
    cu_seqlens: Tensor
    grid_thw: Tensor


class Qwen4VisionViT(nn.Module):
    """27-layer Qwen4 vision transformer (no merger)."""

    def __init__(
        self,
        spec: Qwen4VisionSpec | None = None,
        *,
        frozen: bool = True,
        attention_backend: AttentionBackend = "native_deterministic",
        linear_backend: LinearBackend = "det_gemm",
        depth: int | None = None,
    ) -> None:
        super().__init__()
        self.spec = spec if spec is not None else Qwen4VisionSpec.from_profile(VISION_PROFILE)
        if depth is not None:
            if depth < 1 or depth > self.spec.depth:
                raise ValueError(f"depth must be in [1, {self.spec.depth}], got {depth}")
            # Shorter stack for ablations / per-layer bring-up; other dims stay pinned.
            self.spec = replace(self.spec, depth=depth)
        if linear_backend not in ("pytorch", "det_gemm"):
            raise ValueError(f"unsupported linear backend {linear_backend!r}")
        self.linear_backend: LinearBackend = linear_backend
        self.det_gemm_backend_id: str | None = None
        self.patch_embed = Qwen4VisionPatchEmbed(self.spec, linear_backend=linear_backend)
        self.pos_embed = nn.Embedding(self.spec.num_position_embeddings, self.spec.hidden_size)
        self.rotary_emb = Qwen4VisionRotaryEmbedding(self.spec)
        self.blocks = nn.ModuleList(
            [
                Qwen4VisionBlock(
                    self.spec,
                    attention_backend=attention_backend,
                    linear_backend=linear_backend,
                )
                for _ in range(self.spec.depth)
            ]
        )
        self.frozen_policy = bool(frozen)
        self.apply_freeze_policy(self.frozen_policy)

    def resolve_det_gemm_provenance(self) -> str:
        """Fail-closed load of DetGemmOp; record backend id for WS1 provenance."""
        if self.linear_backend != "det_gemm":
            raise RuntimeError("resolve_det_gemm_provenance requires linear_backend='det_gemm'")
        _load_det_gemm_op()
        backend_id = det_gemm_provenance_id()
        if not backend_id:
            raise RuntimeError("det-GEMM backend id missing after DetGemmOp load")
        self.det_gemm_backend_id = backend_id
        return backend_id

    def apply_freeze_policy(self, frozen: bool) -> None:
        """Explicit frozen / trainable contract for QW4-57 validation."""
        self.frozen_policy = bool(frozen)
        self.train(not self.frozen_policy)
        for parameter in self.parameters():
            parameter.requires_grad = not self.frozen_policy

    def embed_patches(
        self, pixel_values: Tensor, grid_thw: Tensor, *, hf_reference: HFReference = False
    ) -> Tensor:
        """Patch embed + interpolated learned absolute positions.

        Fail-closed if ``pixel_values`` length does not match ``grid_thw`` token
        count. Otherwise a short packed batch (e.g. one patch with
        ``grid_thw=[[1, 2, 2]]``) would silently broadcast across absolute
        positions via ``hidden + pos``.
        """
        validate_hf_reference(hf_reference, self.linear_backend)
        expected = expected_token_count(grid_thw)
        if pixel_values.ndim != 2:
            raise ValueError(
                f"pixel_values must be 2-D [n_patches, patch_dim], got shape "
                f"{tuple(pixel_values.shape)}"
            )
        if int(pixel_values.shape[0]) != expected:
            raise ValueError(
                f"pixel_values has {int(pixel_values.shape[0])} patches but "
                f"grid_thw expects {expected} tokens "
                f"(grid_thw={grid_thw.detach().cpu().tolist()!r})"
            )
        interp_indices, interp_weights = vision_interpolation_indices_and_weights(
            grid_thw,
            self.spec.num_grid_per_side,
            mode=self.spec.interpolation_mode,
            align_corners=self.spec.interpolation_align_corners,
            spatial_merge_size=self.spec.spatial_merge_size,
        )
        if int(interp_indices.shape[0]) != expected:
            raise ValueError(
                f"interpolated position rows {int(interp_indices.shape[0])} != "
                f"expected token count {expected}"
            )
        if hf_reference == "packed":
            hidden = self.patch_embed(pixel_values, hf_reference=True)
        else:
            # Per-image projection preserves solo GEMM shapes for both existing paths.
            lengths = [int(t) * int(h) * int(w) for t, h, w in grid_thw.tolist()]
            if sum(lengths) != expected:
                raise ValueError(
                    f"grid_thw token lengths {lengths} do not sum to expected {expected}"
                )
            hidden = torch.cat(
                [
                    self.patch_embed(chunk, hf_reference=hf_reference)
                    for chunk in torch.split(pixel_values, lengths, dim=0)
                ],
                dim=0,
            )
        if int(hidden.shape[0]) != expected:
            raise ValueError(
                f"patch_embed produced {int(hidden.shape[0])} tokens, expected {expected}"
            )
        emb = self.pos_embed(interp_indices)
        if hf_reference:
            # Transformers 5.26 sums the FP32 weighted embeddings before casting.
            weights = interp_weights.to(device=emb.device)
            pos = (emb * weights[:, :, None]).sum(1).to(hidden.dtype)
        else:
            weights = interp_weights.to(device=emb.device, dtype=emb.dtype)
            pos = (emb * weights[:, :, None]).sum(1)
        if int(pos.shape[0]) != int(hidden.shape[0]):
            raise ValueError(
                f"refusing to add positional embeddings: hidden has "
                f"{int(hidden.shape[0])} tokens but positions have {int(pos.shape[0])}"
            )
        return hidden + pos

    def forward_layers(
        self,
        hidden_states: Tensor,
        grid_thw: Tensor,
        *,
        up_to_layer: int | None = None,
        hf_reference: HFReference = False,
    ) -> Qwen4VisionVitOutput:
        """Run blocks on already-embedded tokens; optional early exit for per-layer checks."""
        cu_seqlens = vision_cu_seqlens(grid_thw)
        position_ids = vision_position_ids(grid_thw, self.spec.spatial_merge_size)
        validate_hf_reference(hf_reference, self.linear_backend)
        position_embeddings = self.rotary_emb(
            position_ids, reference_dtype=self.pos_embed.weight.dtype if hf_reference else None
        )
        limit = self.spec.depth if up_to_layer is None else up_to_layer
        if limit < 0 or limit > self.spec.depth:
            raise ValueError(f"up_to_layer must be in [0, {self.spec.depth}], got {limit}")
        for block in self.blocks[:limit]:
            hidden_states = block(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
                packed_reference=hf_reference == "packed",
            )
        return Qwen4VisionVitOutput(
            last_hidden_state=hidden_states,
            cu_seqlens=cu_seqlens,
            grid_thw=grid_thw,
        )

    def forward(
        self, pixel_values: Tensor, grid_thw: Tensor, *, hf_reference: HFReference = False
    ) -> Qwen4VisionVitOutput:
        """Opt into Transformers 5.26 eager input arithmetic on the PyTorch backend.

        True keeps per-image projection and native attention. "packed" groups
        projections and norms across the call with frame-local FP32 softmax.
        Pass the same mode to embed_patches and forward_layers for staged calls.
        """
        hidden = self.embed_patches(pixel_values, grid_thw, hf_reference=hf_reference)
        return self.forward_layers(hidden, grid_thw, hf_reference=hf_reference)

    def patch_numel(self) -> int:
        return (
            self.spec.in_channels
            * self.spec.temporal_patch_size
            * self.spec.patch_size
            * self.spec.patch_size
        )


def make_synthetic_pixel_values(
    grid_thw: Tensor,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> Tensor:
    """Pack random patches with the Conv3d input layout expected by the ViT."""
    spec = Qwen4VisionSpec.from_profile()
    n_tokens = int((grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).sum().item())
    patch = spec.in_channels * spec.temporal_patch_size * spec.patch_size * spec.patch_size
    return torch.randn(
        n_tokens,
        patch,
        generator=generator,
        device=device,
        dtype=dtype,
    )


def expected_token_count(grid_thw: Tensor) -> int:
    return int((grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).sum().item())


def head_dim_note() -> str:
    """Document the det-attn reuse boundary for reviewers."""
    head_dim = Qwen4VisionSpec.from_profile().head_dim
    return (
        f"Qwen4 ViT head_dim={head_dim}; CUDA DeterministicAttentionOp requires "
        f"D=128. QW4-57 therefore reuses NativeAttentionOp (the §5.1 golden "
        f"semantics) rather than the SM90 D=128 kernel."
    )
