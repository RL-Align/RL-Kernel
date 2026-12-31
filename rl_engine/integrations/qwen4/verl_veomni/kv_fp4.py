# SPDX-License-Identifier: Apache-2.0
"""QW4-07: QSA post-QK-norm, post-RoPE NVFP4 K/V fake-quantization and STE hook.

Aligned bit-for-bit with QW4-21 (PR #929) and vLLM PR #71659 (commit ``90d317c0``):
- Per-16-element E4M3FN scale: ``clamp(amax * fp32(1 / 6), 2^-9, 448).to(float8_e4m3fn)``
- Non-finite group (NaN / +-inf) gets E4M3FN scale byte ``0x7F`` without affecting other groups
- Exact scaled-midpoint round-to-nearest-even (RNE) into E2M1 magnitude codes
- Sign bit preserved via FP32 signbit (preserves ``-0.0``)
- Explicit STE backward: ``identity`` (default) or ``clamped`` (``|x| <= 6 * s``)

Backend delegation:
- On CUDA, resolves QW4-21's exact CUDA symbols ``nvfp4_kv_quantize_cuda`` and
  ``nvfp4_kv_dequantize_cuda`` from ``rl_engine.backends.cuda.quant.nvfp4_kv_quant``
  (fail-closed when ``require_cuda_backend=True``).
- On CPU (or non-strict fallback), resolves ``nvfp4_kv_quantize`` / ``nvfp4_kv_dequantize``
  from ``rl_engine.reference.quant.nvfp4_kv_quant``, falling back to the exact
  standalone PyTorch reference when QW4-21 is unavailable.

VeOmni QSA integration:
- ``attach_qsa_kv_fp4_hook`` wraps ``qsa_module.veomni_qsa_attn`` at the exact post-QK-norm,
  post-RoPE point (matching ``Qwen4ExpTextAttention.forward`` in pinned VeOmni) so quantized
  K/V tensors actually enter attention and carry STE gradients during ``backward()``.
"""

from __future__ import annotations

import hashlib
import importlib
from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import Tensor

from rl_engine.contracts.profiles.precision.qwen4 import Profile

GROUP_SIZE = 16
SCALE_MIN = 2.0**-9
SCALE_MAX = 448.0
E4M3_NAN_BYTE = 0x7F
E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
INPUT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
STE_MODES = ("identity", "clamped")
REQUIRED_STAGE = "post_qk_norm_post_rope"
DEFAULT_KV_RECIPE_ID = "e4m3-per16/vllm-90d317c0"


@dataclass(frozen=True)
class QsaKvProvenance:
    """Explicit provenance for one QSA K/V fake-quantization (or diagnostic bypass) call."""

    profile: str
    kv_fp4_enabled: bool
    kv_recipe_id: str | None
    ste_mode: str
    block_size: int
    scale_dtype: str
    stage: str
    backend: str
    k_scale_hash: str | None
    v_scale_hash: str | None
    kv_fp4_scale_hash: str | None
    k_shape: tuple[int, ...]
    v_shape: tuple[int, ...]


def validate_kv_tensor(x: Tensor, name: str = "x") -> None:
    """Validate QSA K/V tensor contract before NVFP4 quantization."""
    if not isinstance(x, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(x).__name__}.")
    if x.ndim < 1:
        raise ValueError(f"{name} must have at least 1 dimension, got shape {tuple(x.shape)}.")
    if x.shape[-1] == 0 or x.shape[-1] % GROUP_SIZE != 0:
        raise ValueError(
            f"{name} last dimension must be a positive multiple of {GROUP_SIZE}, "
            f"got {x.shape[-1]}."
        )
    if x.dtype not in INPUT_DTYPES:
        raise TypeError(f"{name} dtype must be one of {INPUT_DTYPES}, got {x.dtype}.")
    if x.device.type not in {"cpu", "cuda"}:
        raise RuntimeError(f"{name} must reside on CPU or CUDA, got {x.device}.")


def validate_packed_and_scales(packed: Tensor, scales: Tensor) -> Tensor:
    """Validate packed E2M1 nibbles and per-16 E4M3FN scales matching QW4-21 (#929)."""
    if not isinstance(packed, Tensor) or not isinstance(scales, Tensor):
        raise TypeError("packed and scales must be torch.Tensor instances.")
    if packed.device != scales.device:
        raise RuntimeError(
            f"packed ({packed.device}) and scales ({scales.device}) must be on the same device."
        )
    if packed.device.type not in {"cpu", "cuda"}:
        raise RuntimeError(f"packed must be a CPU or CUDA tensor, got {packed.device}.")
    if packed.dtype is not torch.uint8:
        raise TypeError(f"packed must have dtype uint8, got {packed.dtype}.")
    if scales.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise TypeError(f"scales must have dtype float8_e4m3fn or uint8, got {scales.dtype}.")
    if packed.ndim < 1 or scales.ndim != packed.ndim:
        raise ValueError(
            f"packed (ndim={packed.ndim}) and scales (ndim={scales.ndim}) "
            "must have matching rank >= 1."
        )
    if packed.shape[-1] == 0 or packed.shape[-1] % (GROUP_SIZE // 2) != 0:
        raise ValueError(
            f"packed last dimension must be a positive multiple of {GROUP_SIZE // 2}, "
            f"got {packed.shape[-1]}."
        )
    if packed.shape[:-1] != scales.shape[:-1]:
        raise ValueError(
            f"packed leading dims {tuple(packed.shape[:-1])} must match "
            f"scales leading dims {tuple(scales.shape[:-1])}."
        )
    expected_groups = packed.shape[-1] // (GROUP_SIZE // 2)
    if scales.shape[-1] != expected_groups:
        raise ValueError(
            f"scales last dimension must equal packed.shape[-1] // {GROUP_SIZE // 2} "
            f"({expected_groups}), got {scales.shape[-1]}."
        )
    return scales.view(torch.float8_e4m3fn) if scales.dtype is torch.uint8 else scales


def validate_ste_mode(ste_mode: str) -> None:
    """Validate the STE backward mode."""
    if ste_mode not in STE_MODES:
        raise ValueError(f"ste_mode must be one of {STE_MODES}, got {ste_mode!r}.")


def validate_qsa_stage(stage: str) -> None:
    """Fail closed unless K/V fake-quant is invoked strictly after QK-norm and RoPE."""
    if stage != REQUIRED_STAGE:
        raise ValueError(
            f"QSA NVFP4 K/V fake-quant must run at stage {REQUIRED_STAGE!r} "
            f"(strictly after QK-norm and RoPE, before attention / KV cache write), "
            f"got {stage!r}."
        )


def _resolve_qw4_21_ops(
    device_type: str,
    *,
    prefer_qw4_21: bool = True,
    require_cuda_backend: bool = False,
) -> tuple[Callable[[Tensor], tuple[Tensor, Tensor]], Callable[..., Tensor], str]:
    """Resolve QW4-21 (#929) CUDA or PyTorch quant/dequant callables.

    On CUDA, binds ``nvfp4_kv_quantize_cuda`` / ``nvfp4_kv_dequantize_cuda``.
    When ``require_cuda_backend=True``, fails closed if the CUDA symbols cannot be resolved
    rather than silently falling back to ``standalone_pytorch``.
    """
    if require_cuda_backend and device_type != "cuda":
        raise RuntimeError(
            f"require_cuda_backend=True requires CUDA tensors, got device_type={device_type!r}."
        )

    if prefer_qw4_21 and (device_type == "cuda" or require_cuda_backend):
        try:
            cuda_mod = importlib.import_module("rl_engine.backends.cuda.quant.nvfp4_kv_quant")
        except Exception as exc:
            if require_cuda_backend:
                raise RuntimeError(
                    "Strict QW4-21 CUDA backend requested, but "
                    "rl_engine.backends.cuda.quant.nvfp4_kv_quant is unavailable."
                ) from exc
            cuda_mod = None
        if cuda_mod is not None:
            ext_probe = getattr(cuda_mod, "_extension", None)
            if callable(ext_probe):
                try:
                    ext_probe()
                except Exception as exc:
                    if require_cuda_backend:
                        raise RuntimeError(
                            "Strict QW4-21 CUDA backend requested, but rl_engine._C is unavailable."
                        ) from exc
                    cuda_mod = None
        if cuda_mod is not None:
            q_cuda = getattr(cuda_mod, "nvfp4_kv_quantize_cuda", None)
            dq_cuda = getattr(cuda_mod, "nvfp4_kv_dequantize_cuda", None)
            if callable(q_cuda) and callable(dq_cuda):
                return q_cuda, dq_cuda, "qw4_21_cuda"
            if require_cuda_backend:
                raise RuntimeError(
                    "rl_engine.backends.cuda.quant.nvfp4_kv_quant does not export "
                    "nvfp4_kv_quantize_cuda and nvfp4_kv_dequantize_cuda."
                )

    if require_cuda_backend:
        raise RuntimeError(
            "Strict QW4-21 CUDA backend requested, but CUDA delegation could not be enabled."
        )

    if prefer_qw4_21:
        try:
            pt_mod = importlib.import_module("rl_engine.reference.quant.nvfp4_kv_quant")
            q_pt = getattr(pt_mod, "nvfp4_kv_quantize", None)
            dq_pt = getattr(pt_mod, "nvfp4_kv_dequantize", None)
            if callable(q_pt) and callable(dq_pt):
                return q_pt, dq_pt, "qw4_21_pytorch"
        except Exception:
            pass

    return nvfp4_kv_quantize_reference, nvfp4_kv_dequantize_reference, "standalone_pytorch"


@torch.no_grad()
def nvfp4_kv_quantize_reference(x: Tensor) -> tuple[Tensor, Tensor]:
    """Standalone PyTorch reference matching QW4-21 (#929) and vLLM #71659 bit-for-bit."""
    validate_kv_tensor(x)
    lead_shape = x.shape[:-1]
    dim = x.shape[-1]
    groups = dim // GROUP_SIZE

    x_f32 = x.float().reshape(*lead_shape, groups, GROUP_SIZE)
    abs_x = x_f32.abs()
    inf_val = torch.tensor(float("inf"), dtype=torch.float32, device=x.device)
    amax = torch.where(abs_x == abs_x, abs_x, inf_val).amax(dim=-1)

    inv_six = torch.tensor(1.0 / 6.0, dtype=torch.float32, device=x.device)
    clamped_fp8 = (amax * inv_six).clamp(SCALE_MIN, SCALE_MAX).to(torch.float8_e4m3fn)
    nan_byte = torch.tensor(E4M3_NAN_BYTE, dtype=torch.uint8, device=x.device)
    scale_bytes = torch.where(amax < inf_val, clamped_fp8.view(torch.uint8), nan_byte)
    scales = scale_bytes.view(torch.float8_e4m3fn).contiguous()

    # Exact scaled-midpoint round-to-nearest-even (zero division rounding error).
    s = clamped_fp8.float().unsqueeze(-1)
    code = (
        (abs_x > 0.25 * s).to(torch.int32)
        + (abs_x >= 0.75 * s).to(torch.int32)
        + (abs_x > 1.25 * s).to(torch.int32)
        + (abs_x >= 1.75 * s).to(torch.int32)
        + (abs_x > 2.5 * s).to(torch.int32)
        + (abs_x >= 3.5 * s).to(torch.int32)
        + (abs_x > 5.0 * s).to(torch.int32)
    )
    sign = (x_f32.view(torch.int32) >> 31) & 1
    nibbles = (code | (sign << 3)).reshape(*lead_shape, dim // 2, 2)
    packed = (nibbles[..., 0] | (nibbles[..., 1] << 4)).to(torch.uint8).contiguous()
    return packed, scales


@torch.no_grad()
def nvfp4_kv_dequantize_reference(
    packed: Tensor,
    scales: Tensor,
    *,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tensor:
    """Dequantize packed E2M1 nibbles and per-16 E4M3FN scales back to ``[..., D]``."""
    scales_fp8 = validate_packed_and_scales(packed, scales)
    if out_dtype not in INPUT_DTYPES:
        raise TypeError(f"out_dtype must be one of {INPUT_DTYPES}, got {out_dtype}.")

    lo = (packed & 0x0F).to(torch.int64)
    hi = (packed >> 4).to(torch.int64)
    nibbles = torch.stack((lo, hi), dim=-1).flatten(-2)

    grid = torch.tensor(E2M1_GRID, dtype=torch.float32, device=packed.device)
    mag = grid[nibbles & 7]
    signed = torch.where((nibbles & 8) != 0, -mag, mag)
    s = scales_fp8.float().repeat_interleave(GROUP_SIZE, dim=-1)
    return (signed * s).to(out_dtype).contiguous()


def hash_e4m3_scales(scales: Tensor) -> str:
    """Compute a deterministic SHA-256 digest of E4M3FN scale bytes and shape."""
    if scales.dtype not in (torch.float8_e4m3fn, torch.uint8):
        raise TypeError(f"scales must be float8_e4m3fn or uint8, got {scales.dtype}.")
    raw = scales.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    h = hashlib.sha256()
    h.update(f"e4m3fn:shape={tuple(scales.shape)}:".encode("ascii"))
    h.update(raw)
    return h.hexdigest()


def combine_kv_scale_hashes(k_scale_hash: str, v_scale_hash: str) -> str:
    """Combine K and V scale hashes into a single canonical ``kv_fp4_scale_hash``."""
    return hashlib.sha256(f"k={k_scale_hash}|v={v_scale_hash}".encode("ascii")).hexdigest()


class _Nvfp4KvSteFn(torch.autograd.Function):
    """Autograd STE wrapper that also returns the per-16 E4M3FN scales for provenance."""

    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        out_dtype: torch.dtype,
        ste_mode: str,
        quantize_fn: Callable[[Tensor], tuple[Tensor, Tensor]],
        dequantize_fn: Callable[..., Tensor],
    ) -> tuple[Tensor, Tensor]:
        packed, scales = quantize_fn(x)
        y = dequantize_fn(packed, scales, out_dtype=out_dtype)
        ctx.ste_mode = ste_mode
        ctx.x_dtype = x.dtype
        ctx.mark_non_differentiable(scales)
        if ste_mode == "clamped":
            ctx.save_for_backward(x, scales)
        return y, scales

    @staticmethod
    def backward(ctx, grad_y: Tensor, _grad_scales: Tensor | None):
        grad_cast = grad_y if grad_y.dtype == ctx.x_dtype else grad_y.to(ctx.x_dtype)
        if ctx.ste_mode == "identity":
            return grad_cast, None, None, None, None
        x, scales = ctx.saved_tensors
        bound = 6.0 * scales.float().repeat_interleave(GROUP_SIZE, dim=-1)
        mask = x.float().abs() <= bound
        grad_x = torch.where(mask, grad_cast, torch.zeros_like(grad_cast))
        return grad_x, None, None, None, None


def nvfp4_kv_fake_quant_with_scales(
    x: Tensor,
    *,
    out_dtype: torch.dtype | None = None,
    ste_mode: str = "identity",
    prefer_qw4_21: bool = True,
    require_cuda_backend: bool = False,
) -> tuple[Tensor, Tensor, str]:
    """Fake-quantize a single K or V tensor through NVFP4 with STE backward.

    Returns ``(x_dequant, scales_e4m3fn, backend_name)``.
    """
    validate_kv_tensor(x)
    validate_ste_mode(ste_mode)
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if target_dtype not in INPUT_DTYPES:
        raise TypeError(f"out_dtype must be one of {INPUT_DTYPES}, got {target_dtype}.")

    quantize_fn, dequantize_fn, backend = _resolve_qw4_21_ops(
        x.device.type,
        prefer_qw4_21=prefer_qw4_21,
        require_cuda_backend=require_cuda_backend,
    )
    y, scales = _Nvfp4KvSteFn.apply(x, target_dtype, ste_mode, quantize_fn, dequantize_fn)
    return y, scales, backend


def apply_qsa_kv_fake_quant(
    k: Tensor,
    v: Tensor,
    *,
    kv_fp4_enabled: bool = True,
    kv_recipe_id: str | None = DEFAULT_KV_RECIPE_ID,
    ste_mode: str = "identity",
    stage: str = REQUIRED_STAGE,
    out_dtype: torch.dtype | None = None,
    prefer_qw4_21: bool = True,
    require_cuda_backend: bool = False,
) -> tuple[Tensor, Tensor, QsaKvProvenance]:
    """Apply QSA post-QK-norm, post-RoPE NVFP4 fake-quant to K and V tensors.

    When ``kv_fp4_enabled=False`` (``BF16_KV_FP4_OFF`` diagnostic profile), validates
    placement and shapes, returns ``(k, v)`` unmodified, and emits explicit bypass provenance.
    """
    validate_qsa_stage(stage)
    validate_kv_tensor(k, name="k")
    validate_kv_tensor(v, name="v")
    validate_ste_mode(ste_mode)
    if type(kv_fp4_enabled) is not bool:
        raise TypeError(f"kv_fp4_enabled must be a bool, got {type(kv_fp4_enabled).__name__}.")
    if k.shape != v.shape:
        raise ValueError(f"k shape {tuple(k.shape)} must match v shape {tuple(v.shape)}.")
    if k.device != v.device:
        raise RuntimeError(f"k device ({k.device}) must match v device ({v.device}).")

    if not kv_fp4_enabled:
        if kv_recipe_id is not None:
            raise ValueError("kv_recipe_id must be None when kv_fp4_enabled is False.")
        provenance = QsaKvProvenance(
            profile=Profile.BF16_KV_FP4_OFF.value,
            kv_fp4_enabled=False,
            kv_recipe_id=None,
            ste_mode=ste_mode,
            block_size=GROUP_SIZE,
            scale_dtype="e4m3fn",
            stage=stage,
            backend="bypass",
            k_scale_hash=None,
            v_scale_hash=None,
            kv_fp4_scale_hash=None,
            k_shape=tuple(k.shape),
            v_shape=tuple(v.shape),
        )
        return k, v, provenance

    if not isinstance(kv_recipe_id, str) or not kv_recipe_id.startswith("e4m3-per16/"):
        raise ValueError(
            f"kv_recipe_id must start with 'e4m3-per16/' when kv_fp4_enabled=True, "
            f"got {kv_recipe_id!r}."
        )

    k_q, k_scales, k_backend = nvfp4_kv_fake_quant_with_scales(
        k,
        out_dtype=out_dtype,
        ste_mode=ste_mode,
        prefer_qw4_21=prefer_qw4_21,
        require_cuda_backend=require_cuda_backend,
    )
    v_q, v_scales, v_backend = nvfp4_kv_fake_quant_with_scales(
        v,
        out_dtype=out_dtype,
        ste_mode=ste_mode,
        prefer_qw4_21=prefer_qw4_21,
        require_cuda_backend=require_cuda_backend,
    )
    k_hash = hash_e4m3_scales(k_scales)
    v_hash = hash_e4m3_scales(v_scales)
    provenance = QsaKvProvenance(
        profile=Profile.BF16_KV_FP4.value,
        kv_fp4_enabled=True,
        kv_recipe_id=kv_recipe_id,
        ste_mode=ste_mode,
        block_size=GROUP_SIZE,
        scale_dtype="e4m3fn",
        stage=stage,
        backend=k_backend if k_backend == v_backend else f"{k_backend}/{v_backend}",
        k_scale_hash=k_hash,
        v_scale_hash=v_hash,
        kv_fp4_scale_hash=combine_kv_scale_hashes(k_hash, v_hash),
        k_shape=tuple(k.shape),
        v_shape=tuple(v.shape),
    )
    return k_q, v_q, provenance


class QsaKvFp4FakeQuant(torch.nn.Module):
    """Stateful module wrapper for VeOmni QSA post-QK-norm, post-RoPE K/V fake-quant."""

    def __init__(
        self,
        *,
        kv_fp4_enabled: bool = True,
        kv_recipe_id: str | None = DEFAULT_KV_RECIPE_ID,
        ste_mode: str = "identity",
        prefer_qw4_21: bool = True,
        require_cuda_backend: bool = False,
    ) -> None:
        super().__init__()
        if type(kv_fp4_enabled) is not bool:
            raise TypeError(f"kv_fp4_enabled must be bool, got {type(kv_fp4_enabled).__name__}.")
        validate_ste_mode(ste_mode)
        if kv_fp4_enabled and (
            not isinstance(kv_recipe_id, str) or not kv_recipe_id.startswith("e4m3-per16/")
        ):
            raise ValueError(
                f"kv_recipe_id must start with 'e4m3-per16/' when kv_fp4_enabled=True, "
                f"got {kv_recipe_id!r}."
            )
        if not kv_fp4_enabled and kv_recipe_id is not None:
            raise ValueError("kv_recipe_id must be None when kv_fp4_enabled is False.")
        self.kv_fp4_enabled = kv_fp4_enabled
        self.kv_recipe_id = kv_recipe_id
        self.ste_mode = ste_mode
        self.prefer_qw4_21 = prefer_qw4_21
        self.require_cuda_backend = require_cuda_backend
        self.call_count: int = 0
        self.last_provenance: QsaKvProvenance | None = None

    def forward(
        self,
        k: Tensor,
        v: Tensor,
        *,
        stage: str = REQUIRED_STAGE,
        out_dtype: torch.dtype | None = None,
    ) -> tuple[Tensor, Tensor]:
        k_out, v_out, provenance = apply_qsa_kv_fake_quant(
            k,
            v,
            kv_fp4_enabled=self.kv_fp4_enabled,
            kv_recipe_id=self.kv_recipe_id,
            ste_mode=self.ste_mode,
            stage=stage,
            out_dtype=out_dtype,
            prefer_qw4_21=self.prefer_qw4_21,
            require_cuda_backend=self.require_cuda_backend,
        )
        self.call_count += 1
        self.last_provenance = provenance
        return k_out, v_out


class _VeOmniQsaAttnKvFp4Wrapper:
    """Wraps ``Qwen4ExpTextAttention.veomni_qsa_attn`` at the post-QK-norm, post-RoPE boundary.

    Pinned upstream ``Qwen4ExpTextAttention.forward`` calls:
    ``self.veomni_qsa_attn(query_states, key_states, value_states, selection, ...)``
    immediately after ``q_norm``, ``k_norm``, ``veomni_rope``, and KV cache/SP gather.
    This wrapper intercepts ``key_states`` and ``value_states`` before forwarding to the
    underlying attention op with its exact call signature preserved.
    """

    def __init__(self, wrapped_attn: Callable[..., Any], hook: QsaKvFp4FakeQuant) -> None:
        self._wrapped_attn = wrapped_attn
        self.hook = hook

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if len(args) >= 3:
            query_states, key_states, value_states = args[0], args[1], args[2]
            k_q, v_q = self.hook(key_states, value_states, stage=REQUIRED_STAGE)
            return self._wrapped_attn(query_states, k_q, v_q, *args[3:], **kwargs)
        if "key_states" in kwargs and "value_states" in kwargs:
            k_q, v_q = self.hook(kwargs["key_states"], kwargs["value_states"], stage=REQUIRED_STAGE)
            updated = dict(kwargs)
            updated["key_states"] = k_q
            updated["value_states"] = v_q
            return self._wrapped_attn(*args, **updated)
        raise TypeError(
            "Wrapped veomni_qsa_attn expected (query_states, key_states, value_states, ...) "
            "or keyword key_states/value_states."
        )


def attach_qsa_kv_fp4_hook(
    qsa_module: Any,
    *,
    kv_fp4_enabled: bool = True,
    kv_recipe_id: str | None = DEFAULT_KV_RECIPE_ID,
    ste_mode: str = "identity",
    prefer_qw4_21: bool = True,
    require_cuda_backend: bool = False,
    attn_attr: str = "veomni_qsa_attn",
    hook_attr: str = "kv_fp4_fake_quant",
) -> QsaKvFp4FakeQuant:
    """Wrap ``qsa_module.veomni_qsa_attn`` so QSA forward executes NVFP4 K/V fake-quant.

    Fails closed if ``qsa_module`` does not expose a callable ``veomni_qsa_attn`` attribute,
    preventing silent attachment of an unused hook attribute.
    """
    existing_attn = getattr(qsa_module, attn_attr, None)
    if not callable(existing_attn):
        raise ValueError(
            f"{type(qsa_module).__name__} does not expose a callable {attn_attr!r} attribute; "
            "cannot wire QSA NVFP4 K/V fake-quant into attention execution."
        )

    if isinstance(existing_attn, _VeOmniQsaAttnKvFp4Wrapper):
        existing_hook = existing_attn.hook
        if (
            existing_hook.kv_fp4_enabled != kv_fp4_enabled
            or existing_hook.kv_recipe_id != kv_recipe_id
            or existing_hook.ste_mode != ste_mode
            or existing_hook.prefer_qw4_21 != prefer_qw4_21
            or existing_hook.require_cuda_backend != require_cuda_backend
        ):
            raise ValueError(
                f"Conflicting {hook_attr} already wired on {type(qsa_module).__name__}: "
                f"existing=(enabled={existing_hook.kv_fp4_enabled}, "
                f"recipe={existing_hook.kv_recipe_id}, ste={existing_hook.ste_mode}) vs "
                f"requested=(enabled={kv_fp4_enabled}, recipe={kv_recipe_id}, ste={ste_mode})."
            )
        return existing_hook

    hook = QsaKvFp4FakeQuant(
        kv_fp4_enabled=kv_fp4_enabled,
        kv_recipe_id=kv_recipe_id,
        ste_mode=ste_mode,
        prefer_qw4_21=prefer_qw4_21,
        require_cuda_backend=require_cuda_backend,
    )
    setattr(qsa_module, hook_attr, hook)
    setattr(qsa_module, attn_attr, _VeOmniQsaAttnKvFp4Wrapper(existing_attn, hook))
    return hook


def attach_qsa_kv_fp4_hooks_to_model(
    model: torch.nn.Module,
    *,
    kv_fp4_enabled: bool = True,
    kv_recipe_id: str | None = DEFAULT_KV_RECIPE_ID,
    ste_mode: str = "identity",
    prefer_qw4_21: bool = True,
    require_cuda_backend: bool = False,
    attn_attr: str = "veomni_qsa_attn",
    require_at_least_one: bool = True,
) -> list[tuple[str, QsaKvFp4FakeQuant]]:
    """Attach and activate QSA NVFP4 K/V fake-quant wrappers on all QSA modules in ``model``."""
    attached: list[tuple[str, QsaKvFp4FakeQuant]] = []
    for name, module in model.named_modules():
        if callable(getattr(module, attn_attr, None)):
            hook = attach_qsa_kv_fp4_hook(
                module,
                kv_fp4_enabled=kv_fp4_enabled,
                kv_recipe_id=kv_recipe_id,
                ste_mode=ste_mode,
                prefer_qw4_21=prefer_qw4_21,
                require_cuda_backend=require_cuda_backend,
                attn_attr=attn_attr,
            )
            attached.append((name, hook))
    if require_at_least_one and not attached:
        raise ValueError(
            f"No QSA attention modules with callable {attn_attr!r} found in "
            f"{type(model).__name__}; refusing silent no-op."
        )
    return attached
