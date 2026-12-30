# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Deterministic GPU RoPE ops (GPT-NeoX rotate-half), matching NativeRoPEOp.

cos/sin are built in fp32 with the exact reference math and passed to a small
CUDA kernel (``_C.rope_apply_sm90``) that does the per-position rotation. Backward
reuses the same kernel with the sine negated (RoPE is an orthogonal rotation, so
``grad_x = grad_out * cos - rotate_half(grad_out) * sin``).
"""

from __future__ import annotations

import torch
from torch import Tensor

from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.utils.eager_dispatch import direct_call_allowed, eager_body
from rl_engine.utils.logger import logger


def _build_cos_sin(positions: Tensor, half: int, theta: float, device: torch.device):
    """fp32 cos/sin caches of shape [S, half], identical math to NativeRoPEOp."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, half, dtype=torch.float32, device=device) / half))
    pos = positions.to(device=device, dtype=torch.float32).reshape(-1, 1)
    freqs = pos * inv_freq  # [S, half]
    return freqs.cos().contiguous(), freqs.sin().contiguous()


def _rope_table(x: Tensor, positions: Tensor, theta: float) -> tuple[Tensor, Tensor, Tensor]:
    """Build (x_2d, cos, sin) for [S] or [B, S] positions. See Triton RoPE."""
    D = x.shape[-1]
    if D % 2 != 0:
        raise ValueError(f"RoPE head_dim must be even, got {D}")
    if positions.dim() == 1:
        table_len = int(positions.shape[0])
        x_2d = x.contiguous().reshape(-1, D)
        if x_2d.shape[0] % table_len != 0:
            raise ValueError(
                f"row count {x_2d.shape[0]} not divisible by seq length {table_len}; "
                "expected a [..., S, D] contiguous layout."
            )
        cos, sin = _build_cos_sin(positions, D // 2, float(theta), x.device)
        return x_2d, cos, sin
    if positions.dim() != 2:
        raise ValueError(f"positions must be [S] or [B, S], got shape {tuple(positions.shape)}")
    batch, seq = positions.shape
    if x.shape[0] != batch or x.shape[-2] != seq:
        raise ValueError(
            f"positions {tuple(positions.shape)} is incompatible with x {tuple(x.shape)}; "
            "expected x [B, ..., S, D]"
        )
    if x.dim() == 4:
        x_2d = x.permute(1, 0, 2, 3).contiguous().reshape(-1, D)
    elif x.dim() == 3:
        x_2d = x.contiguous().reshape(-1, D)
    else:
        raise ValueError(
            f"RoPE [B, S] positions require x [B, S, D] or [B, H, S, D], got {x.dim()}D"
        )
    table_len = batch * seq
    if x_2d.shape[0] % table_len != 0:
        raise ValueError(f"row count {x_2d.shape[0]} not divisible by B*S={table_len}")
    cos, sin = _build_cos_sin(positions.reshape(-1), D // 2, float(theta), x.device)
    return x_2d, cos, sin


def _restore_rope(out_2d: Tensor, x: Tensor, positions: Tensor) -> Tensor:
    if positions.dim() == 1 or x.dim() != 4:
        return out_2d.reshape(x.shape)
    heads, batch, seq, dim = x.shape[1], x.shape[0], x.shape[2], x.shape[3]
    return out_2d.reshape(heads, batch, seq, dim).permute(1, 0, 2, 3).contiguous()


@torch.library.custom_op("rl_kernel::rope_apply_sm90", mutates_args=())
def _rope_apply_sm90(x: Tensor, cos: Tensor, sin: Tensor, direction: float) -> Tensor:
    # Keep the extension call opaque to Dynamo and Inductor.
    return _C.rope_apply_sm90(x, cos, sin, direction)


@_rope_apply_sm90.register_fake
def _rope_apply_sm90_fake(x: Tensor, cos: Tensor, sin: Tensor, direction: float) -> Tensor:
    return torch.empty_like(x)


def _unit_stride(x: Tensor) -> Tensor:
    """``x`` for the token-major kernels: rows may have a stride, the values in them may not."""
    return x if x.stride(-1) == 1 else x.contiguous()


@torch.library.custom_op("rl_kernel::rope_apply_token_major_sm90", mutates_args=())
def _rope_apply_token_major_sm90(
    query: Tensor,
    key: Tensor,
    positions: Tensor,
    cos: Tensor,
    sin: Tensor,
    head_dim: int,
    direction: float,
) -> tuple[Tensor, Tensor]:
    # Keep the extension call opaque to Dynamo and Inductor.
    return _C.rope_apply_token_major_sm90(
        _unit_stride(query),
        _unit_stride(key),
        _unit_stride(positions),
        cos,
        sin,
        head_dim,
        direction,
    )


@_rope_apply_token_major_sm90.register_fake
def _rope_apply_token_major_sm90_fake(
    query: Tensor,
    key: Tensor,
    positions: Tensor,
    cos: Tensor,
    sin: Tensor,
    head_dim: int,
    direction: float,
) -> tuple[Tensor, Tensor]:
    return tuple(torch.empty(x.shape, dtype=x.dtype, device=x.device) for x in (query, key))


def _launch_qk_norm_rope(
    query: Tensor,
    key: Tensor,
    query_weight: Tensor,
    key_weight: Tensor,
    positions: Tensor,
    cos: Tensor,
    sin: Tensor,
    query_eps: float,
    key_eps: float,
) -> tuple[Tensor, Tensor]:
    return _C.qk_norm_rope_token_major_sm90(
        _unit_stride(query),
        _unit_stride(key),
        query_weight,
        key_weight,
        _unit_stride(positions),
        cos,
        sin,
        query_eps,
        key_eps,
    )


@torch.library.custom_op("rl_kernel::qk_norm_rope_token_major_sm90", mutates_args=())
def _qk_norm_rope_token_major_sm90(
    query: Tensor,
    key: Tensor,
    query_weight: Tensor,
    key_weight: Tensor,
    positions: Tensor,
    cos: Tensor,
    sin: Tensor,
    query_eps: float,
    key_eps: float,
) -> tuple[Tensor, Tensor]:
    return _launch_qk_norm_rope(
        query, key, query_weight, key_weight, positions, cos, sin, query_eps, key_eps
    )


@_qk_norm_rope_token_major_sm90.register_fake
def _qk_norm_rope_token_major_sm90_fake(
    query: Tensor,
    key: Tensor,
    query_weight: Tensor,
    key_weight: Tensor,
    positions: Tensor,
    cos: Tensor,
    sin: Tensor,
    query_eps: float,
    key_eps: float,
) -> tuple[Tensor, Tensor]:
    return tuple(torch.empty(x.shape, dtype=x.dtype, device=x.device) for x in (query, key))


def _rope_apply(x: Tensor, cos: Tensor, sin: Tensor, sin_sign: float) -> Tensor:
    if torch.version.hip is not None:
        return _C.deterministic_rope_apply_rocm(x, cos, sin, sin_sign)
    return _rope_apply_sm90(x, cos, sin, sin_sign)


class _RoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        ctx.save_for_backward(cos, sin)
        return _rope_apply(x, cos, sin, 1.0)

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        cos, sin = ctx.saved_tensors
        return _rope_apply(grad_out.contiguous(), cos, sin, -1.0), None, None


class _TokenMajorRoPEFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, positions: Tensor, cos: Tensor, sin: Tensor, head_dim: int):
        x, positions = _unit_stride(x), _unit_stride(positions)
        ctx.save_for_backward(positions, cos, sin)
        ctx.head_dim = head_dim
        return _C.rope_apply_token_major_sm90(x, None, positions, cos, sin, head_dim, 1.0)[0]

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        grad = _C.rope_apply_token_major_sm90(
            grad_out.contiguous(), None, *ctx.saved_tensors, ctx.head_dim, -1.0
        )[0]
        return grad, None, None, None, None


def _rotate_positions(x: Tensor, positions: Tensor, theta: float) -> Tensor:
    # Leave the layout operations in autograd so both table sources share
    # the same inverse rotation, including the batched head permutation.
    rows, cos, sin = _rope_table(x, positions, theta)
    return _restore_rope(_RoPEFunction.apply(rows, cos, sin), x, positions)


def _is_hopper(device: torch.device) -> bool:
    try:
        return torch.cuda.get_device_capability(device)[0] == 9
    except Exception:
        return False


def sm90_rope_available() -> bool:
    return _EXT_AVAILABLE and all(
        hasattr(_C, name) for name in ("rope_apply_sm90", "rope_apply_token_major_sm90")
    )


class RoPESM90Op:
    """Custom CUDA RoPE op for SM90 (GPT-NeoX rotate-half), differentiable w.r.t. ``x``.

    Qwen3 defaults: theta=1e6, head_dim=128, full-dimension rotation. cos/sin are
    computed in fp32 from ``positions`` and ``theta`` (matching the reference); the
    rotation runs in the precompiled ``_C.rope_apply_sm90`` CUDA kernel.

    ``rotate`` and ``rotate_pair`` give the same bits on the frameworks' own
    ``[tokens, heads * head_dim]`` layout. They read a cos/sin table that the
    caller builds once, so one call is one kernel.
    """

    op_class = "elementwise"
    norm_head_dim = 128

    def __init__(self) -> None:
        self._norm_matches: dict[tuple[torch.device, torch.dtype], bool] = {}
        if not sm90_rope_available():
            raise RuntimeError(
                "CUDA RoPE kernels 'rope_apply[_token_major]_sm90' are not compiled into _C. "
                "Rebuild the extension with 'KERNEL_ALIGN_FORCE_SM90=1 pip install -e .'."
            )
        logger.info("Successfully linked to precompiled _C.rope_apply_sm90 kernel.")

    def __call__(self, x: Tensor, positions: Tensor, *, theta: float = 1_000_000.0) -> Tensor:
        return self.forward(x, positions, theta=theta)

    def forward(self, x: Tensor, positions: Tensor, *, theta: float = 1_000_000.0) -> Tensor:
        self._check_device(x)
        return _rotate_positions(x, positions, theta)

    def forward_from_freqs(self, x: Tensor, angles: Tensor) -> Tensor:
        """Use supplied FP32 NeoX angles [tokens, D/2] for [heads, tokens, D]."""
        self._check_device(x)
        if (
            x.ndim != 3
            or x.numel() == 0
            or x.shape[-1] % 2
            or angles.shape != (x.shape[1], x.shape[2] // 2)
            or angles.device != x.device
            or angles.dtype != torch.float32
            or angles.requires_grad
        ):
            raise ValueError("expected one fixed FP32 half-width angle row per token")
        rows = x.contiguous().view(-1, x.shape[-1])
        angles = angles.contiguous()
        return _RoPEFunction.apply(rows, angles.cos(), angles.sin()).view_as(x)

    @staticmethod
    def position_table(
        rows: int, head_dim: int, *, theta: float, device: torch.device
    ) -> tuple[Tensor, Tensor]:
        """FP32 cos/sin of positions ``0 .. rows - 1``, the values ``forward`` computes."""
        if rows <= 0 or head_dim <= 0 or head_dim % 2:
            raise ValueError("RoPE table needs positive rows and a positive even head_dim")
        positions = torch.arange(rows, dtype=torch.int64, device=device)
        return _build_cos_sin(positions, head_dim // 2, float(theta), device)

    def rotate(
        self, x: Tensor, positions: Tensor, cos: Tensor, sin: Tensor, *, head_dim: int
    ) -> Tensor:
        """Differentiable rotation of ``[tokens, heads * head_dim]`` by table row."""
        self._check_device(x)
        return _TokenMajorRoPEFunction.apply(x, positions, cos, sin, head_dim)

    def rotate_pair(
        self,
        query: Tensor,
        key: Tensor,
        positions: Tensor,
        cos: Tensor,
        sin: Tensor,
        *,
        head_dim: int,
    ) -> tuple[Tensor, Tensor]:
        """Rotate rollout Q and K in one launch. Positions outside the table give NaN."""
        self._check_device(query)
        return _rope_apply_token_major_sm90(query, key, positions, cos, sin, head_dim, 1.0)

    def normalize_and_rotate_pair(
        self,
        query: Tensor,
        key: Tensor,
        query_weight: Tensor,
        key_weight: Tensor,
        positions: Tensor,
        cos: Tensor,
        sin: Tensor,
        *,
        query_eps: float,
        key_eps: float,
    ) -> tuple[Tensor, Tensor]:
        """Per-head RMSNorm of rollout Q and K, then ``rotate_pair``, in one launch.

        Heads are ``norm_head_dim`` wide. The bits are those of ``F.rms_norm`` and
        ``rotate_pair`` if :meth:`norm_matches_torch` is true for the device and dtype.
        """
        self._check_device(query)
        tensors = (query, key, query_weight, key_weight, positions, cos, sin)
        if direct_call_allowed(*tensors):
            with eager_body():
                return _launch_qk_norm_rope(*tensors, query_eps, key_eps)
        return _qk_norm_rope_token_major_sm90(*tensors, query_eps, key_eps)

    def norm_matches_torch(self, device: torch.device, dtype: torch.dtype) -> bool:
        """Whether the fused kernel has the bits of the separate operators here.

        The kernel repeats the operations of PyTorch's RMSNorm kernel, which other
        PyTorch versions may change. Rows of ``dtype`` take the path of the real calls.
        FP32 rows also have to match: they show a difference in the last bit, which a
        BF16 output would mostly hide. Checked once per device and dtype, outside graph
        capture.
        """
        if not hasattr(_C, "qk_norm_rope_token_major_sm90"):
            return False
        checked = dict.fromkeys((dtype, torch.float32))
        for probe in checked:
            if (device, probe) not in self._norm_matches:
                self._norm_matches[device, probe] = self._compare_with_torch_norm(device, probe)
                if not self._norm_matches[device, probe]:
                    logger.warning(
                        "The fused QK-Norm and RoPE kernel does not match F.rms_norm of PyTorch %s "
                        "bit for bit for %s on %s; the separate strict operators stay in use.",
                        torch.__version__,
                        probe,
                        device,
                    )
        return all(self._norm_matches[device, probe] for probe in checked)

    def _compare_with_torch_norm(self, device: torch.device, dtype: torch.dtype) -> bool:
        dim, tokens, eps = self.norm_head_dim, 256, 1e-6
        generator = torch.Generator(device=device).manual_seed(0)

        def random(*shape: int) -> Tensor:
            values = torch.randn(*shape, device=device, dtype=torch.float32, generator=generator)
            return values.to(dtype)

        with torch.inference_mode():
            rows = (random(tokens, 2 * dim), random(tokens, dim))
            weights = (random(dim), random(dim))
            positions = torch.arange(tokens, device=device)
            cos, sin = self.position_table(tokens, dim, theta=1_000_000.0, device=device)
            query, key = (
                torch.nn.functional.rms_norm(x.view(tokens, -1, dim), (dim,), w, eps).view_as(x)
                for x, w in zip(rows, weights, strict=True)
            )
            expected = self.rotate_pair(query, key, positions, cos, sin, head_dim=dim)
            actual = self.normalize_and_rotate_pair(
                *rows, *weights, positions, cos, sin, query_eps=eps, key_eps=eps
            )
            # torch.equal compares values, and no value here is NaN or a zero of either sign.
            return all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))

    @staticmethod
    def _check_device(x: Tensor) -> None:
        if x.device.type != "cuda":
            raise RuntimeError(f"RoPESM90Op requires a CUDA tensor, got device '{x.device}'.")
        if not _is_hopper(x.device):
            raise RuntimeError(
                "RoPESM90Op requires Hopper (SM90) CUDA; "
                f"got compute capability {torch.cuda.get_device_capability(x.device)}"
            )


class RocmDeterministicRoPEOp:
    """Precompiled HIP RoPE path shared by ROCm training and rollout."""

    backend_id = "rlkernel.rocm.deterministic_rope"
    op_class = "elementwise"
    fallback = False

    def __init__(self) -> None:
        if torch.version.hip is None:
            raise RuntimeError("RocmDeterministicRoPEOp requires a ROCm PyTorch build")
        if not _EXT_AVAILABLE or not hasattr(_C, "deterministic_rope_apply_rocm"):
            raise RuntimeError(
                "ROCm deterministic RoPE is unavailable; rebuild rl_engine._C for ROCm"
            )

    def __call__(self, x: Tensor, positions: Tensor, *, theta: float = 1_000_000.0) -> Tensor:
        return self.forward(x, positions, theta=theta)

    def forward(self, x: Tensor, positions: Tensor, *, theta: float = 1_000_000.0) -> Tensor:
        if not x.is_cuda:
            raise RuntimeError("ROCm deterministic RoPE requires a GPU tensor")
        if x.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("ROCm deterministic RoPE requires FP16 or BF16")
        return _rotate_positions(x, positions, theta)


__all__ = ["RoPESM90Op", "RocmDeterministicRoPEOp", "sm90_rope_available"]
