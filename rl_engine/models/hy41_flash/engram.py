# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Hy4.1-flash Engram prime-hash lookup (18a) & 4-stream iHC injection (18b) (RFC #1408 item 18).

Matches upstream ``HYV4FlashEngramLayer`` (Transformers #50903 ``aac86b4686cb``)
and vLLM ``hy_v4_flash/common/{engram,engram_ops}.py`` while remaining strictly
isolated from DeepSeek V4.1 Engram:

- **18a (Hash & Host-Offload Lookup)**:
  - Preserves 1-based ``engram_layer_ids = (2, 12, 22, 32)`` for hashing
    (``np.random.default_rng(seed + 10007 * layer_id_1based)``) and maps ONCE
    to 0-based decoder layer indices ``{1, 11, 21, 31}`` (rejecting double
    decrement or out-of-range layer IDs).
  - Bigram & trigram 8-head prime hashing (16 hash heads total, 96 dim/head ->
    1,536 combined Engram width) with chunk lookback preservation and strict
    sample-boundary reset (:class:`Hy41EngramHashState`).
  - Frozen :class:`Hy41EngramEmbedding` supporting both GPU storage and CPU
    pinned-memory host offload with 0-bit lookup parity.
- **18b (4-Stream iHC Gated Injection & ``ple_mask`` Zeroing)**:
  - Deterministic projections ``value_proj`` (``1536 -> 3072``) and 4
    ``key_projs`` (``1536 -> 3072``) via SM90 ``det_gemm`` / canonical K-tree
    ``_triton_tree_gemm``.
  - Deterministic Triton 4-stream gated injection with ``unified_pre_gamma``,
    ``unified_per_hc_scales``, and strict ``~ple_mask`` passthrough / zero
    Engram gradient leakage.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from rl_engine.backends.cuda.gemm.det_gemm import (
    det_gemm_backend,
    det_gemm_linear,
    det_gemm_linear_input_gradient,
    det_gemm_linear_weight_gradient,
)
from rl_engine.backends.extension import _C, _EXT_AVAILABLE
from rl_engine.backends.shared.triton.gemm.det_gemm import _TRITON_AVAILABLE as _TREE_TRITON
from rl_engine.backends.shared.triton.gemm.det_gemm import _triton_tree_gemm
from rl_engine.backends.shared.triton.hy41_flash.engram import (
    INJECT_BWD_REDUCE_KERNEL_ID,
    INJECT_BWD_STREAM_KERNEL_ID,
    INJECT_BWD_VAL_KERNEL_ID,
    LOOKUP_NORM_BWD_KERNEL_ID,
    engram_inject_backward_triton,
    engram_inject_forward_triton,
    engram_per_head_rmsnorm_backward_triton,
    engram_per_head_rmsnorm_triton,
    engram_reduce_rows_triton,
)
from rl_engine.ops.autograd.backward_runtime import record_backward

CONTRACT = "hy41-engram-lookup-injection-v1"
HY41_ENGRAM_LAYER_IDS_1BASED = (2, 12, 22, 32)
HY41_ENGRAM_LAYER_INDICES_0BASED = (1, 11, 21, 31)
HY41_HIDDEN_SIZE = 3072
HY41_HC_MULT = 4
HY41_NGRAM_SIZE = 3
HY41_HEADS_PER_NGRAM = 8
HY41_EMBED_DIM_PER_NGRAM = 768
HY41_ENGRAM_HEAD_DIM = HY41_EMBED_DIM_PER_NGRAM // HY41_HEADS_PER_NGRAM  # 96
HY41_ENGRAM_WIDTH = (HY41_NGRAM_SIZE - 1) * HY41_EMBED_DIM_PER_NGRAM  # 1536
HY41_PAD_TOKEN_ID = 120002
HY41_RMSNORM_EPS = float(torch.finfo(torch.float32).eps)
_INTEGER_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _require_int_tensor(t: Tensor, name: str) -> None:
    if t.dtype not in _INTEGER_DTYPES:
        raise TypeError(f"{name} must have an integer dtype, got {t.dtype}")


def map_engram_layer_id_1based_to_0based(
    layer_id_1based: int,
    *,
    declared_1based_ids: Sequence[int] = HY41_ENGRAM_LAYER_IDS_1BASED,
) -> int:
    """Map a 1-based Engram ``layer_id`` (e.g. 2, 12, 22, 32) once to 0-based index."""
    if not isinstance(layer_id_1based, int) or isinstance(layer_id_1based, bool):
        raise TypeError(f"layer_id_1based must be an int, got {type(layer_id_1based).__name__}")
    allowed = tuple(int(v) for v in declared_1based_ids)
    if layer_id_1based not in allowed:
        if (layer_id_1based + 1) in allowed:
            raise ValueError(
                f"layer_id={layer_id_1based} looks already 0-based (double decrement); "
                f"pass 1-based layer_id from {allowed}"
            )
        raise ValueError(
            f"layer_id_1based={layer_id_1based} is not in declared Engram layers {allowed}"
        )
    return layer_id_1based - 1


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n in (2, 3):
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    d = 5
    while d * d <= n:
        if n % d == 0 or n % (d + 2) == 0:
            return False
        d += 6
    return True


def draw_hy41_hash_multipliers(
    layer_id_1based: int,
    compressed_vocab_size: int,
    *,
    ngram_size: int = HY41_NGRAM_SIZE,
    seed: int = 0,
    declared_1based_ids: Sequence[int] = HY41_ENGRAM_LAYER_IDS_1BASED,
) -> Tensor:
    """Draw odd int64 multipliers matching ``HYV4FlashEngramLayer.draw_hash_multipliers``."""
    map_engram_layer_id_1based_to_0based(layer_id_1based, declared_1based_ids=declared_1based_ids)
    if compressed_vocab_size <= 0:
        raise ValueError(f"compressed_vocab_size must be > 0, got {compressed_vocab_size}")
    if ngram_size < 2:
        raise ValueError(f"ngram_size must be >= 2, got {ngram_size}")
    half_bound = max(1, (np.iinfo(np.int64).max // int(compressed_vocab_size)) // 2)
    gen = np.random.default_rng(int(seed) + 10007 * int(layer_id_1based))
    drawn = gen.integers(0, half_bound, size=int(ngram_size), dtype=np.int64)
    return torch.tensor((drawn * 2 + 1).tolist(), dtype=torch.int64)


@dataclass(frozen=True)
class Hy41EngramConfig:
    """Configuration for a single Hy4.1-flash Engram layer."""

    layer_id_1based: int = 2
    head_vocab_sizes: tuple[int, ...] = ()
    hidden_size: int = HY41_HIDDEN_SIZE
    hc_mult: int = HY41_HC_MULT
    ngram_size: int = HY41_NGRAM_SIZE
    heads_per_ngram: int = HY41_HEADS_PER_NGRAM
    embed_dim_per_ngram: int = HY41_EMBED_DIM_PER_NGRAM
    pad_token_id: int = HY41_PAD_TOKEN_ID
    seed: int = 0
    rms_norm_eps: float = HY41_RMSNORM_EPS
    declared_1based_ids: tuple[int, ...] = HY41_ENGRAM_LAYER_IDS_1BASED

    def __post_init__(self) -> None:
        map_engram_layer_id_1based_to_0based(
            self.layer_id_1based, declared_1based_ids=self.declared_1based_ids
        )
        num_heads = (self.ngram_size - 1) * self.heads_per_ngram
        if len(self.head_vocab_sizes) != num_heads:
            raise ValueError(
                f"head_vocab_sizes must have {num_heads} prime moduli, "
                f"got {len(self.head_vocab_sizes)}"
            )
        for idx, p in enumerate(self.head_vocab_sizes):
            if not _is_prime(int(p)):
                raise ValueError(f"head_vocab_sizes[{idx}]={p} is not prime")
        if self.embed_dim_per_ngram % self.heads_per_ngram != 0:
            raise ValueError("embed_dim_per_ngram must be divisible by heads_per_ngram")

    @property
    def layer_index_0based(self) -> int:
        return self.layer_id_1based - 1

    @property
    def num_hash_heads(self) -> int:
        return len(self.head_vocab_sizes)

    @property
    def head_dim(self) -> int:
        return self.embed_dim_per_ngram // self.heads_per_ngram

    @property
    def engram_width(self) -> int:
        return (self.ngram_size - 1) * self.embed_dim_per_ngram


class Hy41EngramHashState:
    """Stateful chunked N-gram window builder with strict sample-boundary reset (18a).

    Preserves the last ``ngram_size - 1`` (2) raw token IDs per sample across chunks so
    chunked prefill / decode produces bit-for-bit identical N-gram windows and hash
    buckets as full-sequence hashing, matching Transformers #50903 ``build_ngram_tokens``
    and vLLM ``ngram_hashes``. ``pad_token_id`` is used only before the start of a
    sequence (sample boundary / reset) and for negative token IDs; masking skipped
    tokens themselves stays with ``ple_mask``.
    """

    def __init__(
        self,
        num_seqs: int,
        *,
        ngram_size: int = HY41_NGRAM_SIZE,
        pad_token_id: int = HY41_PAD_TOKEN_ID,
        skip_token_ids: Sequence[int] = (),
    ) -> None:
        if num_seqs < 1:
            raise ValueError(f"num_seqs must be >= 1, got {num_seqs}")
        if ngram_size < 2:
            raise ValueError(f"ngram_size must be >= 2, got {ngram_size}")
        self.num_seqs = int(num_seqs)
        self.ngram_size = int(ngram_size)
        self.lookback_depth = self.ngram_size - 1
        self.pad_token_id = int(pad_token_id)
        # Retained for caller compatibility (e.g. constructing ple_mask); skipped/pad tokens
        # stay as raw IDs in lookback history to match Transformers #50903 & vLLM.
        self.skip_set = frozenset([self.pad_token_id, *(int(v) for v in skip_token_ids)])
        self.reset()

    def reset(self, seq_idx: int | None = None) -> None:
        if seq_idx is None:
            self._history = [
                [self.pad_token_id] * self.lookback_depth for _ in range(self.num_seqs)
            ]
        else:
            self._history[seq_idx] = [self.pad_token_id] * self.lookback_depth

    def build_windows(
        self,
        token_ids: Tensor,
        *,
        cu_seqlens: Sequence[int] | None = None,
    ) -> Tensor:
        """Build ``[T, ngram_size]`` int64 windows ``[tok(t), tok(t-1), ...]`` and advance state."""
        _require_int_tensor(token_ids, "token_ids")
        if token_ids.ndim != 1:
            raise ValueError(f"token_ids must be 1-D [T], got {tuple(token_ids.shape)}")
        t_total = int(token_ids.shape[0])
        if cu_seqlens is None:
            if self.num_seqs != 1:
                raise ValueError("cu_seqlens is required when num_seqs > 1")
            cu = [0, t_total]
        else:
            cu = [int(v) for v in cu_seqlens]
            if len(cu) - 1 != self.num_seqs or cu[0] != 0 or cu[-1] != t_total:
                raise ValueError(
                    f"invalid cu_seqlens={cu} for num_seqs={self.num_seqs}, T={t_total}"
                )

        raw_list = token_ids.detach().cpu().tolist()
        windows: list[list[int]] = []
        for r in range(self.num_seqs):
            s0, s1 = cu[r], cu[r + 1]
            hist = list(self._history[r])  # [tok(-1), tok(-2), ...] most-recent first
            for tok in raw_list[s0:s1]:
                cur = self.pad_token_id if tok < 0 else tok
                windows.append([cur, *hist])
                hist = [cur, *hist[:-1]]
            self._history[r] = hist
        if not windows:
            return torch.empty((0, self.ngram_size), dtype=torch.int64, device=token_ids.device)
        return torch.tensor(windows, dtype=torch.int64, device=token_ids.device)


def compute_hy41_engram_hashes(
    ngram_windows: Tensor,
    *,
    lookup_table: Tensor,
    multipliers: Tensor,
    head_vocab_sizes: Tensor,
    heads_per_ngram: int = HY41_HEADS_PER_NGRAM,
    pad_token_id: int = HY41_PAD_TOKEN_ID,
) -> Tensor:
    """Compute ``[T, num_hash_heads]`` per-head prime hash buckets (matching ``hash_ngrams``)."""
    _require_int_tensor(ngram_windows, "ngram_windows")
    if ngram_windows.ndim != 2:
        raise ValueError(
            f"ngram_windows must be 2-D [T, ngram_size], got {tuple(ngram_windows.shape)}"
        )
    t_size, ngram_size = ngram_windows.shape
    if multipliers.shape != (ngram_size,):
        raise ValueError(f"multipliers shape {tuple(multipliers.shape)} != ({ngram_size},)")
    dev = ngram_windows.device
    lt = lookup_table.to(device=dev, dtype=torch.int64)
    mult = multipliers.to(device=dev, dtype=torch.int64)
    moduli_all = head_vocab_sizes.to(device=dev, dtype=torch.int64)
    table_size = int(lt.shape[0])
    pad_compressed = lt[min(max(int(pad_token_id), 0), table_size - 1)]

    ids = ngram_windows.to(torch.int64)
    in_range = (ids >= 0) & (ids < table_size)
    compressed = torch.where(in_range, lt[ids.clamp(0, table_size - 1)], pad_compressed)
    mixed = compressed * mult[None, :]

    parts: list[Tensor] = []
    for order in range(2, ngram_size + 1):
        mix = mixed[:, 0]
        for off in range(1, order):
            mix = torch.bitwise_xor(mix, mixed[:, off])
        start = (order - 2) * heads_per_ngram
        moduli = moduli_all[start : start + heads_per_ngram]
        parts.append(torch.remainder(mix.unsqueeze(-1), moduli[None, :]))
    return torch.cat(parts, dim=-1)


class Hy41EngramEmbedding(nn.Module):
    """Frozen multi-head Engram embedding table supporting GPU or CPU pinned host offload (18a)."""

    def __init__(
        self,
        head_vocab_sizes: Sequence[int],
        head_dim: int = HY41_ENGRAM_HEAD_DIM,
        *,
        dtype: torch.dtype = torch.bfloat16,
        host_offload: bool = False,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.head_vocab_sizes = tuple(int(v) for v in head_vocab_sizes)
        self.head_dim = int(head_dim)
        self.host_offload = bool(host_offload)
        total_rows = sum(self.head_vocab_sizes)
        offsets = [0]
        for v in self.head_vocab_sizes[:-1]:
            offsets.append(offsets[-1] + v)
        if self.host_offload:
            weight_data = torch.zeros((total_rows, self.head_dim), dtype=dtype, device="cpu")
            if torch.cuda.is_available():
                weight_data = weight_data.pin_memory()
        else:
            weight_data = torch.zeros((total_rows, self.head_dim), dtype=dtype, device=device)
        buf_device = weight_data.device
        self.register_buffer(
            "offsets",
            torch.tensor(offsets, dtype=torch.int64, device=buf_device),
            persistent=False,
        )
        self.register_buffer(
            "head_vocab_sizes_tensor",
            torch.tensor(self.head_vocab_sizes, dtype=torch.int64, device=buf_device),
            persistent=False,
        )
        self.weight = nn.Parameter(weight_data, requires_grad=False)

    def forward(self, hash_ids: Tensor) -> Tensor:
        """Gather ``[T, num_heads, head_dim]`` on table device, returning on ``hash_ids.device``.

        Public OOB contract (matching upstream vLLM ``engram_ops.py``): any hash ID outside
        ``[0, head_vocab_sizes[h])`` (negative or ``>= head_vocab_sizes[h]``) is treated as
        invalid/padded and mapped deterministically to an all-zero embedding vector without
        cross-head reads or out-of-bounds memory access.
        """
        _require_int_tensor(hash_ids, "hash_ids")
        if hash_ids.ndim != 2 or hash_ids.shape[1] != len(self.head_vocab_sizes):
            raise ValueError(
                f"hash_ids must be [T, {len(self.head_vocab_sizes)}], got {tuple(hash_ids.shape)}"
            )
        target_device = hash_ids.device
        table_device = self.weight.device
        offsets = self.offsets.to(device=table_device)
        head_sizes = self.head_vocab_sizes_tensor.to(device=table_device)
        local_ids = hash_ids.detach().to(device=table_device, dtype=torch.int64)
        valid = (local_ids >= 0) & (local_ids < head_sizes[None, :])
        safe_local = torch.where(valid, local_ids, torch.zeros_like(local_ids))
        flat_idx = safe_local + offsets[None, :]
        gathered = F.embedding(flat_idx, self.weight)
        gathered = gathered.masked_fill(~valid.unsqueeze(-1), 0.0)
        return gathered.to(device=target_device, non_blocking=self.host_offload)


def _sm90_det_gemm_ready(device: torch.device | None = None) -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    if torch.cuda.get_device_capability(device)[0] != 9:
        return False
    if det_gemm_backend() == "cublaslt_nosplitk":
        return True
    marker = getattr(_C, "det_gemm_sm90_compiled", None)
    return bool(_EXT_AVAILABLE and callable(marker) and marker())


def _safe_tree_gemm(a: Tensor, b: Tensor) -> Tensor:
    m_size, n_size = a.shape[0], b.shape[1]
    max_elems = 32768 * 256
    if m_size * n_size <= max_elems or n_size == 0:
        return _triton_tree_gemm(a, b)
    chunk_m = max(1, max_elems // n_size)
    return torch.cat(
        [_triton_tree_gemm(a[s : s + chunk_m].contiguous(), b) for s in range(0, m_size, chunk_m)],
        dim=0,
    )


class _DetLinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_2d: Tensor, weight: Tensor, bias: Tensor | None, use_sm90: bool) -> Tensor:
        with torch.amp.autocast(device_type="cuda", enabled=False):
            xc = x_2d.detach().contiguous()
            wc = weight.detach().contiguous()
            out = det_gemm_linear(xc, wc) if use_sm90 else _safe_tree_gemm(xc, wc.t().contiguous())
            if bias is not None:
                out = (out.float() + bias.detach().float()).to(out.dtype)
        ctx.save_for_backward(xc, wc)
        ctx.use_sm90 = bool(use_sm90)
        ctx.has_bias = bias is not None
        ctx.bias_dtype = None if bias is None else bias.dtype
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor | None):
        if grad_out is None:
            return None, None, None, None
        xc, wc = ctx.saved_tensors
        with torch.amp.autocast(device_type="cuda", enabled=False):
            dy = grad_out.to(xc.dtype).contiguous()
            dx = dw = db = None
            if ctx.needs_input_grad[0]:
                dx = (
                    det_gemm_linear_input_gradient(dy, wc)
                    if ctx.use_sm90
                    else _safe_tree_gemm(dy, wc)
                )
            if ctx.needs_input_grad[1]:
                dw = (
                    det_gemm_linear_weight_gradient(xc, dy)
                    if ctx.use_sm90
                    else _safe_tree_gemm(dy.t().contiguous(), xc)
                )
            if ctx.has_bias and ctx.needs_input_grad[2]:
                assert ctx.bias_dtype is not None
                db = engram_reduce_rows_triton(dy, ctx.bias_dtype)
        return dx, dw, db, None


def _det_linear(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    use_sm90 = _sm90_det_gemm_ready(x.device)
    if not use_sm90 and not _TREE_TRITON:
        raise RuntimeError("Engram projections require SM90 det_gemm or Triton K-tree GEMM")
    return _DetLinearFn.apply(x, weight, bias, use_sm90)


class _Hy41EngramPerHeadRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: Tensor, gamma: Tensor, eps: float) -> Tensor:
        with torch.amp.autocast(device_type="cuda", enabled=False):
            out = engram_per_head_rmsnorm_triton(x.detach(), gamma.detach(), eps=eps)
        ctx.save_for_backward(x.detach(), gamma.detach())
        ctx.eps = float(eps)
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor | None):
        need_x = ctx.needs_input_grad[0]
        need_g = ctx.needs_input_grad[1]
        if grad_out is None or not (need_x or need_g):
            return None, None, None
        x, gamma = ctx.saved_tensors
        with torch.amp.autocast(device_type="cuda", enabled=False):
            dx, dgamma = engram_per_head_rmsnorm_backward_triton(
                x, gamma, grad_out, eps=ctx.eps, need_x=need_x, need_gamma=need_g
            )
        t_size, heads = x.shape[:2]
        if t_size > 0 and heads > 0:
            launched = [LOOKUP_NORM_BWD_KERNEL_ID]
            if need_g:
                launched.append(INJECT_BWD_REDUCE_KERNEL_ID)
            record_backward(
                "hy41_engram_per_head_rmsnorm",
                kernel_id="+".join(launched),
                impl="exact_hy41_engram_per_head_rmsnorm_bwd",
                family="triton",
            )
        return dx, dgamma, None


class _Hy41EngramInjectFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: Tensor,
        keys: Tensor,
        value: Tensor,
        norm_key_w: Tensor,
        norm_query_w: Tensor,
        pre_gamma: Tensor,
        hc_scales: Tensor,
        ple_mask: Tensor,
        eps: float,
        add_residual: bool,
    ) -> Tensor:
        out, gates, rstd_v, rstd_k, rstd_q, dot = engram_inject_forward_triton(
            hidden,
            keys,
            value,
            norm_key_w,
            norm_query_w,
            pre_gamma,
            hc_scales,
            ple_mask,
            eps=eps,
            add_residual=add_residual,
        )
        ctx.save_for_backward(
            hidden,
            keys,
            value,
            norm_key_w,
            norm_query_w,
            pre_gamma,
            hc_scales,
            ple_mask,
            gates,
            rstd_v,
            rstd_k,
            rstd_q,
            dot,
        )
        ctx.add_residual = bool(add_residual)
        ctx.set_materialize_grads(False)
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor | None):
        (
            hidden,
            keys,
            value,
            norm_key_w,
            norm_query_w,
            pre_gamma,
            hc_scales,
            ple_mask,
            gates,
            rstd_v,
            rstd_k,
            rstd_q,
            dot,
        ) = ctx.saved_tensors
        (
            need_hidden,
            need_keys,
            need_value,
            need_nkw,
            need_nqw,
            need_pg,
            need_hcs,
        ) = ctx.needs_input_grad[:7]
        if grad_out is None or not (
            need_hidden or need_keys or need_value or need_nkw or need_nqw or need_pg or need_hcs
        ):
            return (None,) * 10
        dh, dk, dv, d_nkw, d_nqw, d_pg, d_hcs = engram_inject_backward_triton(
            hidden,
            keys,
            value,
            norm_key_w,
            norm_query_w,
            pre_gamma,
            hc_scales,
            ple_mask,
            grad_out,
            gates,
            rstd_v,
            rstd_k,
            rstd_q,
            dot,
            add_residual=ctx.add_residual,
            need_hidden=need_hidden,
            need_keys=need_keys,
            need_value=need_value,
            need_norm_key_w=need_nkw,
            need_norm_query_w=need_nqw,
            need_pre_gamma=need_pg,
            need_hc_scales=need_hcs,
        )
        t_size, hc_mult, h_dim = hidden.shape
        need_stream = need_hidden or need_keys or need_nkw or need_nqw or need_hcs
        need_val = need_value or need_pg
        launched = []
        if t_size > 0 and hc_mult > 0 and need_stream:
            launched.append(INJECT_BWD_STREAM_KERNEL_ID)
        if t_size > 0 and need_val:
            launched.append(INJECT_BWD_VAL_KERNEL_ID)
        if (
            t_size > 0
            and h_dim > 0
            and ((hc_mult > 0 and (need_nkw or need_nqw or need_hcs)) or need_pg)
        ):
            launched.append(INJECT_BWD_REDUCE_KERNEL_ID)
        if launched:
            record_backward(
                "hy41_engram_injection",
                kernel_id="+".join(launched),
                impl="exact_hy41_engram_4stream_bwd",
                family="triton",
            )
        return (
            dh,
            dk,
            dv,
            d_nkw,
            d_nqw,
            d_pg,
            d_hcs,
            None,
            None,
            None,
        )


def hy41_engram_4stream_inject(
    hidden_streams: Tensor,
    keys: Tensor,
    value: Tensor,
    norm_key_weight: Tensor,
    norm_query_weight: Tensor,
    unified_pre_gamma: Tensor,
    unified_per_hc_scales: Tensor,
    ple_mask: Tensor,
    *,
    eps: float = HY41_RMSNORM_EPS,
    add_residual: bool = True,
) -> Tensor:
    """Apply deterministic 4-stream Engram gated injection with ``~ple_mask`` zeroing (18b)."""
    if hidden_streams.ndim != 3:
        raise ValueError(
            f"hidden_streams must be 3-D [T, hc_mult, H], got {tuple(hidden_streams.shape)}"
        )
    t_size, hc_mult, h_dim = hidden_streams.shape
    if keys.shape != (t_size, hc_mult, h_dim):
        raise ValueError(f"keys shape {tuple(keys.shape)} != {(t_size, hc_mult, h_dim)}")
    if value.shape != (t_size, h_dim):
        raise ValueError(f"value shape {tuple(value.shape)} != {(t_size, h_dim)}")
    if norm_key_weight.shape != (hc_mult, h_dim):
        raise ValueError(
            f"norm_key_weight shape {tuple(norm_key_weight.shape)} != {(hc_mult, h_dim)}"
        )
    if norm_query_weight.shape != (hc_mult, h_dim):
        raise ValueError(
            f"norm_query_weight shape {tuple(norm_query_weight.shape)} != {(hc_mult, h_dim)}"
        )
    if unified_pre_gamma.shape != (h_dim,):
        raise ValueError(f"unified_pre_gamma shape {tuple(unified_pre_gamma.shape)} != {(h_dim,)}")
    if unified_per_hc_scales.shape != (hc_mult, h_dim):
        raise ValueError(
            f"unified_per_hc_scales shape {tuple(unified_per_hc_scales.shape)} != "
            f"{(hc_mult, h_dim)}"
        )
    if ple_mask.dtype != torch.bool or ple_mask.shape != (t_size,):
        raise ValueError(
            f"ple_mask must be bool[T={t_size}], got {ple_mask.dtype} {ple_mask.shape}"
        )
    if not hidden_streams.is_cuda:
        raise ValueError(f"hidden_streams must be on CUDA, got {hidden_streams.device}")
    for name, tensor in (
        ("keys", keys),
        ("value", value),
        ("norm_key_weight", norm_key_weight),
        ("norm_query_weight", norm_query_weight),
        ("unified_pre_gamma", unified_pre_gamma),
        ("unified_per_hc_scales", unified_per_hc_scales),
        ("ple_mask", ple_mask),
    ):
        if tensor.device != hidden_streams.device:
            raise ValueError(f"{name} must be on {hidden_streams.device}, got {tensor.device}")
    return _Hy41EngramInjectFn.apply(
        hidden_streams,
        keys,
        value,
        norm_key_weight,
        norm_query_weight,
        unified_pre_gamma,
        unified_per_hc_scales,
        ple_mask,
        float(eps),
        bool(add_residual),
    )


def hy41_engram_4stream_inject_reference_fp64(
    hidden_streams: Tensor,
    keys: Tensor,
    value: Tensor,
    norm_key_weight: Tensor,
    norm_query_weight: Tensor,
    unified_pre_gamma: Tensor,
    unified_per_hc_scales: Tensor,
    ple_mask: Tensor,
    *,
    eps: float = HY41_RMSNORM_EPS,
    add_residual: bool = True,
) -> Tensor:
    """Independent FP64 golden for 4-stream Engram gated injection."""
    h_dim = hidden_streams.shape[-1]
    hd = hidden_streams.double()
    kd = keys.double()
    vd = value.double()
    nkw = norm_key_weight.double()
    nqw = norm_query_weight.double()
    pg = unified_pre_gamma.double()
    hcs = unified_per_hc_scales.double()

    def _rms(t: Tensor) -> Tensor:
        return t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + float(eps))

    kn = _rms(kd) * nkw[None, :, :]
    qn = _rms(hd) * nqw[None, :, :]
    dot = (kn * qn).sum(dim=-1) * (h_dim ** (-0.5))
    gate = torch.sigmoid(dot.abs().clamp_min(1e-6).sqrt() * dot.sign()).unsqueeze(-1)
    main_signal = pg[None, :] * _rms(vd)
    delta = (gate + hcs[None, :, :]) * main_signal[:, None, :]
    delta = delta.masked_fill(~ple_mask[:, None, None], 0.0)
    return hd + delta if add_residual else delta


class Hy41EngramLayer(nn.Module):
    """End-to-end Hy4.1-flash Engram layer combining 18a (hash/offload) & 18b (4-stream)."""

    def __init__(
        self,
        config: Hy41EngramConfig,
        lookup_table: Tensor,
        *,
        host_offload: bool = False,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_id_1based = config.layer_id_1based
        self.layer_index_0based = config.layer_index_0based
        self.hc_mult = config.hc_mult
        self.hidden_size = config.hidden_size
        self.engram_width = config.engram_width

        lt = lookup_table.to(dtype=torch.int32).clone()
        compressed_vocab = int(lt.max().item()) + 1
        self.register_buffer("lookup_table", lt.to(device=device), persistent=False)
        self.register_buffer(
            "head_vocab_sizes",
            torch.tensor(config.head_vocab_sizes, dtype=torch.int64, device=device),
            persistent=False,
        )
        self.register_buffer(
            "hash_multipliers",
            draw_hy41_hash_multipliers(
                config.layer_id_1based,
                compressed_vocab,
                ngram_size=config.ngram_size,
                seed=config.seed,
                declared_1based_ids=config.declared_1based_ids,
            ).to(device=device),
            persistent=False,
        )

        self.multi_head_embedding = Hy41EngramEmbedding(
            config.head_vocab_sizes,
            config.head_dim,
            dtype=torch.bfloat16,
            host_offload=host_offload,
            device=device,
        )
        bf16 = dict(dtype=torch.bfloat16, device=device)
        self.lookup_per_head_norm_weights = nn.Parameter(
            torch.ones(config.num_hash_heads, config.head_dim, **bf16)
        )
        self.value_proj_weight = nn.Parameter(
            torch.empty(self.hidden_size, self.engram_width, **bf16)
        )
        self.value_proj_bias = nn.Parameter(torch.zeros(self.hidden_size, **bf16))
        self.key_proj_weights = nn.Parameter(
            torch.empty(self.hc_mult, self.hidden_size, self.engram_width, **bf16)
        )
        self.key_proj_biases = nn.Parameter(torch.zeros(self.hc_mult, self.hidden_size, **bf16))
        self.norm_key_weight = nn.Parameter(torch.ones(self.hc_mult, self.hidden_size, **bf16))
        self.norm_query_weight = nn.Parameter(torch.ones(self.hc_mult, self.hidden_size, **bf16))
        self.unified_pre_gamma = nn.Parameter(torch.ones(self.hidden_size, **bf16))
        self.unified_per_hc_scales = nn.Parameter(
            torch.empty(self.hc_mult, self.hidden_size, **bf16)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            self.lookup_per_head_norm_weights.fill_(1.0)
            self.value_proj_weight.normal_(0.0, 1.0 / math.sqrt(self.engram_width))
            self.value_proj_bias.zero_()
            self.key_proj_weights.normal_(0.0, 1.0 / math.sqrt(self.engram_width))
            self.key_proj_biases.zero_()
            self.norm_key_weight.fill_(1.0)
            self.norm_query_weight.fill_(1.0)
            self.unified_pre_gamma.fill_(1.0)
            self.unified_per_hc_scales.normal_(0.0, 0.05)

    def lookup_features(self, ngram_windows: Tensor) -> Tensor:
        """Run 18a: prime hash -> frozen table gather (GPU or host-offload) -> per-head RMSNorm."""
        hash_ids = compute_hy41_engram_hashes(
            ngram_windows,
            lookup_table=self.lookup_table,
            multipliers=self.hash_multipliers,
            head_vocab_sizes=self.head_vocab_sizes,
            heads_per_ngram=self.config.heads_per_ngram,
            pad_token_id=self.config.pad_token_id,
        )
        raw_emb = self.multi_head_embedding(hash_ids)
        normed = _Hy41EngramPerHeadRMSNormFn.apply(
            raw_emb, self.lookup_per_head_norm_weights, float(self.config.rms_norm_eps)
        )
        return normed.reshape(ngram_windows.shape[0], self.engram_width)

    def forward(
        self,
        hidden_streams: Tensor,
        ngram_windows: Tensor,
        ple_mask: Tensor,
        *,
        add_residual: bool = True,
    ) -> Tensor:
        """Run 18a lookup + 18b deterministic projections & 4-stream iHC gated injection."""
        with torch.amp.autocast(device_type="cuda", enabled=False):
            feats = self.lookup_features(ngram_windows)
            value = _det_linear(feats, self.value_proj_weight, self.value_proj_bias)
            keys = torch.stack(
                [
                    _det_linear(feats, self.key_proj_weights[c], self.key_proj_biases[c])
                    for c in range(self.hc_mult)
                ],
                dim=1,
            )
            return hy41_engram_4stream_inject(
                hidden_streams,
                keys,
                value,
                self.norm_key_weight,
                self.norm_query_weight,
                self.unified_pre_gamma,
                self.unified_per_hc_scales,
                ple_mask,
                eps=self.config.rms_norm_eps,
                add_residual=add_residual,
            )


__all__ = [
    "CONTRACT",
    "HY41_EMBED_DIM_PER_NGRAM",
    "HY41_ENGRAM_HEAD_DIM",
    "HY41_ENGRAM_LAYER_IDS_1BASED",
    "HY41_ENGRAM_LAYER_INDICES_0BASED",
    "HY41_ENGRAM_WIDTH",
    "HY41_HC_MULT",
    "HY41_HEADS_PER_NGRAM",
    "HY41_HIDDEN_SIZE",
    "HY41_NGRAM_SIZE",
    "HY41_PAD_TOKEN_ID",
    "HY41_RMSNORM_EPS",
    "Hy41EngramConfig",
    "Hy41EngramEmbedding",
    "Hy41EngramHashState",
    "Hy41EngramLayer",
    "compute_hy41_engram_hashes",
    "draw_hy41_hash_multipliers",
    "hy41_engram_4stream_inject",
    "hy41_engram_4stream_inject_reference_fp64",
    "map_engram_layer_id_1based_to_0based",
]
