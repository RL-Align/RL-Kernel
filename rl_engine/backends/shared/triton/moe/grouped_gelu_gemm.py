# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Row-independent BF16 grouped GEMM with a GELU epilogue and fused LoRA (RFC #1015 row 20).

Vidu S3 Pro experts are ``256 x (4096 -> 1920 -> 4096)`` with weights stored
``[E, in, out]`` and exact-erf GELU in BF16 between the GEMMs. No grouped GEMM in
RL-Kernel main covers that: ``sm90_fused_moe_mlp.cu`` is SM90-only, MXFP4 and
SwiGLU (dX only). The kernels here extend the Inkling 2 MoE Triton kernels
(``rl_engine/backends/shared/triton/moe/inkling2_moe.py`` on ``test-Inkling``,
INK-56), which already have the properties the strict profile needs:

* one pinned tile configuration (no autotune, no split-K, nothing chosen from the
  row count), so a routed row's bytes depend only on that row and its expert's
  weights: batch size, token order and the load of other experts do not change
  them;
* weight gradients reduce one expert's rows in a fixed order (``BLOCK_R`` chunks
  first to last), no atomics.

Added for Vidu S3 (same tiles, same K order):

* ``activation="gelu"``: the GEMM rounds the FP32 accumulator to BF16 once (the
  pre-activation, kept for the backward) and ATen's own exact-erf GELU kernel runs
  on it, so the result is ``F.gelu`` of the BF16 GEMM output by construction. GELU
  is not fused into the epilogue: Triton links libdevice with flush-to-zero and its
  ``erf`` differs from ATen's ``erff`` on 466 of the 65536 FP32 arguments a BF16
  input produces (denormals and last-bit differences near ``|x| = 3..5``), which
  changes 11 BF16 GELU outputs. The extra elementwise pass costs about one read and
  one write of the ``[rows, 1920]`` activation.
* ``lora=(U, B)``: the LoRA rank continues the K loop on the same accumulator,
  ``acc = X @ W[e] (K steps) + U @ B[e] (rank steps)``, then one cast, so the
  unmerged adapter adds no extra rounding to the base output.
* ``scale``: the epilogue multiplies the accumulator by an FP32 scalar before the
  cast (``U = bf16(fp32(X @ A[e]) * scale)``).
* :func:`gelu_backward`: ATen's exact-GELU backward kernel (same reason).

Arithmetic contract id: :data:`ARITHMETIC_CONTRACT`. Kernels use TMA tensor
descriptors and tcgen05/wgmma via ``tl.dot`` (SM90+). On SM100 the routed gather is
a TMA gather and the persistent loop is warp specialised; on SM90 the gather is an
``index_select`` and the loop runs with 8 warps. The tiles and the K order are the
same on both, but the MMA instructions differ, so SM90 and SM100 bytes are not
claimed equal.
"""

from __future__ import annotations

import functools
import threading
from typing import Literal, overload

import torch

try:
    import triton
    import triton.language as tl
    from triton.tools.tensor_descriptor import TensorDescriptor

    _TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU-only installs
    _TRITON_AVAILABLE = False

BLOCK_M = 128
BLOCK_N = 256
SPLIT_BLOCK_N = 128  # hi/mid/lo split: three MMAs per step (tensor memory / shared memory)
MIN_BLOCK_N = 32
BLOCK_K = 64
GROUP_M = 8
GEMM_NUM_WARPS = 4
SM90_NUM_WARPS = 8
GEMM_NUM_STAGES = 4
LORA_NUM_STAGES = 2
SPLIT_NUM_STAGES = 2
WGRAD_BLOCK_N = 128
WGRAD_BLOCK_K = 256
WGRAD_BLOCK_R = 32
WGRAD_NUM_WARPS = 4
WGRAD_NUM_STAGES = 4
DENSE_CHUNK_ROWS = 1024
DENSE_MAX_CHUNKS = 64
DENSE_TARGET_PROGRAMS = 1024
ELEMWISE_BLOCK = 1024

ARITHMETIC_CONTRACT = (
    "vidu-s3-grouped-gelu-gemm-v1:"
    "bf16-mma-fp32-acc-sequential-k,no-splitk,no-autotune,"
    f"gemm-bm{BLOCK_M}-bn{BLOCK_N}-bk{BLOCK_K};"
    "lora=rank-continues-k-on-same-acc,u=bf16(acc*scale);"
    "gelu=bf16(acc)->aten.gelu(erf),gelu_bwd=aten.gelu_backward;"
    "lora-on-sm100=no-warp-specialize;"
    f"wgrad=fixed-row-order-br{WGRAD_BLOCK_R},"
    f"dense-chunks>={DENSE_CHUNK_ROWS}rows-to-{DENSE_TARGET_PROGRAMS}programs-in-order;"
    "split=bn128;narrow-n=bn-next-pow2>=32;split=presplit-hi-mid-lo,lo-mid-hi-order;"
    "sm90=warps8,gather-via-index_select"
)


def _require_triton() -> None:
    if not _TRITON_AVAILABLE:
        raise RuntimeError("Triton is required for the Vidu S3 grouped GEMM")


@functools.lru_cache(maxsize=None)
def _device_info(device_index: int) -> tuple[bool, int, int]:
    """(SM100 path, SM count, GEMM warps) of one device."""
    props = torch.cuda.get_device_properties(device_index)
    sm100 = props.major >= 10
    return sm100, props.multi_processor_count, GEMM_NUM_WARPS if sm100 else SM90_NUM_WARPS


def _is_sm100(device: torch.device) -> bool:
    return _device_info(device.index or 0)[0]


def _tma_rows(t: torch.Tensor) -> bool:
    return (
        t.ndim == 2
        and t.stride(1) == 1
        and (t.stride(0) * t.element_size()) % 16 == 0
        and t.data_ptr() % 16 == 0
    )


_BOUND = threading.local()


def _bind_cuda_context(device: torch.device) -> None:
    # TMA descriptors are encoded with the driver API at launch and need a current
    # context; an autograd worker thread has none until a runtime call binds it.
    index = device.index or 0
    bound = getattr(_BOUND, "devices", None)
    if bound is None:
        bound = _BOUND.devices = set()
    if index in bound or torch.cuda.is_current_stream_capturing():
        return
    torch.cuda.current_stream(device).query()
    bound.add(index)


if _TRITON_AVAILABLE:

    @triton.jit
    def _tile_ids(tile, num_blocks, N, BLOCK_N: tl.constexpr, GROUP_M: tl.constexpr):
        # Grouped launch order for L2 reuse; only changes which program owns a tile.
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = tile // num_pid_in_group
        first_m = group_id * GROUP_M
        group_size = tl.minimum(num_blocks - first_m, GROUP_M)
        pid_m = first_m + (tile % num_pid_in_group) % group_size
        pid_n = (tile % num_pid_in_group) // group_size
        return pid_m, pid_n

    @triton.jit
    def _split3_rowblock_kernel(
        X, Out, Xr, Rep, rows, cols, k_cols, stride_x, stride_o, stride_xr, stride_rep,
        BLOCK_R: tl.constexpr, BLOCK: tl.constexpr, K_BLOCK: tl.constexpr,
    ):  # fmt: skip
        # Rows r0..r0+BR of FP32 dY become three BR-row blocks [lo; mid; hi]; the matching
        # X rows are repeated three times, so the BF16 weight-gradient loop accumulates
        # lo, mid, hi per BR rows. Rows past the end are zero.
        row = tl.program_id(0)
        block = row // BLOCK_R
        lane = row % BLOCK_R
        base = block.to(tl.int64) * 3 * BLOCK_R + lane
        valid = row < rows
        for c0 in range(0, cols, BLOCK):
            offs = c0 + tl.arange(0, BLOCK)
            mask = offs < cols
            a = tl.load(X + row.to(tl.int64) * stride_x + offs, mask=mask & valid, other=0.0)
            hi = a.to(tl.bfloat16)
            rem = a - hi.to(tl.float32)
            mid = rem.to(tl.bfloat16)
            lo = (rem - mid.to(tl.float32)).to(tl.bfloat16)
            tl.store(Out + base * stride_o + offs, lo, mask=mask)
            tl.store(Out + (base + BLOCK_R) * stride_o + offs, mid, mask=mask)
            tl.store(Out + (base + 2 * BLOCK_R) * stride_o + offs, hi, mask=mask)
        for c0 in range(0, k_cols, K_BLOCK):
            offs = c0 + tl.arange(0, K_BLOCK)
            mask = offs < k_cols
            v = tl.load(Xr + row.to(tl.int64) * stride_xr + offs, mask=mask & valid, other=0.0)
            for j in tl.static_range(3):
                tl.store(Rep + (base + j * BLOCK_R) * stride_rep + offs, v, mask=mask)

    @triton.jit
    def _split3_kernel(X, Hi, Mid, Lo, cols, stride_x, stride_p, BLOCK: tl.constexpr):
        # FP32 -> hi + mid + lo BF16 pieces; BF16 x BF16 products are exact in FP32.
        row = tl.program_id(0).to(tl.int64)
        offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < cols
        a = tl.load(X + row * stride_x + offs, mask=mask, other=0.0)
        hi = a.to(tl.bfloat16)
        rem = a - hi.to(tl.float32)
        mid = rem.to(tl.bfloat16)
        lo = (rem - mid.to(tl.float32)).to(tl.bfloat16)
        tl.store(Hi + row * stride_p + offs, hi, mask=mask)
        tl.store(Mid + row * stride_p + offs, mid, mask=mask)
        tl.store(Lo + row * stride_p + offs, lo, mask=mask)

    @triton.jit
    def _grouped_gemm_kernel(
        XD, XD_MID, XD_LO, RowIdx, WD, UD, LD, Y, Sched,
        num_blocks, num_rows, N, K, R, scale, stride_yr,
        DENSE: tl.constexpr, HAS_ROW_IDX: tl.constexpr, B_NK: tl.constexpr,
        SPLIT_A: tl.constexpr, HAS_LORA: tl.constexpr, L_NK: tl.constexpr,
        HAS_SCALE: tl.constexpr, WARP_SPEC: tl.constexpr, NUM_SMS: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):  # fmt: skip
        # Persistent over the valid (row block, column block) tiles.
        if DENSE:
            total_blocks = tl.cdiv(num_rows, BLOCK_M)
        else:
            total_blocks = tl.load(Sched + 3 * num_blocks)
        num_tiles = total_blocks * tl.cdiv(N, BLOCK_N)
        k_tiles = tl.cdiv(K, BLOCK_K)
        r_tiles = tl.cdiv(R, BLOCK_K)
        for tile in tl.range(
            tl.program_id(0), num_tiles, NUM_SMS, flatten=True, warp_specialize=WARP_SPEC
        ):
            pid_m, pid_n = _tile_ids(tile, total_blocks, N, BLOCK_N, GROUP_M)
            if DENSE:
                expert = 0
                row_start = pid_m * BLOCK_M
                row_end = tl.minimum(row_start + BLOCK_M, num_rows)
            else:
                expert = tl.load(Sched + pid_m)
                row_start = tl.load(Sched + num_blocks + pid_m)
                row_end = tl.load(Sched + 2 * num_blocks + pid_m)
            rows = row_start + tl.arange(0, BLOCK_M)
            row_mask = rows < row_end
            if HAS_ROW_IDX:
                # Padding lanes re-read the block's first row; never stored.
                src_rows = tl.load(RowIdx + tl.where(row_mask, rows, row_start))
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for ki in range(k_tiles):
                k0 = ki * BLOCK_K
                if HAS_ROW_IDX:
                    a = XD.gather(src_rows, k0)
                else:
                    a = XD.load([row_start, k0])
                # 3-D descriptors: out-of-range N/K reads are zero filled per expert.
                if B_NK:
                    b = WD.load([expert, pid_n * BLOCK_N, k0]).reshape(BLOCK_N, BLOCK_K).T
                else:
                    b = WD.load([expert, k0, pid_n * BLOCK_N]).reshape(BLOCK_K, BLOCK_N)
                if SPLIT_A:
                    acc = tl.dot(XD_LO.load([row_start, k0]), b, acc)
                    acc = tl.dot(XD_MID.load([row_start, k0]), b, acc)
                acc = tl.dot(a, b, acc)
            if HAS_LORA:
                # The adapter rank continues the K loop on the same accumulator. U rows
                # are in output-row order (no gather); its width R is zero padded.
                for ri in tl.range(0, r_tiles, num_stages=1):
                    r0 = ri * BLOCK_K
                    u = UD.load([row_start, r0])
                    if L_NK:
                        lb = LD.load([expert, pid_n * BLOCK_N, r0]).reshape(BLOCK_N, BLOCK_K).T
                    else:
                        lb = LD.load([expert, r0, pid_n * BLOCK_N]).reshape(BLOCK_K, BLOCK_N)
                    acc = tl.dot(u, lb, acc)
            if HAS_SCALE:
                acc = acc * scale
            offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
            out_mask = row_mask[:, None] & (offs_n < N)[None, :]
            y_ptrs = Y + rows.to(tl.int64)[:, None] * stride_yr + offs_n[None, :]
            tl.store(y_ptrs, acc.to(Y.dtype.element_ty), mask=out_mask)

    @triton.jit
    def _grouped_wgrad_kernel(
        DYD, XD, RowIdx, DW, Offsets, num_rows, chunk_rows, N, K, stride_dwe, stride_dwn,
        DENSE: tl.constexpr, HAS_ROW_IDX: tl.constexpr,
        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_R: tl.constexpr,
    ):  # fmt: skip
        expert = tl.program_id(1)
        num_pid_k = tl.cdiv(K, BLOCK_K)
        pid_n = tl.program_id(0) // num_pid_k
        pid_k = tl.program_id(0) % num_pid_k
        if DENSE:
            row_start = expert * chunk_rows
            row_end = tl.minimum(row_start + chunk_rows, num_rows)
        else:
            row_start = tl.load(Offsets + expert)
            row_end = tl.load(Offsets + expert + 1)
        n0 = pid_n * BLOCK_N
        k0 = pid_k * BLOCK_K
        acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
        # Fixed order: the expert's full BLOCK_R chunks first to last, then the tail
        # chunk (rows past the expert are zeroed in dY). An empty expert writes zeros.
        full_chunks = (row_end - row_start) // BLOCK_R
        for i in range(full_chunks):
            r0 = row_start + i * BLOCK_R
            dy = DYD.load([r0, n0])
            if HAS_ROW_IDX:
                x = XD.gather(tl.load(RowIdx + r0 + tl.arange(0, BLOCK_R)), k0)
            else:
                x = XD.load([r0, k0])
            acc = tl.dot(dy.T, x, acc)
        tail = row_start + full_chunks * BLOCK_R
        if tail < row_end:
            rows = tail + tl.arange(0, BLOCK_R)
            r_mask = rows < row_end
            dy = DYD.load([tail, n0])
            dy = tl.where(r_mask[:, None], dy, 0.0)
            if HAS_ROW_IDX:
                x = XD.gather(tl.load(RowIdx + tl.where(r_mask, rows, tail)), k0)
            else:
                x = XD.load([tail, k0])
            acc = tl.dot(dy.T, x, acc)
        offs_n = n0 + tl.arange(0, BLOCK_N)
        offs_k = k0 + tl.arange(0, BLOCK_K)
        dw_ptrs = (
            DW
            + expert.to(tl.int64) * stride_dwe
            + offs_n.to(tl.int64)[:, None] * stride_dwn
            + offs_k[None, :]
        )
        tl.store(
            dw_ptrs,
            acc.to(DW.dtype.element_ty),
            mask=(offs_n < N)[:, None] & (offs_k < K)[None, :],
        )

    @triton.jit
    def _sum_chunks_kernel(Partials, Out, num_chunks, numel, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for chunk in range(num_chunks):  # fixed left fold over the row chunks
            acc = acc + tl.load(Partials + chunk * numel + offs, mask=mask, other=0.0)
        tl.store(Out + offs, acc.to(Out.dtype.element_ty), mask=mask)

    @triton.jit
    def _block_schedule_kernel(
        Offsets, Sched, num_experts, max_blocks, BLOCK_M: tl.constexpr, BLOCK_E: tl.constexpr
    ):
        # Program e < E writes expert e's row blocks (none for an empty expert);
        # program E writes the valid block count and pads the tail.
        expert = tl.program_id(0)
        idx = tl.arange(0, BLOCK_E)
        lo = tl.load(Offsets + idx, mask=idx < num_experts, other=0)
        hi = tl.load(Offsets + idx + 1, mask=idx < num_experts, other=0)
        blocks = (hi - lo + BLOCK_M - 1) // BLOCK_M
        block_end = tl.cumsum(blocks, 0)
        total = tl.sum(blocks, 0)
        if expert < num_experts:
            mine = idx == expert
            count = tl.sum(tl.where(mine, blocks, 0), 0)
            first = tl.sum(tl.where(mine, block_end - blocks, 0), 0)
            start = tl.load(Offsets + expert)
            stop = tl.load(Offsets + expert + 1)
            for b in range(0, count):
                row_start = start + b * BLOCK_M
                tl.store(Sched + first + b, expert)
                tl.store(Sched + max_blocks + first + b, row_start)
                tl.store(Sched + 2 * max_blocks + first + b, tl.minimum(row_start + BLOCK_M, stop))
        else:
            tl.store(Sched + 3 * max_blocks, total)
            for b0 in range(total, max_blocks, BLOCK_E):
                pos = b0 + idx
                pmask = pos < max_blocks
                zero = tl.zeros((BLOCK_E,), dtype=tl.int32)
                tl.store(Sched + pos, zero, mask=pmask)
                tl.store(Sched + max_blocks + pos, zero, mask=pmask)
                tl.store(Sched + 2 * max_blocks + pos, zero, mask=pmask)


# ---------------------------------------------------------------------------
# Host-side launchers. None synchronises with the device.
# ---------------------------------------------------------------------------


def block_schedule(expert_offsets: torch.Tensor, num_rows: int) -> torch.Tensor:
    """Row-block schedule for ``expert_offsets`` ``[E + 1]`` (int32).

    int32 ``[3 * max_blocks + 1]``: ``expert``, ``row_start`` and ``row_end`` of each
    ``BLOCK_M`` row block (valid blocks first), then the number of valid blocks.
    ``max_blocks = ceil(num_rows / BLOCK_M) + E`` is a host-side bound. Empty experts
    get no block.
    """
    _require_triton()
    num_experts = expert_offsets.numel() - 1
    max_blocks = triton.cdiv(num_rows, BLOCK_M) + num_experts
    sched = torch.empty(3 * max_blocks + 1, device=expert_offsets.device, dtype=torch.int32)
    _block_schedule_kernel[(num_experts + 1,)](
        expert_offsets,
        sched,
        num_experts,
        max_blocks,
        BLOCK_M=BLOCK_M,
        BLOCK_E=max(16, triton.next_power_of_2(num_experts)),
    )
    return sched


def _block_n(n_size: int, split: bool, fp32_out: bool = False) -> int:
    """Output tile width: a property of N, the dtype and the split, never of the rows.

    An FP32 store of a width that is not a multiple of 16 goes through shared memory,
    which a 256-wide tile does not leave free. The width does not change the bytes.
    """
    narrow = split or (fp32_out and n_size % 16 != 0)
    block_n = SPLIT_BLOCK_N if narrow else BLOCK_N
    return max(MIN_BLOCK_N, min(block_n, triton.next_power_of_2(n_size)))


def _gemm_launch(block_n: int, sm100: bool, fp32_out: bool, lora: bool) -> tuple[bool, int]:
    """``(warp_specialize, num_stages)``: how far loads run ahead, never the arithmetic.

    On SM100 the LoRA loop's second MMA does not fit a warp-specialised persistent
    loop (TMEM), so a LoRA GEMM runs without warp specialisation and with fewer
    stages (shared memory for the adapter tiles). Same tiles, same K order.
    """
    warp_spec = sm100 and not lora
    if lora:
        return warp_spec, LORA_NUM_STAGES
    if block_n >= BLOCK_N or fp32_out:
        return warp_spec, GEMM_NUM_STAGES
    if block_n >= 128:
        return warp_spec, 6 if sm100 else GEMM_NUM_STAGES
    return warp_spec, 8


def split3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 ``[R, C]`` -> BF16 ``(hi, mid, lo)`` with ``hi + mid + lo`` ~= ``x`` (TMA-ready)."""
    rows, cols = x.shape
    stride = -(-cols // 8) * 8
    buffer = torch.empty((3, rows, stride), device=x.device, dtype=torch.bfloat16)
    pieces = (buffer[0, :, :cols], buffer[1, :, :cols], buffer[2, :, :cols])
    if rows and cols:
        block = min(1024, triton.next_power_of_2(cols))
        _split3_kernel[(rows, triton.cdiv(cols, block))](
            x, *pieces, cols, x.stride(0), stride, BLOCK=block, num_warps=4
        )
    return pieces


def _split3_rowblocks(dy: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = dy.shape
    k_cols = x.shape[1]
    blocks = triton.cdiv(rows, WGRAD_BLOCK_R)
    stride_o = -(-cols // 8) * 8
    stride_rep = -(-k_cols // 8) * 8
    out = torch.empty(
        (3 * blocks * WGRAD_BLOCK_R, stride_o), device=dy.device, dtype=torch.bfloat16
    )
    rep = torch.empty((3 * blocks * WGRAD_BLOCK_R, stride_rep), device=x.device, dtype=x.dtype)
    _split3_rowblock_kernel[(blocks * WGRAD_BLOCK_R,)](
        dy, out, x, rep, rows, cols, k_cols, dy.stride(0), stride_o, x.stride(0), stride_rep,
        BLOCK_R=WGRAD_BLOCK_R, BLOCK=1024, K_BLOCK=1024, num_warps=4,
    )  # fmt: skip
    return out[:, :cols], rep[:, :k_cols]


@overload
def grouped_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    schedule: torch.Tensor | None,
    num_rows: int,
    *,
    weight_layout: str = "kn",
    row_index: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    lora: tuple[torch.Tensor, torch.Tensor, str] | None = None,
    scale: float | None = None,
    activation: str | None = None,
    save_pre: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def grouped_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    schedule: torch.Tensor | None,
    num_rows: int,
    *,
    weight_layout: str = "kn",
    row_index: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    lora: tuple[torch.Tensor, torch.Tensor, str] | None = None,
    scale: float | None = None,
    activation: str | None = None,
    save_pre: Literal[True],
) -> tuple[torch.Tensor, torch.Tensor]: ...


@overload
def grouped_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    schedule: torch.Tensor | None,
    num_rows: int,
    *,
    weight_layout: str = "kn",
    row_index: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    lora: tuple[torch.Tensor, torch.Tensor, str] | None = None,
    scale: float | None = None,
    activation: str | None = None,
    save_pre: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]: ...


def grouped_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    schedule: torch.Tensor | None,
    num_rows: int,
    *,
    weight_layout: str = "kn",
    row_index: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
    lora: tuple[torch.Tensor, torch.Tensor, str] | None = None,
    scale: float | None = None,
    activation: str | None = None,
    save_pre: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Grouped GEMM over expert row blocks; one FP32 accumulator per output, one cast.

    ``weight_layout="kn"``: ``weight`` is ``[E, K, N]`` (Vidu's ``[E, in, out]``) and
    ``Y[r] = X[src(r)] @ weight[e(r)]``; ``"nk"``: ``weight`` is ``[E, N, K]`` and
    ``Y[r] = X[src(r)] @ weight[e(r)]^T`` (a Linear weight, or the input gradient of a
    ``"kn"`` weight). ``src(r) = row_index[r]`` when given (fused gather), else ``r``.
    ``schedule=None`` is one dense group over all rows (a plain linear layer).
    ``lora=(U [rows, R], B, layout)`` continues the accumulation with ``U[r] @ B[e]``
    (``"kn"``: ``[E, R, N]``, ``"nk"``: ``[E, N, R]``). ``scale`` multiplies the FP32
    accumulator before the cast. ``activation="gelu"`` applies ATen's exact GELU to
    the rounded output (``F.gelu`` on the BF16 GEMM result); with ``save_pre`` it
    returns ``(gelu, pre)``. A float32 ``x``
    against BF16 weights uses the hi/mid/lo split (no gather, no LoRA, no GELU).
    """
    _require_triton()
    if weight.ndim != 3 or not weight.is_contiguous() or not _tma_rows(x):
        raise ValueError("grouped_gemm needs a TMA-ready 2-D x and a contiguous 3-D weight")
    split = x.dtype == torch.float32 and weight.dtype != torch.float32
    out_dtype = out_dtype or weight.dtype
    if weight_layout == "nk":
        _, n_size, k_size = weight.shape
    elif weight_layout == "kn":
        _, k_size, n_size = weight.shape
    else:
        raise ValueError(f"unknown weight_layout {weight_layout!r}")
    if x.shape[1] != k_size:
        raise ValueError("x width does not match the weight reduction dimension")
    if not split and x.dtype != weight.dtype:
        raise TypeError("grouped_gemm operands must share dtype (or FP32 x with BF16 W)")
    gelu = activation == "gelu"
    if activation not in (None, "gelu"):
        raise ValueError(f"unknown activation {activation!r}")
    if split and (row_index is not None or lora is not None or gelu):
        raise ValueError("the hi/mid/lo split path takes plain rows (no gather, LoRA or GELU)")
    if gelu and out_dtype != torch.bfloat16:
        raise ValueError("the GELU epilogue is defined on BF16 outputs")
    block_n = _block_n(n_size, split, out_dtype == torch.float32)
    w_block = [1, block_n, BLOCK_K] if weight_layout == "nk" else [1, BLOCK_K, block_n]
    device = x.device
    out = torch.empty((num_rows, n_size), device=device, dtype=out_dtype)
    if num_rows == 0:
        return _finish(out, gelu, save_pre)
    dense = schedule is None
    sm100, num_sms, warps = _device_info(device.index or 0)
    if row_index is not None and not sm100:
        x = x.index_select(0, row_index)
        row_index = None
    if row_index is not None and row_index.dtype != torch.int32:
        row_index = row_index.to(torch.int32)  # TMA gather takes int32 row ids
    pieces = split3(x) if split else (x,)
    _bind_cuda_context(device)
    if row_index is not None:
        x_descs = [TensorDescriptor.from_tensor(x, [1, BLOCK_K])]
    else:
        x_descs = [TensorDescriptor.from_tensor(p, [BLOCK_M, BLOCK_K]) for p in pieces]
    x_descs += [x_descs[0]] * (3 - len(x_descs))
    w_desc = TensorDescriptor.from_tensor(weight, w_block)
    rank = 0
    l_nk = False
    u_desc, l_desc = x_descs[0], w_desc
    if lora is not None:
        u, lb, l_layout = lora
        if l_layout not in ("kn", "nk"):
            raise ValueError(f"unknown LoRA layout {l_layout!r}")
        l_nk = l_layout == "nk"
        rank = u.shape[1]
        expect = (weight.shape[0], n_size, rank) if l_nk else (weight.shape[0], rank, n_size)
        if tuple(lb.shape) != expect or not lb.is_contiguous() or u.shape[0] != num_rows:
            raise ValueError(f"LoRA operands do not match: U {tuple(u.shape)}, B {tuple(lb.shape)}")
        if not _tma_rows(u) or u.dtype != weight.dtype or lb.dtype != weight.dtype:
            raise ValueError("LoRA U must be TMA-ready and share the weight dtype")
        u_desc = TensorDescriptor.from_tensor(u, [BLOCK_M, BLOCK_K])
        l_desc = TensorDescriptor.from_tensor(
            lb, [1, block_n, BLOCK_K] if l_nk else [1, BLOCK_K, block_n]
        )
    warp_spec, stages = _gemm_launch(block_n, sm100, out_dtype == torch.float32, lora is not None)
    if split:
        stages = SPLIT_NUM_STAGES
    _grouped_gemm_kernel[(num_sms,)](
        *x_descs,
        row_index if row_index is not None else out,
        w_desc,
        u_desc,
        l_desc,
        out,
        out if schedule is None else schedule,
        0 if schedule is None else (schedule.numel() - 1) // 3,
        num_rows,
        n_size,
        k_size,
        rank,
        1.0 if scale is None else float(scale),
        out.stride(0),
        DENSE=dense,
        HAS_ROW_IDX=row_index is not None,
        B_NK=weight_layout == "nk",
        SPLIT_A=split,
        HAS_LORA=lora is not None,
        L_NK=l_nk,
        HAS_SCALE=scale is not None,
        WARP_SPEC=warp_spec,
        NUM_SMS=num_sms,
        BLOCK_M=BLOCK_M,
        BLOCK_N=block_n,
        BLOCK_K=BLOCK_K,
        GROUP_M=GROUP_M,
        num_warps=warps,
        num_stages=stages,
        enable_fp_fusion=False,
    )
    return _finish(out, gelu, save_pre)


def _finish(
    out: torch.Tensor, gelu: bool, save_pre: bool
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if not gelu:
        return out
    h = torch.nn.functional.gelu(out)
    return (h, out) if save_pre else h


def grouped_wgrad(
    dy: torch.Tensor,
    x: torch.Tensor,
    expert_offsets: torch.Tensor | None,
    *,
    row_index: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """``dW[e] = dY[rows(e)]^T @ X[src(rows(e))]`` -> ``[E, N, K]`` in fixed row order.

    For Vidu's ``[E, in, out]`` weights pass ``dy = X rows`` and ``x = dY rows``:
    ``[E, in, out] = X^T @ dY``. ``expert_offsets=None`` is one dense group (rows cut
    into fixed chunks summed in chunk order). A float32 ``dy`` against BF16 ``x`` uses
    the hi/mid/lo split (dense only). Empty experts get zero gradients.
    """
    _require_triton()
    if not _tma_rows(dy) or not _tma_rows(x):
        raise ValueError("grouped_wgrad needs TMA-ready 2-D operands")
    dense = expert_offsets is None
    num_experts = 1 if expert_offsets is None else expert_offsets.numel() - 1
    num_rows = dy.shape[0]
    n_size = dy.shape[1]
    k_size = x.shape[1]
    dw = torch.empty((num_experts, n_size, k_size), device=dy.device, dtype=out_dtype)
    if num_experts == 0:
        return dw
    if num_rows == 0:
        return dw.zero_()
    split = dy.dtype == torch.float32 and x.dtype != torch.float32
    if split and not dense:
        raise ValueError("the hi/mid/lo weight gradient is only supported for one dense group")
    if row_index is not None and (split or not _is_sm100(x.device)):
        # The split repeats every row three times, so its rows must be gathered first.
        x = x.index_select(0, row_index)
        row_index = None
    if row_index is not None and row_index.dtype != torch.int32:
        row_index = row_index.to(torch.int32)
    chunk_rows = num_rows
    num_programs_e = num_experts
    target = dw
    if dense:
        tiles = triton.cdiv(n_size, WGRAD_BLOCK_N) * triton.cdiv(k_size, WGRAD_BLOCK_K)
        chunks = min(
            triton.cdiv(num_rows, DENSE_CHUNK_ROWS),
            DENSE_MAX_CHUNKS,
            triton.cdiv(DENSE_TARGET_PROGRAMS, tiles),
        )
        chunk_rows = triton.cdiv(triton.cdiv(num_rows, chunks), WGRAD_BLOCK_R) * WGRAD_BLOCK_R
        num_programs_e = triton.cdiv(num_rows, chunk_rows)
        if num_programs_e > 1:
            target = torch.empty(
                (num_programs_e, n_size, k_size), device=dy.device, dtype=torch.float32
            )
    kernel_rows = num_rows
    if split:
        dy, x = _split3_rowblocks(dy, x)
        kernel_rows = dy.shape[0]
        chunk_rows *= 3
    _bind_cuda_context(dy.device)
    dy_desc = TensorDescriptor.from_tensor(dy, [WGRAD_BLOCK_R, WGRAD_BLOCK_N])
    if row_index is not None:
        x_desc = TensorDescriptor.from_tensor(x, [1, WGRAD_BLOCK_K])
    else:
        x_desc = TensorDescriptor.from_tensor(x, [WGRAD_BLOCK_R, WGRAD_BLOCK_K])
    grid = (
        triton.cdiv(n_size, WGRAD_BLOCK_N) * triton.cdiv(k_size, WGRAD_BLOCK_K),
        num_programs_e,
    )
    _grouped_wgrad_kernel[grid](
        dy_desc,
        x_desc,
        row_index if row_index is not None else target,
        target,
        target if dense else expert_offsets,
        kernel_rows,
        chunk_rows,
        n_size,
        k_size,
        target.stride(0),
        target.stride(1),
        DENSE=dense,
        HAS_ROW_IDX=row_index is not None,
        BLOCK_N=WGRAD_BLOCK_N,
        BLOCK_K=WGRAD_BLOCK_K,
        BLOCK_R=WGRAD_BLOCK_R,
        num_warps=WGRAD_NUM_WARPS if _is_sm100(dy.device) else SM90_NUM_WARPS,
        num_stages=WGRAD_NUM_STAGES,
    )
    if target is not dw:
        numel = n_size * k_size
        _sum_chunks_kernel[(triton.cdiv(numel, ELEMWISE_BLOCK),)](
            target, dw, num_programs_e, numel, BLOCK=ELEMWISE_BLOCK, num_warps=4
        )
    return dw


def gelu(pre: torch.Tensor) -> torch.Tensor:
    """ATen's exact GELU (the activation ``grouped_gemm(activation="gelu")`` applies)."""
    return torch.nn.functional.gelu(pre)


def gelu_backward(d_h: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    """``aten.gelu_backward(d_h, pre)`` (exact erf), same dtype as ``pre``."""
    if d_h.shape != pre.shape:
        raise ValueError("gelu_backward: shape mismatch")
    return torch.ops.aten.gelu_backward(d_h, pre)
