# Vidu S3 strict QKV / output projection (RFC #1015, item 08)

Op: `rl_engine/ops/gemm/vidu_qkv_projection.py`. Tests: `tests/ops/gemm/test_vidu_s3_qkv_projection.py`
(every test runs on both backends). Probe: `scripts/probe_vidu_s3_deepgemm_bf16_bi.py`.
Benchmark: `benchmarks/benchmark_vidu_s3_qkv_projection.py` -> `docs/assets/validation/vidu-s3-qkv-projection/`.

## Semantics

Per attention stream `s` in {`x` (video, also reference tokens), `a` (audio), `c` (caption)}:

- `y = h @ W_qkv.T`, `W_qkv: [3 * heads * head_dim, hidden]`, no bias (Mini: 3*4096 x 4096).
- `y.unflatten(-1, (heads, 3, head_dim)).unbind(-2)` gives `q, k, v`. The layout is **per-head
  interleaved** (q, k, v inside each head), not `[Q|K|V]` blocks. Verified on real Mini BF16 block-0
  weights (relative L2 vs the upstream layout about 5e-3 against the cuBLAS result; vs a block layout about 1.4).
- Output projection `out = a @ W_proj.T`, no bias (`c_proj` is absent in the last block: the caller skips it).
- Pro TP: `x_qkv`/`a_qkv`/`c_qkv` are column-parallel, so a rank holds `[3 * (heads/tp) * head_dim, hidden]`
  (TP4: `[3072, 4096]`); pass the local `heads`. Column sharding adds no reduction. `a_proj`/`c_proj` are
  row-parallel (K shard, e.g. 1024); the cross-rank sum belongs to the WS2 TP contract, not this op.

Returned `q, k, v`: each `[tokens, heads, head_dim]` BF16, contiguous (slices of one `[3, T, H, D]` buffer).

## Strict backend

| GEMM | backend (auto) | fallback |
|---|---|---|
| forward `x @ W.T` | pinned DeepGEMM `bf16_gemm_nt` via `Bf16Linear` (FP32 accumulation, BF16 out) | `det_gemm` |
| dX `dY @ W` | DeepGEMM `bf16_gemm_nn` (`Bf16Linear.backward_dx`) | `det_gemm` |
| dW `dY.T @ X` | DeepGEMM `bf16_gemm_tn` (K = tokens, fixed order) | `det_gemm` weight-gradient kernel (fixed token order) |

dW reduces over the token (batch) dimension, so row invariance does not apply; it needs run-to-run determinism for a
given (M, N, K), probed for M in 25..8192, 2 seeds, 6 runs, misaligned token views (all bitwise stable, relative L2 vs FP32 1.7e-3). Selection depends only on availability and
configuration, never on M: `RL_KERNEL_VIDU_QKV_BACKEND` = `auto` (DeepGEMM if the pin check passes, else `det_gemm`),
`deepgemm` (raise if unavailable) or `det_gemm`. `vidu_qkv_backend_report()` returns requested vs actual
(plus `fallback`, `reason`, `deep_gemm_version`); the backward records the kernel id. DeepGEMM must be the pinned
`2.6.1+e21c821` build (`require_deepgemm`); `RL_KERNEL_DEEPGEMM_ALLOW_UNPINNED` is never set by this op.

Guarantees (tested on both backends): bitwise determinism across runs; a row's result is independent of M, its
position in the batch, row order and the other streams; q/k/v re-interleaved equal the raw GEMM bits.
Evidence for DeepGEMM at the Vidu shapes (qkv 12288x4096, proj 4096x4096, TP4 qkv 3072x4096, TP4 proj K=1024; fwd
and dX; prefixes M in 1..4096, single rows, windows, misaligned views, 2 seeds): all 26-check cases pass
(`docs/assets/validation/vidu-s3-qkv-projection/deepgemm_bi_probe.json`). The cuBLAS negative control varies on qkv fwd, qkv dX, TP4 qkv fwd and TP4 proj dX (the rest happen to be invariant)
Accuracy: relative L2 vs FP32 about 1.7e-3 (DeepGEMM) / about 5e-3 (`det_gemm`).

Fail closed: non-BF16, non-CUDA, wrong rank, in_features or output-row mismatch raise; unknown stream keys raise;
an invalid backend value raises; a `det_gemm` choice without the SM90 extension (`KERNEL_ALIGN_DET_GEMM_SM90=1`)
raises instead of using a naive path; dW always needs that extension.

## Performance (H20, median us; `summary.md` has all shapes)

Strict op = GEMM + one permuted copy into contiguous q/k/v; eager = cuBLAS + unflatten/unbind/contiguous.
DeepGEMM is within 1-2% of cuBLAS for M >= 1024 on all families and about 1.0-1.4x for M <= 256 (launch dominated).
The strict qkv op is 1.00-1.09x of the eager path for M >= 256; the split copy is 25 us (M <= 256) to 423 us (M = 8192, qkv).
Fusing the split into the GEMM is not possible (DeepGEMM writes a dense `[M, N]` output) and the copy is the same cost the eager
path pays, so it is kept as one copy.

## Upstream references

Vidu-S3 `engine/transformer/modules/dense.py` (`DenseAttention`) and `moe.py` (`MoEAttention`), commit 8bbc0e7f
(Vidu S3 Community License; read only, nothing copied). The upstream `MoEAttention` could not be imported on the
test box (needs `flash_attn`), so the real-weight check used `nn.Linear` plus upstream's `unflatten`/`unbind` lines.

## Full forward + backward step (qkv, N=12288, K=4096; DeepGEMM backend vs eager torch autograd)

| M | strict us | eager us | strict/eager |
|---|---|---|---|
| 25 | 393 | 311 | 1.26x |
| 256 | 748 | 703 | 1.06x |
| 3072 | 7085 | 7050 | 1.00x |
| 8192 | 19037 | 18811 | 1.01x |

The strict step is bitwise run-to-run repeatable. The small-M overhead is host-side (backend check, `Bf16Linear` construction, extra copies).
