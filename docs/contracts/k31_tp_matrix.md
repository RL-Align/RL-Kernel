# Kimi-K3.1 TP1 / TP2 / TP4 / TP8 Placement Contract (RFC #924 Item 31)

## Scope

Tensor-parallel placement invariance for `moonshotai/Kimi-K3.1-Pro`: GEMMs,
attention and the vocab-parallel selected-token log-prob reduction must give
the same bits at TP1, TP2, TP4 and TP8. Each topology is run and checked on
real NCCL process groups. No topology is inferred from another.

* Code: `rl_engine/validation/distributed/k31_tp_matrix.py`
* Multi-rank runner: `benchmarks/kimi_k31_tp_matrix.py` (torchrun, 1 or more
  homogeneous 8-GPU nodes)
* SM90 probe: `benchmarks/kimi_k31_tp_sm90_probe.py` (single H100)
* Charts: `benchmarks/plot_kimi_k31_tp_matrix.py`
* Tests: `tests/validation/distributed/test_k31_tp_matrix.py`

Covered fixtures are the 4-layer (KDA + DSA, layers 0-3) and 13-layer (first
AttnRes block boundary at layer 12) prefixes of the K3.1 layer schedule, at full
K3.1 widths. Full 93-layer cells depend on item 29 and are **pending**, not
claimed. Routed experts are placed by EP (item 32). MoE layers here run the
replicated router and the two TP-sharded shared experts.

## Supported Topologies (fail closed)

`K31TPGeometry.validate_tp(tp)` accepts only TP in `{1, 2, 4, 8}`. It
requires:

* every row-parallel K (`o_proj` K = heads x head width, dense / shared
  `down_proj` K = intermediate) to satisfy `K % (32 * 8) == 0`. Then every TP
  slice is a whole subtree of the canonical 32-leaf midpoint K tree.
* `vocab % (64 * 8) == 0`. Then every vocab shard is a whole number of the 64
  global log-prob tiles.

TP3, TP16 and any misaligned geometry raise `TPMatrixError`. The runner records
the rejection messages under `unsupported_topologies`.

## Placement

| Tensor family | Placement | Strict arithmetic |
| --- | --- | --- |
| RMSNorm, AttnRes mix | replicated | `rmsnorm_forward`, #935 `attn_res_mix` |
| KDA `q/k/v`, `f_b/g_b/b` | column-parallel (heads) | det_gemm midpoint K tree |
| KDA `f_a/g_a` (rank 128) | replicated | det_gemm |
| KDA recurrence | head-sharded | #930 `kda_recurrent` (heads-local contract) |
| MLA `q_a/kv_a` | replicated | det_gemm |
| MLA `q_b/kv_b/g` | column-parallel (heads) | det_gemm |
| DSA indexer + top-2048 | replicated | #957-shaped indexer, #932 `dsa_topk_prefill` |
| DSA sparse attention | head-sharded | per-head FP32 masked softmax (portable) |
| `o_proj`, `down_proj` | row-parallel + fixed-tree all-reduce | det_gemm K subtree + `DeterministicCollective` |
| MLP `gate/up` | column-parallel | det_gemm, #931 `situ_glu` |
| MoE router | replicated | #958 `k31_router_forward` (fma GEMM) |
| `lm_head` | column-parallel (vocab) | det_gemm |
| selected logp | vocab-parallel | WS2 `CudaVocabParallelLogprobOp`, 64 global tiles |

Row-parallel invariance: TP rank `r` owns K slice `r`. That slice is the
subtree the TP1 GEMM evaluates at the same position of its midpoint tree.
`DeterministicCollective.all_reduce` (CUDA IPC, fixed pairwise tree in rank
order, FP32 add then round) evaluates the levels above the subtree.
`collective_tree_check` compares the collective with a software fixed tree
for every TP and for three message sizes: tiny, single-block fused, and
multi-block.

## GEMM Arithmetic Contract

The strict GEMM is `bf16_leaf_det_tree`. This is **not** FP32 accumulation
over K:

* Each 32-wide K leaf accumulates in FP32 and is rounded to BF16.
* Every merge node of the midpoint tree is BF16. The naive kernel does an FP32
  add then rounds; the TMA kernel uses `__hadd2` on bf16x2.
* The IPC collective evaluates the top nodes with the same FP32 add + round.

The matrix qualifies TP invariance **within this contract on one
architecture**:

* B200 cells use the sm_100a TMA kernel.
* H100 probe cell P4 uses the sm_90a TMA kernel: the same tree shape, but
  `mma.sync` leaves are not claimed to match across architectures.
* H100 cell P5 (cuBLASLt no-split-K) is an FP32-accumulation contract.

B200 and H100 cells are separate qualifications and are never compared bit for
bit. `manifest()["gemm_contracts"]` records the contract of every GEMM
implementation in the run.

## Canonical K Chunking

The det_gemm TMA kernel holds at most `2^10` K tiles of 32, so K <= 32768.
Larger K silently takes the naive kernel, and its leaves differ whenever
`K / 2^n` is not a multiple of 32. K3.1 layer 0 dense `down_proj` has
K = 33792. Unchunked, TP1 runs the naive kernel while TP2/4/8 slices run TMA.
On B200 that drifts in 2,755,445 of 3,670,016 elements, max 0.03125.

`canonical_row_parallel_gemm` therefore splits K into the canonical TP8 chunk
grid whenever K exceeds the TMA limit, runs each chunk on the TMA route and
combines the chunks with the same fixed tree. `gemm_route_table(geometry, tp)`
lists the route per weight. The table is TP-invariant only with chunking on,
and a unit test enforces that. The `nc_route_switch` negative control turns
chunking off.

## Negative Controls

| Case | Change | Expected |
| --- | --- | --- |
| `nc_nccl_reduce` | row-parallel reduce via `dist.all_reduce` | drifts at TP > 1 |
| `nc_cublas_gemm` | every GEMM via `F.linear` (cuBLAS) | drifts at TP > 1 |
| `nc_rank_lse` | per-rank LSE + logsumexp merge | drifts at TP > 1 |
| `nc_fault_oproj` | one bit flipped in the last rank's layer-1 `o_proj` shard | first drift = layer 1 `o_proj.weight_t`, owner = rank TP-1 |
| `nc_route_switch` | canonical K chunking off | TP1 drifts from TP2/4/8 at full width (K = 33792) |

## First-Drift Localization

`BoundaryRecorder` fingerprints every op boundary with #966
`k31_row_fingerprint`. Replicated tensors are recorded per row. Sharded
tensors are recorded on the canonical TP8 chunk grid, rank-ordered gathered,
so TP1 and TP8 records have the same shape. `first_drift(ref, cand, tp)`
returns the first differing op, its layer, its first row and the owning TP rank
(`chunk // (8 // tp)`). Each cell also carries the #977
`DistributedOwnershipTracer` events. Strict cells use strict mode, so a
non-canonical comm order or an unqualified kernel id fails the run.

## SM90 Gates

The strict #956 gated-MLA projections, the #957 DSA indexer kernel, the
cuBLASLt no-split-K route and #958 `gemm="rowwise"` run on SM90 only. The B200
matrix therefore uses the portable DSA cell (`rlk_k31_dsa_portable_per_head_fp32`)
and labels it that way. The strict SM90 kernels are qualified by the H100
probe:

```bash
KERNEL_ALIGN_DET_GEMM_SM90=1 python setup.py build_ext --inplace  # on the H100
CUBLAS_WORKSPACE_CONFIG=:16:8 CUBLASLT_WORKSPACE_SIZE=1 \
  python benchmarks/kimi_k31_tp_sm90_probe.py --out probe.json
```

`KERNEL_ALIGN_DET_GEMM_SM90=1` defines `RL_KERNEL_ENABLE_SM90`, and with it the
det_gemm TMA path (`_C.det_gemm_sm90_compiled()`). `KERNEL_ALIGN_FORCE_SM90=1`
does not define that macro.

| Cell | What it checks | Expected |
| --- | --- | --- |
| P1 | `gated_mla_qkv_proj`, heads-local contract vs TP1 heads slice | bitwise |
| P2 | `gated_mla_output_gate_proj` (fused `o_proj`) partials + fixed tree vs TP1 | reported (fused K order) |
| P3 | indexer run-to-run and query-chunked vs whole | bitwise |
| P4 | det_gemm TMA (sm_90a) row-parallel + fixed tree vs canonical TP1 | bitwise |
| P5 | cuBLASLt no-split-K row-parallel vs full K | reported (expected drift) |

`--det-gemm-only` runs P4 on any TMA-capable GPU (sm_100a included).

## Running

```bash
torchrun --nproc-per-node 8 benchmarks/kimi_k31_tp_matrix.py --out OUT
python benchmarks/plot_kimi_k31_tp_matrix.py OUT/summary.json OUT/charts
```

Two nodes: `torchrun --nnodes 2 --nproc-per-node 8 ...` (TP groups stay
inside a node; DP replicas span both nodes).

## B200 Results

Assets: `docs/assets/validation/kimi-k31-tp-matrix/`.

* `results-b200-1node.json` (1 node x 8), `results-b200-2node.json`
  (2 nodes x 8) and `det-gemm-probe-b200.json` (P4 on sm_100a).
* `tp-matrix-consistency.png` and `tp-matrix-latency.png`. The latency chart shows the last run
  of each cell. In the stored data that is the second run for strict and the only run for the
  controls; the runner now repeats the controls too.

Every strict cell is bitwise equal to strict TP1: 60 full-geometry cells on one
node and 120 on two nodes, covering all DP replicas and 2 repeats. The IPC
fixed tree equals the software tree in every TP group, for all three message
sizes and both dtypes. Each negative control and prior-art case drifts at
TP > 1 where expected:

* NCCL and the SGLang reduce order are bitwise only at TP2.
* The fault localizes to layer 1 `o_proj` on rank TP-1.

## H100 Results

Code: this branch at `3726f6374`, built on the H100 with
`KERNEL_ALIGN_DET_GEMM_SM90=1`. The environment was torch 2.13.0+cu130,
CUDA 13.0, NCCL 2.29.7, Triton 3.7.1 and vLLM 0.30.0. These are a separate
qualification from B200 and are not compared with it bit for bit.

Assets:

* `results-h100-2x4-matrix.json`: the matrix on 2 nodes x 4 H100.
* `results-h100-2x4-prior-art.json`: strict and the two prior-art cases.
* `sm90-probe-h100.json`: P1-P5.
* `tp-matrix-consistency-h100.png` and `tp-matrix-latency-h100.png`.

Results:

* **Tests.** `tests/validation/distributed/test_k31_tp_matrix.py` gives 30
  passed on 4 H100. The spawn tests use 4 ranks.
* **Matrix (TP1/TP2/TP4).** TP groups stay inside a node, so TP8 needs an 8-GPU
  H100 node and is not covered here.
  * Every strict cell is bitwise equal to strict TP1: 56 in the matrix run and
    28 in the prior-art run, with DP replicas on both nodes.
  * The IPC fixed tree equals the software tree in all 14 TP groups. TP3 and
    TP16 are rejected.
  * The controls and prior-art cases behave as on B200. NCCL and the SGLang
    reduce order are bitwise only at TP2, and the vLLM GEMM drifts at the first
    row-parallel reduce. The fault localizes to layer 1 `o_proj`, owner rank
    TP-1.
* **Probe.**
  * P1: `gated_mla_qkv_proj` is bitwise against the TP1 heads slice at TP2/4/8,
    and the replicated `q_lora` / `kv` outputs are bitwise.
  * P3: the indexer is bitwise run to run and query-chunked vs whole.
  * P4: the sm_90a det_gemm TMA tree is bitwise at TP2/4/8 for every
    row-parallel op. Without canonical chunking, dense `down_proj`
    (K = 33792) differs in 2,755,445 of 3,670,016 elements.
  * P5: cuBLASLt no-split-K drifts, as expected: 1.37M to 2.06M of 3.67M
    elements, max 0.0156.
  * **P2 finding.** The fused `gated_mla_output_gate_proj` (#956) is not split
    consistent. Its TP partials combined by the fixed tree differ from TP1 in
    1.37M / 1.81M / 2.06M of 3.67M elements at TP2/4/8 (max 2^-9). Row-parallel
    TP of the MLA output projection must therefore use det_gemm K slices, as this
    matrix does, not the fused op.
