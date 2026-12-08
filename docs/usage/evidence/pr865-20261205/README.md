# PR #865 evidence: Muse-Glimmer-30B `tp_canonical_tree` on 8x A100

Raw reports from `tools/validation/models/museglimmer_tp_canonical_tree.py`, run on
2026-12-05 on one 8x A100-SXM4-40GB node.

| File | Collective | Checks | Failed |
| --- | --- | --- | --- |
| `a100x8-muse-cuda-ipc.json` | `cuda_ipc_fixed_tree` | 272 | 0 |
| `a100x8-muse-torch-nccl.json` | `torch_distributed_balanced_tree` | 272 | 0 |
| `a100x8-env.txt` | `nvidia-smi`, topology, P2P matrix, nvcc, torch, commit, diff | | |

## Commands

```bash
torchrun --nproc-per-node 8 tools/validation/models/museglimmer_tp_canonical_tree.py \
  --device cuda --tp 2 4 8 --shapes muse --tokens 4096 --bench \
  --report a100x8-muse-cuda-ipc.json
torchrun --nproc-per-node 8 tools/validation/models/museglimmer_tp_canonical_tree.py \
  --device cuda --tp 2 4 8 --shapes muse --tokens 4096 --collective torch \
  --report a100x8-muse-torch-nccl.json
```

## Environment

- Code: the CUDA IPC run used commit `5126f332` unmodified. The torch/NCCL run added
  the one-line `max_size_bytes` change, later committed as `08fa4a1a`, because the
  default 64 MiB cap rejected the Muse column-group dX. `a100x8-env.txt` records that
  diff.
- torch 2.9.1+cu130 and nvcc 13.0, with `TORCH_CUDA_ARCH_LIST=8.0` and
  `KERNEL_ALIGN_USE_FAST_MATH=0`.
- The reports are kept as the tool wrote them at the time, in an older report format:
  - top-level `"transport": "nccl"` names the torch.distributed process group, which the CUDA
    IPC run also uses; the collective that reduced the tree is `provenance.*.collective_backend`.
    The tool now writes `process_group_backend` and `collective_backend` instead.
  - `provenance` keeps one rank's `tp_rank` and `owned_canonical_leaves` per TP (later ranks
    overwrote earlier ones). The tool now records every rank under `provenance.TP<n>.ranks`.
- GPUs connect over PCIe only. There is no NVLink, and the node has two NUMA domains
  (GPUs 0-3 and 4-7). P2P read works between every pair.

## What this does and does not cover

- TP2, TP4 and TP8 match TP1 bit for bit at Muse shapes with 4096 tokens. This holds for:
  - the forward output, grad_input and grad_weight of each row projection;
  - the forward output and grad_weight of each column lane;
  - each column group's grad_input.
- TP1 matches single-GPU `dense_gemm` bit for bit; these 16 checks are the acceptance
  checks. TP1 also matches the `DetGemmTreeReferenceOp` gold.
- A100 is SM80, so the fixed-leaf CUDA path ran its scalar kernels. Hopper was not run.
- The `bench` numbers come from a PCIe-only node. They are not a performance claim.
