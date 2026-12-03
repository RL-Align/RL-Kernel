# dsv4.1-rocm into main: conflict list

`dsv4.1-rocm` will be merged into `main` later. Decision (2026-12-03): conflicts are resolved
at merge time by whoever does the merge; existing branch code is not changed now, only
listed here.

Hard constraint for the merge: **main's CUDA DeepSeek V4 flash and DeepSeek V4.1 flash-1017
must not be affected.**

Snapshot: merge-base `e9d52e95`, upstream/main `93384d0f`, dsv4.1-rocm `939384f4`. Both
sides keep moving; regenerate the list with the commands at the end before merging.

## 1. Files that conflict on merge (12)

Measured with `git merge-tree`. "Diff" is the branch version against the main version.

| File | Diff | Nature |
| :--- | :--- | :--- |
| `rl_engine/models/deepseek_v41/__init__.py` | +12 / -13 | Added on both sides at the same path: ROCm V4.1 model on the branch, CUDA V4.1 model on main |
| `rl_engine/models/deepseek_v41/attention.py` | +263 / -552 | Same |
| `rl_engine/models/deepseek_v41/config.py` | +184 / -402 | Same |
| `rl_engine/models/deepseek_v41/engram.py` | +59 / -165 | Same |
| `rl_engine/models/deepseek_v41/model.py` | +287 / -312 | Same |
| `rl_engine/models/deepseek_v4/__init__.py` | +6 / -5 | Modified on both sides; CUDA V4 |
| `rl_engine/models/deepseek_v4/lora.py` | +37 / -196 | Added on both sides; main's is the CUDA V4 LoRA |
| `rl_engine/moe/__init__.py` | -5 | Added on both sides; main has 5 more lines, which the CUDA MoE uses |
| `rl_engine/moe/oracle.py` | -5 | Same |
| `.github/workflows/ci.yml` | +34 / -5 | Modified on both sides |
| `docs/operators/dsv4-mhc.md` | +173 / -169 | Added on both sides |
| `docs/operators/dsv4-moe.md` | +159 / -413 | Added on both sides |

Added on both sides with identical content (merge cleanly): `rl_engine/moe/contract.py`,
`mx_format.py`, `trace.py`.

**Suggested resolution** (for the merge; not done now):

- Rename the ROCm model package to `rl_engine/models/deepseek_v41_rocm/` and its tests to
  `tests/models/deepseek_v41_rocm/`, keeping main's CUDA `deepseek_v41/` byte for byte. About
  197 references on the branch move with it (27 examples, 10 test files, 5 source files).
- The files the branch adds inside `deepseek_v41/` (`bitwise.py`, `checkpoint.py`,
  `compressor.py`, `expert.py`, `loading.py`, `parallel.py`, `reference.py`, `moe_rocm.py`,
  `lora_rocm.py`) do not conflict, but after the merge they would sit in the CUDA package;
  move them with the rename.
- Take main's version of `deepseek_v4/lora.py`, `deepseek_v4/__init__.py`,
  `rl_engine/moe/__init__.py` and `rl_engine/moe/oracle.py`; put what ROCm needs in
  ROCm-only files.
- After merging, check that `git diff upstream/main <merge result> -- rl_engine/models/deepseek_v4
  rl_engine/models/deepseek_v41 rl_engine/kernels/ops/cuda rl_engine/moe` is empty.

## 2. Shared code the branch changes that merges silently

Main has not touched these since the merge-base, so the merge takes the branch's version
**without a conflict**. Each needs confirming that CUDA is unaffected.

| File | Branch change | CUDA risk |
| :--- | :--- | :--- |
| `rl_engine/backends/shared/triton/gemm/det_gemm.py` | Row / column indices made int64 (fixes ROCm address overflow when M*N passes 2^31); two-level fusion only on gfx942 with a balanced tree | Triton kernel shared by CUDA and ROCm. The comment says only addresses change, not values; byte-equality on CUDA still needs verifying |
| `rl_engine/ops/autograd/canonical_backward.py` | New `expect_uses()` (PP 1F1B); a duplicate submission for a slot now raises | A path that used to overwrite silently now raises |
| `rl_engine/distributed/transports/rccl.py` | Construction errors: ranks exchange their state before raising | Error path changes; the normal path does not |
| `rl_engine/runtime/registry.py` | ROCm entries added only (mHC, batch-invariant linear, router gate descriptors) | CUDA priority maps unchanged; low risk |
| `rl_engine/validation/cross_config/*`, `rl_engine/integrations/orchestrators/{verl,vime}/*` | New features | Confirm CUDA-side callers behave the same |
| `.gitattributes`, `ci/scripts/run_gpu_ci.sh`, `.opencodereview/rule.json` | Configuration | Review by hand at merge time |

## 3. M3 on dsv4.1-rocm (`939384f4`)

None of M3's 18 files conflicts with main:

- new files live on ROCm paths (`rl_engine/backends/rocm/...`, `*_rocm.py`, `dsv41_*`
  goldens);
- main references none of them;
- no registry entry is added.

The only existing file M3 modifies is the branch's own ROCm
`rl_engine/models/deepseek_v41/model.py`, which moves with the rename in section 1.

## 4. M4 on dsv4.1-rocm (CUDA development path, toy checkpoint)

New files are on ROCm-only paths that main does not have: `rl_engine/backends/rocm/dev_platform.py`,
`rl_engine/backends/rocm/attention/dsv41_sparse_triton.py`,
`rl_engine/models/deepseek_v41/toy_rocm.py`, `scripts/*_rocm.py`, `tests/**/*rocm*.py`.

Existing files changed, all ROCm-only (main's CUDA code does not import them):

- `rl_engine/backends/rocm/{attention,engram,gemm,mhc,norm}/*`: the `torch.version.hip`
  guards become `dev_platform.gpu_tensor_ok`, and ROCm-only launch keys go through
  `dev_platform.launch_kwargs`. On ROCm both are identities, so the ROCm path is unchanged.
- `rl_engine/models/deepseek_v41/attention.py` (2 lines, `sparse_attention()`) and
  `compressor.py` (1 guard): both belong to the branch's ROCm model, which moves with the rename
  in section 1. `attention.py` is already in the conflict list.

## 5. M0 and M5 on dsv4.1-rocm (contract, vision)

New files only on ROCm-only paths (`rl_engine/backends/rocm/vision/`, `rl_engine/reference/vision/`,
`rl_engine/models/deepseek_v41/{contract,vision,image_processor}_rocm.py`,
`rl_engine/reference/moe/dsv41_router_vl.py`, `examples/operators/dsv41_rocm_contract/`,
`scripts/*_rocm.py`, `tests/**/*rocm*.py`).

M5 changes three existing branch files, all ROCm-only: `rl_engine/backends/rocm/moe/dsv41_router.py`
(per-token image bias in the top-k kernel), `rl_engine/models/deepseek_v41/moe_rocm.py`
(`bias_vl` loading) and `rl_engine/models/deepseek_v41/model.py` (`vision=True`,
`image_embeds`). With vision off, every output is byte-identical to before. `model.py` moves
with the package rename in section 1.

## Regenerating the list

```bash
git fetch upstream main
B=$(git merge-base HEAD upstream/main)
# files that conflict on merge
git merge-tree --write-tree --name-only --no-messages HEAD upstream/main | tail -n +2
# files changed on both sides
comm -12 <(git diff --name-only $B HEAD | sort) <(git diff --name-only $B upstream/main | sort)
# existing files the branch changes (take effect silently on merge)
git diff --name-status --diff-filter=MDR $B HEAD
```
