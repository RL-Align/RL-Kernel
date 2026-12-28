# Wan native reference

[RFC #1352](https://github.com/RL-Align/RL-Kernel/issues/1352) uses the native
runs to measure rollout–training drift and a separate Diffusers calibration to
set the limits for rows 14 and 15. The [H100 report](wan-native-reference-h100.json)
includes source and input digests, per-operator errors and all 10 steps.

## Row 03(a) · Native runs

Each process ran 10 steps twice per mode with identical BF16 weights, UMT5
features and RNG state (V1 step 1, prompt 0, rollout 0). vLLM-Omni kept
fractional timesteps. The Diffusers trainer used integers. Both used Flash
SDPA. Each rollout probe recorded 60 Flash Rotary calls and no fallback.

Only cold run A was timed. Errors are maximum absolute log-probability differences
over steps 0–8 for 1.3B and 3–4 for 5B. Eager and compiled compare each rollout
with the trainer on that rollout’s actions. The fixed-action column compares
both modes on identical eager transitions.

| Fixture | Eager | Compiled | Fixed actions | Denoise (ms) | Train (ms) | Extra peak GiB (denoise / train) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `wan13-short` | 6.314e-4 | 1.016e-3 | 1.137e-3 | 201.55 | 1,940.72 | 0.251 / 2.829 |
| `wan13-long` | 1.188e-3 | 1.542e-3 | 1.789e-3 | 1,478.29 | 7,981.51 | 0.866 / 9.867 |
| `wan5-recipe` | 1.000e-4 | 1.712e-4 | 1.486e-4 | 106.43 | 944.29 | 0.128 / 10.561 |

**Timing.** On one H100 (CUDA 13.0, PyTorch 2.14.0, Triton 3.8.0), alternate
compiled denoising and eager training for three rounds of 5 warm-ups and 20
synchronized steps per arm. Report median wall time for one CFG pair at the first
scored step and peak memory above the warm baseline. Compare medians within a job.
Training includes DanceGRPO backward (advantage +1), single-rank FSDP1 and gradient
checkpointing. Train rank-16 LoRA with FP32 master factors on 1.3B and all weights
on 5B. Exclude rewards, optimizer updates and adapter sync.

### Compilation and replay

A, B and C started with empty caches. A fourth process reused B’s cache and hit
both FX graphs. Eager outputs matched throughout. The table shows SHA-256 prefixes
of the compiled CFG velocity at step 0 and how often the warm velocity matched B.

| Fixture | Cold A | Cold B | Cold C | Warm B | Matching steps |
| --- | --- | --- | --- | --- | ---: |
| `wan13-short` | `950519dd3e5a` | `dd6b52187850` | `f0e09aaae02e` | `2cc4908485b7` | 0/10 |
| `wan13-long` | `d5d46cc250b5` | `d5d46cc250b5` | `d5d46cc250b5` | `d5d46cc250b5` | 10/10 |
| `wan5-recipe` | `6eab39fc0fcb` | `1714d5410afe` | `e774ed265bc5` | `33fe5c31a4c9` | 0/10 |

Three of 12 processes showed drift between compiled passes. The largest
absolute velocity differences at step 0 were 0.203125 and 0.3125 for
`wan13-short` (A, C) and 0.234375 for `wan5-recipe` (B).

Separate step-0 controls reproduced all 12 hashes by setting Triton reduction
sizes. Each pair below differed only in `R0_BLOCK` for one fused LayerNorm.
The last column gives the fraction of CFG velocity elements that changed.

| Fixture and comparison | LayerNorm | Blocks and CFG branches | `R0_BLOCK` | Max absolute velocity difference | Changed |
| --- | --- | --- | --- | ---: | ---: |
| `wan13-short`, cold B vs warm B | Pre-FFN | 1–29, both | 512 → 256 | 0.28125 | 73.79% |
| `wan5-recipe`, cold B vs warm B | Pre-cross-attention | 0, positive | 1024 → 512 | 0.234375 | 64.54% |
| `wan5-recipe`, independent first call vs repeat | Pre-FFN | 0, positive | 1024 → 512 | 0.25 | 65.23% |

In the last pair, only 409 of 8,110,080 LayerNorm outputs changed. Pinning
the same reductions in cold and warm processes gave identical step-0 velocities
on all three fixtures. These settings reproduce the hashes. The original runs
did not record the reduction size of every launch.

## Row 03(b) · Calibration

[Dataset][data] (261 data files, 129.85 GiB) · [Download and replay][guide] · [SHA256SUMS][sums]

```bash
export WAN_DATASET=oahihzoug/rl-kernel-wan-row03b-calibration
export WAN_REVISION=f847a12851397047e7331116810e45ca4803f77d
# SHA-256 of SHA256SUMS
# f3cee6e0b7dc1c2f1ec7b17ba8a7d305939ac942403c0a32ad04ee0ab8268739
```

Eager Diffusers uses deterministic algorithms, Flash SDPA for BF16 and Efficient
SDPA for FP32. Both runs share the BF16 weight values, inputs and upstream gradient.
Each limit is twice the largest calibration error for one tensor and metric
(relative L2 or maximum absolute error divided by FP32 RMS). Block 15 contributes
29 forward tensors, 3 input gradients and 27 parameter gradients. Full-model
checks cover positive, negative and CFG velocities, including LoRA on 1.3B.

| Fixture | Calibration | Holdout | Regression | Limits | Checks passed | Block ms (forward / with backward) | Peak GiB with backward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `wan13-short` | 6 | 1 | 0 | 130 | 130/130 | 4.96 / 17.78 | 1.57 |
| `wan13-long` | 6 | 1 | 0 | 130 | 130/130 | 29.23 / 115.32 | 4.85 |
| `wan5-recipe` | 16 | 4 | 1 | 124 | 620/620 | 2.73 / 9.52 | 1.21 |

The 28 calibration samples set 384 limits. Holdouts and the regression sample
account for all 880 checks. Two CPU processes reproduced the frozen files byte
for byte. Block medians pool the timed BF16 calibration steps under the protocol
above. Peaks are total PyTorch allocations.

**5B regression.** The first six calibration samples (`p0`–`p2`) missed step 0.
On `p3-s0`, the normalized peak error for `grad.hidden_states` was 0.155299,
17% above the initial limit of 0.132810. Before any strict comparison, we
expanded calibration to 16 samples covering steps 0–4 and kept `p3-s0` out
of calibration as a regression check. The frozen limit is 0.191490.
All four holdout samples from `p9` and `p10` passed both sets of limits.

**Independent replay.** One fresh H100 process per fixture replayed 11 samples
in total (4 calibration, 6 holdout, 1 regression). All 11 upstream gradients
matched. At each precision, 364 forward tensors and 330 block gradients matched
the release. We verified 508 tensors individually and 880 through 32 group
digests. All 1,388 BF16–FP32 error measurements were unchanged and within the
frozen limits. The closest was `grad.norm2.weight` on `wan13-short/p3-s4`
at 87.90% of its normalized peak limit.

## Reproduce

Use the [pinned environment][guide] with VeRL-Omni `c5e99261b882` and vLLM-Omni
`6039984e397d`. Set `WAN_WEIGHTS_ROOT` to the parent of both [row 01 snapshots][weights]
and `VERL_OMNI` to the VeRL-Omni checkout. Run from the repository root with the
[MAGI-2 capture harness](https://github.com/RL-Align/RL-Kernel/pull/1309).

```bash
set -eu
helpers=$(mktemp -d)
magi=830b0a162e891890bf921a68bd20dc8b60911262
curl -fsSL "https://raw.githubusercontent.com/RL-Align/RL-Kernel/$magi/rl_engine/models/magi2/reference_capture.py" \
    -o "$helpers/magi_reference_capture.py"
export PYTHONPATH="$helpers:$VERL_OMNI/tools/consistency_checking:${PYTHONPATH:-}"
for fixture in wan13-short wan13-long wan5-recipe; do
    python -m tools.validation.models.wan_native_reference "$fixture" \
        --root "$WAN_WEIGHTS_ROOT" --out artifacts/wan-native
done
```

For cold runs, set `TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR` and
`CUDA_CACHE_PATH` to fresh directories per fixture and process. Disable remote
caches, use separate output directories and reuse B’s caches for the warm run.
Check input and RoPE digests before comparing velocities.

The [guide][guide] covers CPU verification, CUDA replay and single-block timing.
`wan_calibration time` needs only the 120.35 MiB default subset and the pinned
checkpoint.

[data]: https://huggingface.co/datasets/oahihzoug/rl-kernel-wan-row03b-calibration/tree/f847a12851397047e7331116810e45ca4803f77d
[guide]: https://huggingface.co/datasets/oahihzoug/rl-kernel-wan-row03b-calibration/blob/f847a12851397047e7331116810e45ca4803f77d/DOWNLOAD.md
[sums]: https://huggingface.co/datasets/oahihzoug/rl-kernel-wan-row03b-calibration/blob/f847a12851397047e7331116810e45ca4803f77d/SHA256SUMS
[weights]: https://github.com/RL-Align/RL-Kernel/blob/f9c48695e7fce2253f3efe9fc0fe9cb40aac9cbe/rl_engine/models/wan/checkpoint.json
