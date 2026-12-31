# Wan native reference

[RFC #1352, row 03(a)](https://github.com/RL-Align/RL-Kernel/issues/1352) measures
log-probability drift between vLLM-Omni rollout and Diffusers training. Row 03(b) sets the limits.

## What is pinned

- [VeRL-Omni CUDA environment](https://github.com/verl-project/verl-omni/blob/c5e99261b882/docs/start/install.md)
  at `c5e99261b882`, vLLM-Omni `6039984e397d`, vLLM 0.33.0 and Diffusers 0.43.0.
  For source exports, set `VERL_OMNI_REVISION` and `VLLM_OMNI_REVISION` to the commit IDs.
- Complete [row 01 snapshots](https://github.com/RL-Align/RL-Kernel/blob/c205a1084e5de0a8f6144b63c093f6bd10ed503c/rl_engine/models/wan/checkpoint.json), including VAE
  files, in `wan2.1-t2v-1.3b/` and `wan2.2-ti2v-5b/` under `WAN_WEIGHTS_ROOT`.

## Run on one CUDA GPU

Run from the repository root with the [MAGI-2 capture harness by daii-0818](https://github.com/RL-Align/RL-Kernel/pull/1309).

```bash
export VERL_OMNI=/path/to/verl-omni
export WAN_WEIGHTS_ROOT=/path/to/wan
helpers=$(mktemp -d)
magi=830b0a162e891890bf921a68bd20dc8b60911262
curl -fsSL -H 'Accept: application/vnd.github.raw+json' \
    "https://api.github.com/repos/RL-Align/RL-Kernel/contents/rl_engine/models/magi2/reference_capture.py?ref=$magi" \
    -o "$helpers/magi_reference_capture.py"
export PYTHONPATH="$helpers:$VERL_OMNI/tools/consistency_checking:${PYTHONPATH:-}"
for fixture in wan13-short wan13-long wan5-recipe; do
    python -m tools.validation.models.wan_native_reference "$fixture" \
        --root "$WAN_WEIGHTS_ROOT" --out artifacts/wan-native
done
```

Each fixture writes `inputs.safetensors`, `rope.safetensors` and `report.json`.
Use separate output directories for cross-process runs. Verify source, weight and
input digests before comparing per-step tensor digests.

## Measurement protocol

- **Inputs** — Run 10 steps twice per mode with identical BF16 weights, UMT5 features and RNG
  state. Preserve the rollout timestep and the trainer's integer cast.
- **Scoring** — Use V1 step 1, prompt 0, rollout 0 and noise level 1.2. Both sides score the
  same actions only within the SDE window (`[0, 9)` on 1.3B, two consecutive steps in `[0, 5)`
  on 5B). Capture 17 eager boundaries and verify SDPA and rotary dispatch outside timing.
- **Timing** — Alternate compiled denoising and eager training for three rounds on one GPU.
  Each arm runs 5 warm-ups and 20 synchronized steps per round. Report median wall time
  for one CFG pair at the first SDE step and peak memory above the warm baseline.
  Compare profiles within a job using ratios of medians.
- **Training** — Use single-rank FSDP1, BF16 compute, gradient checkpointing and DanceGRPO
  (advantage +1). Train rank-16 LoRA with FP32 masters on 1.3B and all weights on 5B.
  Exclude rewards, optimizer updates and adapter sync.

## Results

The [H100 results](wan-native-reference-h100.json) show maximum absolute log-probability
differences. Eager and Compiled compare each rollout with the trainer on that rollout’s
sampled actions. The fixed-action column compares the two modes on identical eager
transitions. Within-process repeat drift was zero.

| Fixture | Eager | Compiled | Fixed actions | Denoise (ms) | Train (ms) | Extra peak GiB (denoise / train) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `wan13-short` | 6.314e-4 | 1.102e-3 | 1.130e-3 | 204.91 | 1,655.96 | 0.251 / 2.829 |
| `wan13-long` | 1.188e-3 | 1.542e-3 | 1.789e-3 | 1,496.72 | 8,025.60 | 0.866 / 9.867 |
| `wan5-recipe` | 1.000e-4 | 1.451e-4 | 1.391e-4 | 107.82 | 766.36 | 0.128 / 10.559 |

## Cross-process reproducibility

For each 1.3B fixture, three processes replayed step 0 on the same H100 with the
same weights, inputs and seed. Eager outputs matched across processes. The table
shows SHA-256 prefixes of the compiled CFG velocity. B and C started with empty
compilation caches. D reused B’s cache.

| Fixture | B (cold) | C (cold) | D (B’s cache) |
| --- | --- | --- | --- |
| `wan13-short` | `dd6b52187850` | `d7fc8e7ad2b2` | `dd6b52187850` |
| `wan13-long` | `d5d46cc250b5` | `d5d46cc250b5` | `d5d46cc250b5` |

On `wan13-short`, B and C first diverged at transformer block 0. Varying
`R0_BLOCK` in two fused LayerNorm kernels reproduced both outputs. Velocity
differences are relative to `(512, 512)`.

| Pre-cross-attention | Pre-FFN | Matching probes | Max absolute velocity difference |
| ---: | ---: | --- | ---: |
| 512 | 512 | B, D | 0 |
| 256 | 512 | C | 0.328125 |
| 512 | 256 | — | 0.328125 |
| 256 | 256 | — | 0.343750 |

At `(256, 512)`, 0.00418% of the pre-cross-attention LayerNorm output elements
in block 0 differed from baseline, as did 75.75% of the final CFG velocity
elements. The separate timing run matched none of the four velocity digests.
