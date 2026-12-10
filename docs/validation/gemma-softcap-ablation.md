# Gemma 4 logit-softcap ablation

This fixed-replay diagnostic addresses `ablation_logit_softcap` in
[Gemma 4 RFC #415](https://github.com/RL-Align/RL-Kernel/issues/415). It uses
the same logits, active target IDs, and PyTorch selected-logprob reference for
every arm. It is a Gemma-specific overlay and does not change the existing
attention A0–A7/C0–C2 or module debug matrices.

The baseline uses `NativeFinalLogitSoftcapOp`: FP32 `30 * tanh(logits / 30)`
before vocabulary reduction. Three negative controls change one condition:

| Arm | Change |
| --- | --- |
| `disabled` | Omit softcap before the logprob reduction. |
| `bf16_arithmetic` | Compute division, tanh and multiplication in BF16, then reduce in FP32. |
| `after_logprob` | Apply softcap to the selected logprob after reduction; the result is a deliberately invalid, unnormalized score. |

The `control` repeats the baseline. Each arm reports raw-bit mismatch counts,
first mismatch coordinates, and absolute drift statistics for active pre-LSE
logits and selected scores. `first_drift_stage` identifies the first of these
two observed boundaries. A fault can be numerically invisible for particular
inputs; zero mismatch is reported as such rather than forced to fail. Coordinates
are in the original logical tensor shape. Inactive rows are excluded from the
metrics and their target IDs are ignored.

From a checkout with PyTorch installed:

```bash
python -m rl_engine.validation.ablation.gemma_softcap --device cuda --dtype bf16 \
  --rows 4 --vocab 262144 --seed 415 > softcap-ablation.json
python -m pytest tests/validation/ablation/test_gemma_softcap.py -q
```

Use `--device cpu` for a CPU run. Inputs are generated on CPU from a fixed seed,
then copied to the selected device. The JSON records input shape, dtype, seed,
scale, device and framework versions. `run_softcap_ablation` also accepts
caller-supplied logits, target IDs, and an optional active mask. These inputs must
be finite and contain at least one active, in-range target.

This diagnostic uses the native PyTorch reference softcap and logprob reduction;
it does not execute the Triton kernel, load Gemma weights, test ROCm/CUDA parity,
or establish strict train/rollout agreement. The `after_logprob` score is included
only as a negative control. Results depend on the inputs and runtime, not on a
claim that the same drift must appear on every device or shape.
