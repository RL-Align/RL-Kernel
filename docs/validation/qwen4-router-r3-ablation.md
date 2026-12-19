# QW4-46 Router R3 Ablation

This diagnostic uses the [QW4-27 replay reference](../operators/moe-route-replay.md)
on synthetic Qwen4-shaped router inputs (256 experts, top-8). It measures
selection drift independently of expert outputs, the model head, and the engine
integration.

## Run

From the repository root:

```bash
python -m tools.validation.operators.check_router_r3_ablation --device cpu
python -m tools.validation.operators.check_router_r3_ablation --device cuda
python -m pytest -q tests/validation/ablation/test_router_r3_ablation.py
```

The CUDA command runs the PyTorch reference on a CUDA device, not the native
QW4-26 router. The JSON report records the requested device, PyTorch version,
CUDA build version, and GPU name when applicable.

## Controls

All cases use the same trainer logits and rollout records. Each probe changes
one factor relative to the trainer's native FP32 route with R3 off:

- `r3_on`: replay rollout IDs. One layer intentionally has different rollout
  and trainer choices; replay should restore the rollout's expert sets.
- `bf16_logits_roundtrip`: round trainer logits through BF16, then run the
  same FP32 softmax and top-k. This probes input rounding, not BF16 softmax
  accumulation. One layer contains distinct FP32 scores that tie after rounding.
- `higher_expert_id_on_ties`: reverse only the expert-ID tie rule. One layer
  has an exact tie at the top-k boundary.

Layer 0 is an unchanged control. The three probes first change expert sets
relative to native FP32 at layers 1, 2, and 3, respectively.

## Reading the report

A token contributes one expert-set mismatch if any selected expert changes.
Rates use the number of packed tokens in that layer as the denominator (no rate
is reported for an empty layer). Ordered-ID mismatch counts also include slot
permutations, which alone do not change the expert-set hash. Counts are
reported against both native trainer selection and the rollout record so that a
change relative to native selection is not mistaken for drift from rollout.
First mismatching layer means the lowest layer ID with an expert-set mismatch.

## Follow-up scope

The shared-expert sigmoid gate can change the MoE output without changing the
routed expert IDs. Its on/off comparison and selected-token logprob drift
require an output-producing model path and are not measured by this diagnostic.
No real checkpoint, engine-to-engine comparison, or ROCm AITER/monokernel run
is covered.
