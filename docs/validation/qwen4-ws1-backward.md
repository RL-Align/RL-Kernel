# Qwen4 WS1 backward validation (QW4-31)

The [Qwen4 roadmap](https://github.com/RL-Align/RL-Kernel/issues/923) starts with
three GDN layers followed by one QSA layer. The PLE config ID is one-based.
ID 2 corresponds to `model.language_model.layers.1.ple` in the checkpoint.

Run the reduced fixtures from the repository root with

```bash
python -m pytest -q tests/validation/models -k qwen4 -ra
python -m tools.validation.models.qwen4_ws1_backward --device cpu --output artifacts/qw4-31-cpu.json
```

The four-layer test uses width 16, four HC streams, an untied LM head, fixed
expert routes, precomputed PLE lookup IDs and a short sequence within the QSA
budget. The CPU reference uses the repository's GDN sequence, a stream-wise HC
mix and explicit causal attention. The candidate uses a separate GDN recurrence,
a vectorized HC mix and PyTorch SDPA. The 40-layer test repeats this small
geometry to exercise every layer boundary. The CUDA test runs the four-layer
BF16 PyTorch fixture when a CUDA device is available.

These tests exercise the checker. They share some components, including the
synthetic MoE and PLE implementation. Qualification on released weights still
requires the QW4-03 VeOmni reference and the QW4-29 text chain with the actual
WS1 operators.

## What the evidence covers

The CLI records the environment, checkout revision and dirty state when Git is
available, input IDs, seed vector, and per-tensor errors and violation counts.
The fixture uses CPU RNG seed 923, width 16 and two fixed routed experts plus
the shared expert. BF16 runs use both the eleven-token request and a 33-token
request formed by repeating its IDs and cotangents three times. The latter
exposes a gradient regression if the convolution is rounded before SiLU.
CUDA runs require a BF16-capable NVIDIA
device. The following command fails if CUDA is unavailable.

```bash
python -m tools.validation.models.qwen4_ws1_backward --device cuda --output artifacts/qw4-31-cuda.json
```

| Check | CPU | CUDA |
| --- | --- | --- |
| Four layers, BF16 vs same-source FP32 CPU reference | Yes | Yes |
| Four layers, two BF16 runs with matching weights, raw bits | Yes | Yes |
| Four and forty layers, FP32 diagnostic vs FP32 reference | Yes | No |
| Directional finite differences, strided replay and future-token isolation | pytest | No |

The fixture tests the VJP of a selected-logprob vector. For finite differences
the K/V quantizer is linearized at its measured output with unit slope. The
test covers five parameter directions at two step sizes. The actual quantizer
is checked separately against a scaled-midpoint E2M1 oracle with even ties
and E4M3FN scales clamped to [2^-9, 448] per 16 elements.

TF32 and autocast are disabled during validation. Following QW4-18, widen the
projected QKV and convolution weights to FP32 before the causal convolution.
SiLU and the recurrent update stay in FP32. Cast the token result to the
activation dtype before gated normalization. The HC combination, router softmax
and log-softmax use FP32. Both reduced HC paths use the repository's software
`fma_f32` for write-back, a single cast to the residual dtype and the FP32
multiply-add VJP. This shared reference does not qualify a CUDA kernel. The candidate stores
projections and parameter gradients in the model dtype. PyTorch owns GEMM,
convolution, SDPA, reductions, transcendentals and shared gradient accumulation.
Exact replay only measures the recorded combination of device, libraries
and input. The fixture makes no guarantee across packing, chunking, kernels
or platforms. It creates no custom kernels and measures no speedup.

## Adapter contract

Wrap each text model as an independent `torch.nn.Module` with its trainable
parameters on one device and no gradient hooks on trace tensors. Its forward takes
one flat int64 token vector and returns `(raw_logits, trace)`. Use matching
parameter names and shapes, replay the same positions, expert routes and QSA
block IDs, and disable dropout. The checker gathers the selected token at
each row from FP32 log-softmax and differentiates the result with the same
FP32 seed vector on both sides. A zero seed entry masks that row's loss.

```python
from rl_engine.validation.models.qwen4_ws1_backward_chain import check_backward_chain

report = check_backward_chain(
    golden, candidate, token_ids, target_ids, seed,
    num_layers=4, frozen_ple=table_names,
)
assert report.passed, report.first_mismatch
```

Supply every frozen PLE table or shard name in `table_names`. Registered
buffers and frozen parameters are supported. The FP32 adapter can share
a read-only BF16 table and cast the looked-up rows. Every other parameter,
including PLE projections, normalization weights and convolution, must be
trainable and connected to the objective. The checker detects table
replacement and ordinary in-place writes via PyTorch version counters.
Both adapters must expose the same logical trainable leaves. Resolve any
intentionally unused leaves, such as a disconnected indexer under fixed
selection, explicitly with the model owner before running this check.

Use `backward_boundaries(num_layers)` for the complete set of trace keys.
Prefix each suffix below with `layers.{zero_based_index}.`. Return the live
tensors used by the graph, before any detachment or diagnostic copies.

| Trace suffix | Tensor |
| --- | --- |
| `hc_attention`, `hc_moe` | Mixed input to each sublayer |
| `gdn` or `qsa` | Attention update before HC write-back |
| `qsa.k_in`, `qsa.v_in` | K and V at the input of the FP4 round-trip |
| `qsa.k_out`, `qsa.v_out` | Corresponding fake-quantized tensors consumed by attention |
| `moe` | Combined expert update before HC write-back |
| `ple` | Residual-inclusive PLE output on the PLE layer |

Select a request that changes at least one K and V value through rounding
and produces nonzero gradients on both. For QW4-21's identity STE the
gradient entering each round-trip input must equal the output gradient cast to
the input dtype. The checker enforces this separately on both graphs.

## Reading the result

For accuracy, upcast the candidate's stored weights to FP32 for the golden
run. The checker uses the [WS1 numerical contract](../contracts/ws1-numerical-precision-standard.md)
for logprob and gradient tolerances. Use `exact=True` for same-dtype replay
to compare native gradient bits and FP32 selected-logprob bits, including signed
zero. Numerical failures are available in `report.comparisons`, ordered by
selected logprob, reverse layer boundaries and then named parameters.
Invalid inputs, missing gradients, a detached path or a failed local STE
check raise `ValueError` before a numerical verdict. A wholly zero gradient
where the reference has representable nonzero entries also fails as a
coverage error, independently of the WS1 tolerance.

## Controlling gradient storage

The default uses `autograd.grad` and keeps both sets of gradients on CPU.
For a larger model, pass an existing private directory as `scratch_dir` to
`check_backward_chain` or run

```bash
python -m tools.validation.models.qwen4_ws1_backward --device cpu --scratch-dir . --output artifacts/qw4-31-streamed.json
```

The checker verifies free space for the reference trainable gradients in their
native dtype. It writes them to one temporary file, then reads them back by
parameter name as each candidate gradient becomes available. Comparisons use
blocks of at most 2^22 elements. The file contains raw gradients and closes
on return or exception. Use a trusted local filesystem with extra free space.
The per-parameter hooks restore existing gradients on exit. Existing
post-accumulation hooks are unsupported. Start with `.grad = None` to minimize
memory. Use this mode on a dedicated model outside a concurrent training loop.

For exact replay, passing the same model twice saves a second set of device
weights. The adapter must start each pass with fresh state. Both passes check
registered tensor identity, version and trainability. Accuracy still requires
independent trainable weights.

Streaming releases completed parameter gradients early. Autograd may still
hold several at once. Budget for both models in accuracy mode, activations,
the shared table, trace gradients, comparison buffers and device workspaces.
This checker does not shard weights across devices. The CLI records peak
allocated CUDA tensor bytes when run on CUDA.
