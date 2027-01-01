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
trainable. All PLE projections must remain connected to the objective. The checker detects table
replacement and ordinary in-place writes via PyTorch version counters.
Both adapters must expose the same logical trainable leaves. Pass any known
disconnected parameter names in `unused_parameters`. These names must be
unique and trainable. Both graphs must yield `None` for each declared leaf.
Even a materialized all-zero gradient fails this check. The returned
`report.unused_parameters` lists the names separately from the numerical
comparisons.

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
the input dtype, bit for bit including signed zero. The checker enforces this
separately on both graphs.

## Unsharded VeOmni text adapter

Use two independently loaded decoders in eval mode with untied output heads.
Freeze the PLE shards and install the QW4-07 K/V hook before calling `eval()`.
Keep the decoder exclusive to the checker during each call. It installs temporary
hooks on live tensors and runs with gradients enabled, without a cache. It does
not install operators, load weights, or change routing. Use the same unpadded
token vector as QW4-29 with implicit positions starting at zero. Supply T−1
finite FP32 cotangents for the T−1 next-token scores. No last-to-first target
is included.

```python
from rl_engine.validation.models.qwen4_veomni_backward import (
    VeOmniBackward,
    check_veomni_backward,
)

reference = VeOmniBackward(reference_text, reference_head)
candidate = VeOmniBackward(candidate_text, candidate_head)
report = check_veomni_backward(
    reference, candidate, token_ids, cotangents, exact=True, scratch_dir=scratch_dir
)
assert report.passed, report.first_mismatch
```

Use `exact=True` for native-bit comparisons of two BF16 models or repeated
execution of one model. For WS1 accuracy use a separate FP32 upcast of the same
stored weights and omit `exact`. Arrange any necessary route replay in the
providers. The adapter compares ordered expert IDs at dispatch and compact
QSA token selections, including padding. A difference aborts the comparison.
It also checks the three integer PLE lookup buffers. On CUDA, the K/V hook
must report the QW4-21 CUDA backend. Other operator provenance and checkpoint
identity still require separate verification.

The selected-logprob objective has no auxiliary indexer loss. VeOmni's
integer top-k indices disconnect `index_qk_proj.weight`, `q_layernorm.weight`
and `k_layernorm.weight` under each QSA indexer. All packed expert matrices
still require gradients, even if some individual expert rows are unused.
For the published layout the expected inventory is

| Depth | PLE shards frozen | PLE integer buffers | Disconnected indexer parameters | Parameter gradients | Activation gradients |
| --- | --- | --- | --- | --- | --- |
| 4 | 128 | 3 | 3 | 104 | 21 |
| 40 | 128 | 3 | 30 | 941 | 201 |

PLE lives at `layers.1`. The checkpoint stores 1,250,028 rows per shard.
VeOmni allocates 1,250,304. Use the checkpoint row count for shard selection
and compare both models in the same layout after loading. This adapter targets
a single eager request. Packed requests, distributed sharding and losses that
train the indexer need a separate contract.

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
blocks of at most 2^22 elements. Large aligned reference gradients are
memory-mapped privately so the comparator can visit them without first
allocating a second full host tensor. The file contains raw gradients and closes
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

### Compare with a saved QW4-03 reference

The ordinary CPU fixtures need no external model loader. For the optional
real-weight CLI, start from a clean, disposable **QW4-03** tree. Use the
[staging instructions at #1590](https://github.com/JLiu4Coding/RL-Kernel/blob/f0ffb5454d6bb4c19d73d9603122474d9f1c21ac/docs/validation/qwen4-reference-golden.md)
at `f0ffb5454d6bb4c19d73d9603122474d9f1c21ac`, including its checkpoint
verifier. Stop after the source check. No checkpoint download, CUDA build or
reference capture is needed for preflight. Use the following pins together.

| Dependency | Revision | Purpose |
| --- | --- | --- |
| QW4-02 #1002 | `b10f3afed1ef3d79183798750978f5f7a092e05f` | Trace schema with PLE ID 2 |
| QW4-29 #1272 | `c24de5b861072235b4e66eb455d005c7d179dc74` | Matching forward adapter |
| VeOmni | `3336c403bc86e68927bbc1259571402333e0facb` | Eager text model |
| Transformers | `5.16.1` | Qwen4ExpTextConfig |

In a Bash shell, set `QW431` to the absolute path of this PR checkout,
`stage` to the disposable QW4-03 directory and `REFS` to the absolute parent
of the trusted `golden4` and `host40` exports. Keep the staged VeOmni source
on PYTHONPATH. Copy only the comparator and its three supporting modules
plus the streaming helper as shown below. The worktree is read-only here.

```bash
set -euo pipefail
cd "${stage:?set stage to the QW4-03 staging directory}"
test -f rl_engine/validation/models/qwen4_reference_golden.py
test -f tools/validation/models/qwen4/reference_golden.py
export PYTHONPATH="$PWD:$PWD/upstream${PYTHONPATH:+:$PYTHONPATH}"
for file in _qwen4_gradient_stream qwen4_ws1_backward_chain qwen4_saved_backward qwen4_veomni_backward; do
    cp "${QW431:?}/rl_engine/validation/models/$file.py" rl_engine/validation/models/
done
cp "$QW431/tools/validation/models/qwen4_compare_backward.py" tools/validation/models/
hash=52b0717b8ea02c1306c84b0c3b64a844a4d79deaa416b7436b33b3c32e851575
compare_backward() {
    python -m tools.validation.models.qwen4_compare_backward "${REFS:?}/$1" \
        --depth "$2" --weight-hash "$hash" "${@:3}"
}
compare_backward golden4 4 --preflight
compare_backward host40 40 --preflight
```

Each directory needs `manifest.json`, `forward.json`, `request.safetensors`
and `decisions.safetensors`. Verify the manifest independently. Both live
passes require the same manifest bytes that preflight validated. For the
recorded 11-token exports the manifest SHA-256 values are
`7fbf220bf3f39d0a0636b9696e27073d8d2409a1891fc8b40b1fe604c8091af0` (4)
and `3fd180d1274bc1897911ae834e43f909478533c087ae96f538da84e608e83d15` (40).
Expect 125 and 1,142 gradients. Preflight checks pinned sources, the request,
payload integrity, trace provenance and the layout against a meta model.
It does not verify a local checkpoint or exercise CUDA.

#### Live comparison on a CUDA host

Use a compatible CUDA build of `rl_engine._C` in the staged `rl_engine/`
directory. The QW4-21 wrapper checks for all three symbols before loading
weights. The historical run used a standalone binding from `7d2e38e7`.
Keep the same shell and set `HF` to the verified local snapshot directory.
Use fresh report paths.

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=6 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -c 'from rl_engine.backends.cuda.quant.nvfp4_kv_quant import Nvfp4KvQuantCudaOp; Nvfp4KvQuantCudaOp()'
compare_backward golden4 4 --checkpoint "${HF:?}" --output result4.json
compare_backward host40 40 --checkpoint "$HF" --output result40.json
```

Both passes must match. The default checks forward values bitwise and
compares SHA-256 over each gradient's contiguous logical bytes. A failed
digest identifies the tensor in report order. For elementwise error statistics
supply the complete export with `--full-gradients`. The adapter observes
live routing and QSA choices without forcing the reference decisions.

#### Reading a new report

A live invocation reserves its output before preflight. On an ordinary Python
exception the CLI writes a failed report, preserves earlier passes and raises
again. Check `stage`, `error` and the failing pass under `runs`. Route and
selection mismatches include the first differing logical index and both IDs
when shapes and dtypes agree. An abrupt process kill can leave an empty file.
Require `passed: true` and two successful passes.

The report separates the configured eager schedule, state precision and
topology from observed layer types, activation dtypes, indexer weight dtypes,
host PLE storage and QW4-21 hook data. Each QSA call must advance the hook
counter and report the requested backend, recipe, E4M3FN scale format,
group size 16, scale hash and identity STE. The extension digest identifies
the loaded binary. The hook cannot certify internal CUDA launch geometry
or the arithmetic of unrelated eager operators.

#### Single-GPU validation result

These saved results predate the expanded diagnostics and provenance checks.
On 2026-12-28 UTC, one H100 NVL with PyTorch 2.8.0+cu129, nvcc 12.9.86
and driver 595.112.13 ran the 11-token QW4-03 request at HF revision
`849378c8db0d4537b7c6731738147378729d8920`. The candidate used host PLE
and the standalone QW4-21 binding built from RL-Kernel 7d2e38e7.
The independent reference used standalone PyTorch K/V quantization.

| Layers | Parameter gradients | Activation gradients | Matching runs | Peak allocated GiB |
| --- | ---: | ---: | ---: | ---: |
| 4 | 104 | 21 | 2/2 | 10.93 |
| 40 | 941 | 201 | 2/2 | 68.65 |

All forward comparisons had zero absolute error. All gradient digests
matched. The loader checked 128 frozen PLE shards and the comparison
excluded 3 and 30 disconnected indexer parameters respectively.
The 33-token case was exercised with synthetic weights only.
