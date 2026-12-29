# QW4-45 · Qwen4 PLE ablations

[Issue #923](https://github.com/RL-Align/RL-Kernel/issues/923) assigns four checks to this row.
The [probe](../../rl_engine/validation/ablation/qwen4_ple.py) measures lookup bytes, the layer-2
residual and the outgoing convolution history independently. **All 14 controls passed on
an NVIDIA H100 NVL.** Clearing the newest convolution slot changed 8,192 history elements
while leaving the entire current residual unchanged. All fixtures use synthetic BF16 weights.

## CPU results

PyTorch 2.15.0+cpu, Windows x86-64, four threads, seed 92345. Inputs are generated
on the CPU and rounded to BF16. The two projection matrices use a normal distribution
with standard deviation 1/√2048. All other weights and hidden inputs use 0.1.
Each count below is the number of BF16 elements with different raw bits. The JSON
also gives element counts, first changed coordinates, maximum absolute differences
and relative L2 errors. Signed zeros differ. Nonfinite observations fail the check.

| Change from the corresponding control | Lookup | Residual | History |
| --- | ---: | ---: | ---: |
| Repeat the same packed inputs | 0 | 0 | 0 |
| Change the neighboring request, compare only the untouched request | 0 | 0 | 0 |
| Insert an empty request between the two sequences | 0 | 0 | 0 |
| Dense BF16 → 128 padded host shards | 0 | 0 | 0 |
| Send one colliding bigram to a private row | 128 | 8,013 | 8,148 |
| BF16 → E4M3FN → BF16 | 38,589 | 137,885 | 136,881 |
| Restored FP8 values, dense → shards | 0 | 0 | 0 |
| Preserve both histories at the split, fixed projection shape | 0 | 0 | 0 |
| Reset the second request's history at the same split | 0 | 8,151 | 65,536 |
| Clear only the newest slot before decode | 0 | 0 | 8,192 |
| Change the eager projection batch from 20 to 18 + 2 | 0 | 0 | 4 |

**The newest-slot fault leaves the current output unchanged.** The four-tap convolution uses
dilation three. At the first decode token it reads history slots 0, 3 and 6, plus the new input.
Clearing slot 8 therefore first changes outgoing slot 7. Resetting the entire second history
changes the residual at packed token 19. The first request stays bitwise identical in both
cases. All coordinates are zero-based.

The fixed-shape control splits two ten-token requests into segments of length `(9, 1, 9, 1)`.
The two one-token segments receive the saved prefix histories. This preserves projection
shape and row order. A separate execution projects 18 prefill rows followed by two decode
rows. On this CPU the latter changed four of 147,456 history elements, first at
`[0, 3, 0, 201]`, with maximum absolute difference `3.05176e-5`. Disabling oneDNN for a
diagnostic rerun eliminated the four differences. The BF16 path uses the caller's
CPU backend settings. The probe checks every returned history byte against the expected
one-slot shift and rejects writes to the supplied state.

## What each comparison holds fixed

- **Hash collision.** With independent EOS prefixes and the published vocabulary base of
  10,000,000, tokens 190 and 1467 share only bigram head 0 at global row 6,416,192. The
  forward experiment uses base 101 and 2,206 rows. Tokens 2 and 9 share only head 0 at row
  61. For this two-token comparison, redirect only the second token's head 0 to row 62.
  Its 128 values change. The other heads and the first request are unaffected.
- **Storage.** Convert the frozen table to `float8_e4m3fn` with unit scale on the host,
  then restore BF16 before lookup. Projection weights, IDs and arithmetic stay fixed.
  This measures rounding sensitivity. Production FP8 checkpoint scales and kernels
  remain outside this experiment.
- **Placement.** The hidden width is 2,048 with four streams and 16 embedding heads of
  width 128. The full comparison has 40,960 lookup and 163,840 residual elements.
  The checkpoint adapter uses logical spans of 20 rows with three extra physical rows
  per shard. Unused storage contains NaNs. The CUDA run also compares a device-resident
  table with the dense host path. This is a single-process check. Distributed gather
  ordering belongs to QW4-35.
- **Numerical reference.** Promote the same BF16 inputs to FP32 for the eager host
  reference with autocast and oneDNN disabled. Keep both reference outputs in FP32.
  The shared [WS1](../../docs/contracts/ws1-numerical-precision-standard.md) reduction
  inequality applies elementwise. CPU split-batch lookup must match exactly and both
  outputs must pass FP32 accuracy.

| CPU candidate vs FP32 | Violations / elements | Maximum absolute error | Maximum relative error |
| --- | ---: | ---: | ---: |
| Residual | 0 / 163,840 | 0.007133 | 68.12 |
| History | 0 / 147,456 | 0.025290 | 0.00975 |

The largest residual ratio occurred at a reference value of `9.09e-6`. The absolute
error there was `6.19e-4`. The verdict uses `abs(error) <= atol + rtol * abs(reference)`
with the repository's resolved tolerances, here 0.05 and 0.02.

## CUDA results

NVIDIA H100 NVL (SM90), Linux x86-64, driver 595.112.07, CUDA 12.9, Python 3.12.3,
PyTorch 2.8.0+cu129 and Triton 3.4.0. The fixture uses seed 92345, four streams and
width 2,048. Each cell counts changed BF16 elements over elements compared.

| Comparison | Lookup | Residual | History |
| --- | ---: | ---: | ---: |
| Repeat, empty request or fixed-shape resume, each | 0 / 40,960 | 0 / 163,840 | 0 / 147,456 |
| Change a neighbor or decode the second request alone, each | 0 / 20,480 | 0 / 81,920 | 0 / 73,728 |
| Device vs host, device vs shards or restored FP8 vs its shards, each | 0 / 40,960 | 0 / 163,840 | 0 / 147,456 |
| 9+1 or 3+4+3 tokens per request, each | 0 / 40,960 | 0 / 163,840 | 0 / 147,456 |
| Redirect only the second colliding bigram | 128 / 4,096 | 8,020 / 16,384 | 8,159 / 147,456 |
| BF16 → E4M3FN → BF16 | 38,589 / 40,960 | 142,727 / 163,840 | 137,423 / 147,456 |
| Reset the second history | 0 / 40,960 | 8,162 / 163,840 | 65,536 / 147,456 |
| Clear its newest slot | 0 / 40,960 | 0 / 163,840 | 8,192 / 147,456 |

The ten equivalence controls matched bitwise. The four intentional changes affected
the expected tensors. The newest-slot fault first appeared at history `[1, 7, 0, 0]`.
The 20 vs 18 + 2 split produced zero history differences on CUDA.

| CUDA candidate vs FP32 | Violations / elements | Maximum absolute error | Maximum relative error |
| --- | ---: | ---: | ---: |
| Residual | 0 / 163,840 | 0.00390953 | 39.7900 |
| History | 0 / 147,456 | 0.0146270 | 0.005949 |

The largest residual ratio occurred at a reference of `8.98e-6`, where the absolute
error was `3.57e-4`. All 311,296 dense baseline values satisfied the same WS1 bound as on CPU.
The regular run and the run with Compute Sanitizer 2025.2.1.0 produced byte-identical
probe JSON. Memcheck reported zero errors for the standalone probe. Each run passed
the same 22 tests outside the sanitizer, with zero skips. Racecheck was not run.

### Arithmetic

The QW4-11 wide path promotes BF16 projection inputs to FP32 and traverses K in
32-element blocks with TF32 disabled in the dot. A 16×64 tile handles short inputs
at this geometry. The larger case uses 64×64. Gate and convolution use fixed
reductions and disable FP fusion. The normalized convolution input crosses a BF16
boundary even during prefill. The residual and outgoing history are BF16.

The checked wrapper uses host synchronization for validation and does not support
CUDA graph capture.

## Reproduce

The H100 run used the probe at local revision `6403d828` on `d2ee3873` with
[QW4-10](https://github.com/RL-Align/RL-Kernel/pull/1038) at `27eb25c1` and
[QW4-11](https://github.com/RL-Align/RL-Kernel/pull/1014) at `5759a967`.
The probe and tests at `4106796f` matched that run. Staging `ae642c06` includes
the same QW4-10 hash implementation. Only QW4-11 needs to be added.

The updated probe calls `ple_forward_cuda(..., state=state)`. At `5759a967` the
public `wide` argument defaulted to true. At `a08881db` the wrapper selects wide
arithmetic internally. CPU checks verified both signatures and state forwarding.
The H100 results above cover `5759a967` only. Repeat the CUDA checks with the
merged QW4-11 revision once available. Fixed-layout CUDA graph replay remains
outside this probe.

Run in Bash from this PR's checkout with PyTorch, NumPy, tabulate and pytest.
The commands export a temporary source tree and leave the checkout unchanged.
To check the newer wrapper, set `forward` to `a08881db5da879e26f4908ad81e407b549a9c056`.

```bash
set -euo pipefail
forward=5759a967b00381a18e58f9995eafea0db5b4b074
if ! git cat-file -e "$forward^{commit}" 2>/dev/null; then
    git fetch --no-tags https://github.com/RL-Align/RL-Kernel.git refs/pull/1014/head
fi
git cat-file -e "$forward^{commit}"
dest=$(mktemp -d)
echo "Temporary sources in $dest"
git archive HEAD configs examples rl_engine tests/conftest.py \
  tests/validation/ablation pyproject.toml | tar -xf - -C "$dest"
git archive "$forward" \
  rl_engine/kernels/ops/{cuda,pytorch}/engram/qwen4_ple.py \
  rl_engine/backends/shared/triton/embedding/qwen4_ple_{lookup,gate,conv}.py \
  tests/ops/engram/test_qwen4_ple_handoff.py | tar -xf - -C "$dest"
cd "$dest"
python -m pytest -q -ra tests/validation/ablation tests/ops/engram/test_qwen4_ple_handoff.py
python -m rl_engine.validation.ablation.qwen4_ple --device cpu
```

On Linux with NVIDIA CUDA and matching Triton, continue in that shell.
The last command requires Compute Sanitizer on PATH.

```bash
python -m rl_engine.validation.ablation.qwen4_ple --device cuda
python -m pytest -q -ra tests/ops/engram/test_qwen4_ple_handoff.py tests/validation/ablation/test_qwen4_ple.py
compute-sanitizer --tool memcheck --error-exitcode 86 --log-file memcheck.txt \
  python -m rl_engine.validation.ablation.qwen4_ple --device cuda
```

With the three dependency regression cases, the CPU suite passed 81 tests with
three CUDA-only skips on each of the two QW4-11 revisions. Both full-width CPU
reports matched the original fixture. If an operator or its parent package is
absent, the five CPU integration cases skip and the CLI names the missing module.
Unrelated import errors still propagate. No model checkpoint, training engine,
vLLM server or logprob comparison is involved.
