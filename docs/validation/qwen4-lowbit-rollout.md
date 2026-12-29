# QW4-67 low-bit rollout comparisons

[QW4-67](https://github.com/RL-Align/RL-Kernel/issues/923#52-claim-rows)
measures the effect of changing rollout precision. It leaves the strict
BF16 + KV-FP4 path unchanged. Even identical scores count only as a comparison.

## Compare recorded rollouts

Run the BF16 reference and each candidate on one identical unpadded sequence.
Use the same tokenizer, positions, replay decisions, topology and runtime build.
Save those settings with the captures. Read the effective
[QW4-05 profile](https://github.com/RL-Align/RL-Kernel/pull/952)
with `PrecisionPair.from_dict` and supply raw FP32 selected-token logprobs
before sampling corrections or importance weighting.

| Change | Effective rollout setting | Additional evidence |
| :--- | :--- | :--- |
| Routed experts | `rollout_expert_dtype` is `mxfp8` or `mxfp4` | Record the packing recipe and activation format |
| FP8 indexer KV | `rollout.qsa_indexer_dtype` is `fp8` | Provide matched QSA block IDs and record the indexer scale recipe |
| FP8 checkpoint | `rollout.checkpoint_format` is `fp8` | Supply the distinct checkpoint digest, verified BF16 parent and matching frozen PLE digests |

Keep the native attention KV-FP4 setting and recipe, frozen PLE storage and
GDN state precision fixed. For converted or repacked weights with a new
digest, pass the original BF16 digest as `source_weight_sha256` on the
candidate. The check compares declared digests. Obtain the relationship from
the conversion manifest, since a digest alone does not prove lineage.
The original QW4-05 classification survives, including `MIXED_APPROX` for
different endpoints or multiple low-bit axes.

This example uses synthetic CPU tensors. The CUDA label describes a simulated
configuration. The comparator does not launch an engine.

```python
from dataclasses import replace

import torch

from rl_engine.contracts.profiles.precision.qwen4 import Endpoint, PrecisionPair
from rl_engine.validation.models.qwen4_lowbit_rollout import (
    RolloutCapture,
    compare_lowbit_rollout,
)

settings = Endpoint(
    True, "e4m3-per16/example", "float32", "bfloat16", "bfloat16", True, "bf16", "a" * 64
)
base = PrecisionPair(settings, settings, "bfloat16", "cuda", "disabled")
trial = replace(base, rollout_expert_dtype="mxfp8")
ids = torch.tensor([11, 7, 29, 3])
reference = RolloutCapture(base, ids, torch.tensor([-1.0, -2.0, -3.0]))
candidate = RolloutCapture(trial, ids, torch.tensor([-1.0, -2.25, -3.0]))
report = compare_lowbit_rollout(reference, candidate)
assert report["logprobs"]["first_changed_token"] == 2
assert report["logprobs"]["max_abs"] == 0.25
assert report["comparison_only"] and not report["release_gate"]
```

Score `i` predicts token `i + 1`. The optional boolean `mask` selects scores
only. Active scores must be finite and nonpositive. If the FP32 sum of
absolute differences overflows, the comparator recomputes the mean in FP64.
The first changed token is a zero-based position in the full sequence.
The report counts changed FP32 words and summarizes absolute score differences.
A sign change at zero counts as a word change with zero absolute error.

For the FP8 indexer, supply `qsa_blocks={3: ids_at_layer_3, ...}` on both
captures. Each observed layer uses [QW4-23](../contracts/qsa_block_select.md)
request-local int32 IDs of shape `[T, 512]` with trailing `-1` padding.
The report counts queries with changed membership separately from those
with order changes only. Selection covers the entire sequence, including
unscored prompt rows. At 2,052 tokens the final query sees 513 complete
blocks for the first time. Shorter sequences cannot test which block drops
out of the top 512.

## Capture prompt scores with vLLM

Use the existing `VLLMSharedPrefixSampler` with the offline
[Qwen4 vLLM revision](https://github.com/vllm-project/vllm/tree/937ab3837e9b19af5e79681c800e3c2edd3920e5).
Run each profile separately. Pass the entire fixed sequence as a list of
token IDs, including any completion you want to rescore. Bring your own
effective profile and model settings. The adapter checks the engine's
`logprobs_mode` and does not infer weight precision from a model name.

```python
from rl_engine.contracts.profiles.precision.qwen4 import PrecisionPair
from rl_engine.integrations.engines.rollout.vllm.qwen4_lowbit import capture_qwen4_prompt


def record(sampler, token_ids, settings, *, parent=None, ple=None, qsa_layer=None):
    return capture_qwen4_prompt(
        sampler,
        token_ids,
        PrecisionPair.from_dict(settings),
        source_weight_sha256=parent,
        ple_sha256=ple,
        qsa_layer=qsa_layer,
    )
```

The adapter requires `logprobs_mode="raw_logprobs"`, skips prefix-cache reads and asks for
the actual token only (`prompt_logprobs=0`). It looks up each token by ID
in the original `RequestOutput.prompt_logprobs`. It discards the unscored
first row and the one generated token. The result contains CPU tensors
with `T` token IDs and `T - 1` scores. For a prompt of length `P`, the first
completion score is at index `P - 1`. Use a score mask to select that suffix.
This measures teacher-forced prefill. It does not exercise incremental decode.

### Observe one QSA layer

For an FP8 indexer comparison, pass `qsa_layer=3` to both calls to `record`
to observe the first QSA layer. The default `None` leaves the worker untouched.
Use an idle offline engine with one NVIDIA worker, `enforce_eager=True` and
no speculative decoding. Set `VLLM_ENABLE_V1_MULTIPROCESSING=0` in the
dedicated process before importing vLLM. The pinned multiprocessing
[serializer](https://github.com/vllm-project/vllm/blob/937ab3837e9b19af5e79681c800e3c2edd3920e5/vllm/v1/serial_utils.py#L220-L230)
rejects Python callbacks by default. The in-process engine can run them
directly with the default serialization protections.

Run the two profiles separately on **the same BF16 weights**. This isolates
the FP8 indexer experiment from FP8 checkpoint conversion. The pinned
[NVIDIA indexer](https://github.com/vllm-project/vllm/blob/937ab3837e9b19af5e79681c800e3c2edd3920e5/vllm/models/qwen4_exp/nvidia/qsa_indexer.py#L166-L178)
uses E4M3 without scales after RMS normalization of Q and compressed K.
The main NVFP4 cache keeps its own scaling recipe.

| Effective setting | Reference | Trial |
| :--- | :--- | :--- |
| `attention_config.indexer_kv_dtype` | `bf16` | `fp8` |
| Main `kv_cache_dtype` with KV-FP4 on | `nvfp4` | `nvfp4` |
| Prompt token IDs | Same 2,052 tokens | Same 2,052 tokens |
| `max_num_batched_tokens` and `max_num_scheduled_tokens` if set | At least 2,052 | At least 2,052 |
| `max_model_len` | At least 2,053 | At least 2,053 |

vLLM reserves a position for the one discarded output token. For a longer
prompt of length T, both scheduling limits must cover T and the model
must support T + 1 positions. A per-layer skip can override the global
cache setting. The worker checks the main cache and indexer dtype at all
ten QSA layers before attaching the single hook. With KV-FP4 off, use
`auto` or `bfloat16` on the BF16 model. Keep the main recipe fixed.

vLLM's public prompt output omits block IDs. The adapter uses `LLM.apply_model`
to attach a temporary forward hook to the
[pinned indexer](https://github.com/vllm-project/vllm/blob/937ab3837e9b19af5e79681c800e3c2edd3920e5/vllm/models/qwen4_exp/nvidia/qsa_indexer.py#L215-L254).
It checks request and position metadata from the private `_metadata()`
method and requires one full prefill invocation.
It copies the selected IDs to CPU before another layer can overwrite them
and removes the hook after generation, including on failure.
The copy synchronizes the worker and transfers about 4 MiB for 2,052 tokens.
Exclude this diagnostic run from throughput measurements.

For independently captured selections use
`dataclasses.replace(capture, qsa_blocks=blocks)` on each side. A trace hash
can confirm that the copied IDs match a recorded selection. Comparing
membership and order requires the IDs themselves.

### Verify FP8 checkpoint controls

The [published FP8 configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/config.json)
uses 128 × 128 weight blocks with dynamic activations and explicitly includes
the PLE embedding in conversion. Casting the table back to BF16 can leave
different values. For an FP8 rollout checkpoint, supply `ple_sha256` on both
captures using the QW4-04 manifest format for the effective frozen tables
verified at load time (also used by QW4-35). Both digests must match.
For other experiments, omit both PLE digests or supply matching ones.

The [FP8 card](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/blob/96ea0a8503cae69ab63ba4710bce595e50d2998e/README.md)
names the BF16 model without identifying the exact parent revision.
Keep this pair pending until a trusted conversion record establishes the
parent and the loaded PLE tables match. Repository revisions and index-file
hashes cannot stand in for effective weight digests.
Use a conversion that leaves the original BF16 PLE tables intact, then
read them back from each loaded model. A prior BF16 load can supply an
expected digest, but it cannot verify a fresh FP8 load.

## Isolate weight storage error on CPU

Start from one BF16 routed expert with a unit routing weight. This example
uses the model's hidden and intermediate widths with synthetic data.
It quantizes both weight matrices independently from the same source.
The probe disables CPU autocast so all three paths use FP32 matrix products,
unclamped SwiGLU and BF16 rounding after the activation and down projection.
The MX codecs use one E8M0 scale per 32 weights along the last dimension.

```python
import json

import torch

from rl_engine.models.qwen4.spec import OFFICIAL_FINGERPRINT as spec
from rl_engine.validation.models.qwen4_lowbit_expert import compare_expert_weights

torch.set_num_threads(1)
rng = torch.Generator().manual_seed(923)
h, f = spec["hidden_size"], spec["moe_intermediate_size"]
x = torch.randn(8, h, generator=rng).bfloat16()
gate_up = (torch.randn(2 * f, h, generator=rng) / h**0.5).bfloat16()
down = (torch.randn(h, f, generator=rng) / f**0.5).bfloat16()
result = compare_expert_weights(x, gate_up, down)
print(json.dumps(result, indent=2))
```

The byte counts include packed weights and scales. They exclude the rest of the
model, temporary buffers, caches and activations. Error here measures one
expert output before routing combination. Rollout quality requires actual
next-token scores.

## Check the SM90 kernel separately

On an SM90 host with the extension built using `KERNEL_ALIGN_MOE_SM90=1`,
call `compare_sm90_expert(x, gate_up, down)` from the same expert module.
It compares the existing [P5 fused MLP](../operators/dsv4-moe.md) to its CPU
oracle on the same packed tensors. Both use clamped SwiGLU, MXFP8 activations
and MXFP4 weights. This comparison isolates implementation differences under
P5 arithmetic. It cannot establish Qwen4 equivalence or MXFP8 weight support.

### Run the isolated expert probe

The standalone script uses synthetic matrices and the existing P5 provider.
It needs no checkpoint, tokenizer or vLLM server. From the repository root
run the CPU reference first.

```bash
python tools/validation/models/qwen4_sm90_probe.py --output cpu.json
```

For the device comparison, use one H100 or H200 on Linux with a CUDA
PyTorch build, a matching CUDA development toolkit, a host C++ compiler,
setuptools, wheel, Ninja and NumPy. On a fresh checkout, check the visible
GPU and compiler before building. If the flagged extension is already built,
run only the final command.

```bash
set -e
python tools/validation/models/qwen4_sm90_probe.py --mode host --output host.json
nvcc --version
KERNEL_ALIGN_MOE_SM90=1 RL_KERNEL_REQUIRE_EXT=1 TORCH_CUDA_ARCH_LIST=9.0 \
  MAX_JOBS=4 python setup.py build_ext --inplace
python tools/validation/models/qwen4_sm90_probe.py --mode sm90 --output sm90.json
```

The host check only tests CUDA availability, compute capability 9.0 and
`nvcc` discovery. The SM90 run exits with an error for a missing provider
or any changed word in the two-row constant fixture. This fixture yields
one row of 96s and one row of zeros. The eight-row fixture uses the same
seed and Qwen4 widths as the CPU example. Compare its input hashes across
runs before interpreting the output drift. Different accumulation orders
can change the result, so the wide case reports differences without a
pass threshold. Peak PyTorch allocated and reserved bytes cover this
isolated experiment. They exclude other processes and model-level caches.

The script never provisions or releases a host. If using a rental, save
the reports and terminate the instance through the provider to end billing.

Run the CPU checks from the repository root. Set `RL_KERNEL_TEST_QW4_SM90=1`
to require the device test. Once enabled, it fails if CUDA is unavailable,
the PyTorch build uses HIP, the device is not SM90, or the compiled
provider is missing. The default CPU run skips this device test.

```bash
python -m pytest -q \
  tests/validation/models/test_qwen4_sm90_probe.py \
  tests/integrations/engines/rollout/vllm/test_qwen4_lowbit.py \
  tests/validation/models/test_qwen4_lowbit_rollout.py \
  tests/validation/models/test_qwen4_lowbit_expert.py
```
