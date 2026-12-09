# Qwen4 PLE N-gram Hash

QW4-10 maps packed raw Qwen4-35B-A3B token IDs to logical row IDs for one PLE layer.
QW4-11 consumes the rows in column order for table lookup. [RFC #923](https://github.com/RL-Align/RL-Kernel/issues/923) · [QW4-11 interface](https://github.com/RL-Align/RL-Kernel/issues/923#issuecomment-7516528513)

## Public entry point

```python
import torch
from rl_engine.models.qwen4.ple import PleHashLayout, ple_ngram_hash

device = torch.device("cpu")  # Use "cuda:0" on CUDA or ROCm.
layout = PleHashLayout.from_config(
    vocab_size=248320,
    eos_token_id=248044,
    ngram_vocab_size_base=10_000_000,
    ple_layer_index=0,
    device=device,
)
rows = ple_ngram_hash(
    torch.tensor([13], device=device),
    torch.tensor([0, 1], device=device),
    torch.tensor([[248044, 248044]], device=device),
    layout,
)
```

| Value | Shape and requirements |
| --- | --- |
| `input_ids` | int64 `[T]` in request order, using raw vocabulary IDs in `[0, 248320)` |
| `query_offsets` | int64 `[B+1]`, nondecreasing from 0 to T. Repeated offsets denote empty requests. |
| `previous2` | int64 `[B,2]`, the last two raw IDs before each chunk, oldest first. Left-pad missing history with EOS 248044. |
| `layout` | Construct once per PLE layer using its zero-based index among PLE layers. Constant tensors and all inputs share one device. |
| `rows` | Same-device contiguous int64 `[T,16]`, with bigram heads 0–7 then trigram heads 0–7. T=0 yields `[0,16]`. |

The caller validates ID ranges and offset values while preparing metadata. The hash checks shape, dtype and device. Each request has independent history. A historical EOS replaces older positions with EOS, and the current EOS can still read its prior context. Raw image and video placeholders participate in both the current and subsequent hashes. Retained padding positions receive valid IDs so QW4-11 can use its activation mask after lookup.

Products wrap to signed int64. The hash XORs the first two or three products, takes the nonnegative remainder for each positive head prime, then adds that head's logical offset. Output IDs for the released layer are in `[0,160003086)`. The table rounds up to 160003584 rows and splits into 128 consecutive logical shards. Use `divmod(row, 1250028)` with the QW4-11 checkpoint adapter. Apply a physical stride of 1250304 only when addressing storage padded to that stride.

## Capability and device execution

| Device | Provider | Evidence |
| --- | --- | --- |
| CPU | PyTorch ATen CPU | Independent scalar integer oracle and CPU handoff |
| CUDA | PyTorch ATen CUDA | SM86 exact tests and device kernels for indexing, multiplication, XOR and remainder. H100 SM90 qualification pending. |
| ROCm | PyTorch ATen HIP via the PyTorch `cuda` device API | MI350X or MI355X gfx950 qualification pending. |

The model entry point invokes ATen on the input device. It uses the same direct-call pattern as DSv4.1's model-local `NgramHasher`. Placement is explicit and there is no CPU fallback or RL-Kernel registry selection. This forward-only entry point processes a local packed step. The caller owns prefix state, checkpoint placement and the activation mask.

DSv4.1 provides the history, multiply–XOR, prime remainder and head-offset pattern. Qwen4 uses a different seed, raw IDs, EOS history, packed metadata and table geometry. Those differences prevent direct use of DSv4.1's hasher. Its CUDA Engram kernel is a post-lookup gate. Both paths already use ATen for the same integer primitives. [Maintainer scope](https://github.com/RL-Align/RL-Kernel/issues/923#issuecomment-7402886140)

## Exact validation

Run from the checkout root with PyTorch and pytest installed. Use one visible target GPU per run. The target checks assert the model, architecture and runtime. NVIDIA needs `nvidia-smi` for its device inventory. AMD needs `amd-smi` and `rocminfo`.

```bash
bash scripts/validate_qwen4_ple_hash.sh cpu /tmp/qw4-10-cpu
bash scripts/validate_qwen4_ple_hash.sh H100 /tmp/qw4-10-h100
bash scripts/validate_qwen4_ple_hash.sh MI350X /tmp/qw4-10-mi350x  # Use MI355X for that SKU.
```

The GPU runner executes the ten fixed `[cuda]` nodes on either runtime and saves collection, JUnit, inventory, environment, logs, raw oracle and device rows, the row hash and the provider trace. Match all 176 int64 values exactly and inspect the trace for the recorded hash range and its device kernels. Record the candidate source manifest and target image digest alongside each run.

## Benchmark

```bash
python -m benchmarks.operators.embedding.benchmark_qwen4_ple_hash --device cuda > benchmark.json
python -m benchmarks.operators.embedding.benchmark_qwen4_ple_hash \
  --device cpu --warmup 1 --groups 1 --iterations 1
```

The fixed inputs cover one-token decode with two real prefix IDs at B=T=1/16/128 and prefill at (B,T)=(1,2048) and (8,8192), including a ragged batch with an empty segment. It verifies the device rows against the same CPU input rows before timing. Five groups report warm GPU event and wall-clock timing, throughput, incremental peak CUDA/HIP allocator bytes and kernel launches from a separate profiled call. CPU reports wall-clock timing and throughput. Allocator bytes and kernel launches are GPU-only metrics. Input and layout construction, host metadata preparation, transfers, profiling and table lookup stay outside the timed loop.
