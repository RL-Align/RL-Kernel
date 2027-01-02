# Qwen4 long-context validation (QW4-64)

[Roadmap #923](https://github.com/RL-Align/RL-Kernel/issues/923#52-claim-rows)
tracks 4K and 32K first. The [maintainer's staging instructions](https://github.com/RL-Align/RL-Kernel/issues/923#issuecomment-7866322045)
require text acceptance before live testing and measured peak memory before
progressing past 32K. The synthetic checks below can run offline.

## Run the component checks

From the repository root, with PyTorch installed, run

```bash
python -m rl_engine.validation.models.qwen4_long_context --device cpu --through 32768
python -m pytest -q tests/validation/models/test_qwen4_long_context.py
```

Use `--through 4096` for the shorter check. On a CUDA build of RL-Kernel with
the stable top-k and NVFP4 extensions, use

```bash
python -m rl_engine.validation.models.qwen4_long_context --device cuda --through 32768
```

A mismatch raises an exception. A successful command prints one JSON array
in stage order. Each result has `scope=synthetic_components` and
`full_text_validated=false`. CUDA requests exercise the compiled selector and
quantizer and run the chunked PLE path on device. Missing kernels fail the
command. GDN uses the CPU reference in both modes.

| Check | Evidence and limits |
| --- | --- |
| QSA selection | Compare 15 absolute queries at startup, the budget transition and the end of the request against an independent ordering of tied scores. Poison future blocks. Check every expanded token, including up to three tail tokens after 512 full blocks and all padding. The score fixture omits the learned indexer and attention. |
| NVFP4 K/V | For one layer, compare 509-token writes into shuffled 16-token pages against 1,024-token CPU reference batches. Check every payload and scale byte, sparse reads in QSA order and the guard page. The page table is synthetic. |
| PLE placement | Compare uninterrupted host hashes with 1,021-token chunks carrying two raw token IDs, including EOS boundaries. Check sparse row tags for every lookup and both sides of all shard splits. Divide by 1,250,028 logical rows before applying the 1,250,304 padded stride. These tags exercise addressing without loading the embedding table. |
| GDN continuation | Process the entire sequence with one reduced Q/K head and two V heads. Restore FP32 recurrence and BF16 convolution history in a fresh slot. Compare the next four outputs and both banks bytewise, including oldest-first raw convolution inputs. |

## Interpret memory

For a single unpadded request, each 256-wide row needs 128 payload bytes
and 16 E4M3 scale bytes. Two KV heads, K and V, and ten QSA layers require
5,760 bytes per token. The selection budget limits reads. It does not cap
the number of retained rows.

| Tokens | Payload (MiB) | Scales (MiB) | Logical K/V (MiB) |
| ---: | ---: | ---: | ---: |
| 4,096 | 20 | 2.5 | 22.5 |
| 32,768 | 160 | 20 | 180 |
| 131,072 | 640 | 80 | 720 |
| 262,144 | 1,280 | 160 | 1,440 |
| 1,048,576 | 5,120 | 640 | 5,760 |

The last three rows are projections. Add weights, PLE placement, GDN state,
indexer keys, page padding, logits, temporary buffers and allocator overhead
when sizing the full run. `fixture_cuda_peak` measures only the PyTorch
allocator in the component process and is null on CPU.

## Gate a live single-GPU run

After text acceptance, call `measure_text_stages` in the dedicated PyTorch
worker that holds the real model. Supply a callback that validates one fresh
request, raises for a failed check or missing evidence and returns the actual
token count. Keep the checkpoint, chunk size, placements, precision and
backend fixed. Run the 4K/32K pair first and share the topology and recorded
peaks before scheduling larger tests.

```python
from rl_engine.validation.models.qwen4_long_context import measure_text_stages

# validate_prefix and reserved_headroom are supplied by the live text runner.
for measurement in measure_text_stages(
    validate_prefix, through=32768, headroom_bytes=reserved_headroom
):
    print(measurement, flush=True)
```

A larger target always repeats the earlier stages in order in the same
process. The guard projects reserved memory from the larger of the last peak
and the current reservation. It uses the greater of logical KV growth and
the highest observed reservation growth per token. Since cached blocks can
hide growing demand, it also projects the last allocated peak using the
highest observed allocation growth per token. The larger projection must
fit within free memory plus reusable reservations minus headroom.

The worker checks the current device and memory budget before and after each
request. The reserved peak must fit both budgets (`limit_bytes` and
`end_limit_bytes`). A device change at either check, missing or excessive
peak, truncated request or failed validation stops the sequence.

This is a scheduling heuristic. Nonlinear workspace changes can still cause
an out-of-memory error. It cannot observe remote vLLM workers, memory allocated
outside PyTorch or other ranks' peaks. Those deployments need separate
worker-level measurements. The live text callback and checkpoint are external
dependencies and the fixture CLI cannot advance past 32K.
