# Nemotron-3 NoPE grouped-query attention

The six attention layers in [Nemotron-3-Nano at bf77c31](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16/tree/bf77c31)
take projected, unrotated Q/K/V. Projections, TP collectives and the output
projection live outside this operator. No positional transform is applied.
The strict profile rejects rotary embedding, sliding windows and Split-KV.
Changing `position_ids` or `rope_theta` metadata has no effect.

## Inputs and results

Use BF16 tensors on one SM90 CUDA device. Q has shape `[B,Hq,Sq,128]`
and K and V have shape `[B,Hkv,Skv,128]`. Strided inputs are accepted.
The backend makes contiguous copies where needed. Each row is one request.
Query `i` sees keys `0..Skv-Sq+i` for `0 < Sq <= Skv`. The scale is
`1 / sqrt(128)`. The result contains BF16 `out` with Q's shape,
detached FP32 natural-log `lse` of shape `[B,Hq,Sq]` and `provenance`.
Backward consumes the output gradient and returns BF16 dQ, dK and dV.

| TP | Local query heads | Local KV heads | KV ownership |
| --- | --- | --- | --- |
| 1 | 32 | 2 | Both |
| 2 | 16 | 1 | One per rank |
| 4 | 8 | 1 | Two adjacent ranks per KV head |
| 8 | 4 | 1 | Four adjacent ranks per KV head |

For TP4/8, callers own the reduction of replicated KV gradients. The local
contract only describes one rank. CP requires a separate schedule.

```python
import torch
from rl_engine.ops.attention.nope_gqa import NoPEKVCache, nope_gqa_attention

def make(heads):
    return torch.randn(1, heads, 129, 128, device="cuda", dtype=torch.bfloat16)

q, k, v = make(32), make(2), make(2)
train = nope_gqa_attention(q.requires_grad_(), k, v)
train.out.sum().backward()

with torch.inference_mode():
    cache = NoPEKVCache(1, 129, device=q.device, page_size=64)
    prefix = cache.append(q[:, :, :128], k[:, :, :128], v[:, :, :128])
    last = cache.append(q[:, :, 128:], k[:, :, 128:], v[:, :, 128:])
    assert torch.equal(last.out, train.out[:, :, 128:])
```

For packed training use `nope_gqa_attention_packed(q, k, v, offsets)`
with `[tokens, heads, 128]` inputs and strictly increasing host offsets
from zero to the token count. Each sequence gets its own causal origin.
Packed LSE is `[tokens, query_heads]`.

## Backend and cache behavior

The default `fa4` backend binds `nemotron3.cuda.nope_gqa.fa4.v1`
to the repository's strict CuTe FA4 core. It fixes one split, deterministic
backward, GQA packing and zero dropout. It uses the core's native attention
arithmetic, including FP32 softmax statistics and reduced-precision tensor
core operands. The explicitly selected `materialized` audit backend
requires the compiled `rl_engine._C` deterministic attention forward and
backward and materializes FP32 intermediates. It needs quadratic memory.
A missing backend raises an error. Compare exact bytes within one backend,
build and device. Different arithmetic schedules are checked for accuracy.

| Selection | Implementation | Scope |
| --- | --- | --- |
| `fa4` | `StrictFlashAttention4Core` through the CuTe interface | Default for BF16 training and rollout on SM90 |
| `materialized` | `_C.deterministic_attention_forward` and `_C.deterministic_attention_backward` | Explicit CUDA audit path |
| PyTorch | `reference_nope_gqa` | Independent accuracy checks only |
| ROCm | None | Unsupported by this binding |

The registry exposes only the FA4 binding for CP1 with the TP layouts
above. Choose the audit backend explicitly at the operator or cache
entry point. Keep the same backend for the lifetime of a request.

`nope_gqa_attention_prefill` and `nope_gqa_attention_decode` both
append to a caller-owned cache. Decode requires one new token per row.
Group requests with the same cursor. The optional host `block_table`
is a permutation of the physical pages covering all rows and capacity.
Pages are exclusive. `reset()` clears the cursor for the whole batch.
Cache writes are inference-only. Train with the complete logical
sequence to retain the KV gradients.

Check `result.provenance["kv_cache_layout"]` for the read strategy.

- `contiguous` uses the live portion of the dense cache.
- `paged_direct` reads shuffled 16-, 32- or 64-token pages directly
  through FA4 for a single new query per row. This requires the strict
  CuTe paged API. A missing entry point raises an error.
- `paged_gather` copies only the live tokens into a temporary dense
  prefix for multi-token calls, other page sizes and the audit backend.
  This keeps unwritten values out of the arithmetic. In particular,
  a direct 128-token page load on SM90 can allow a stale NaN in V to
  affect the output even when its attention weight is zero.

## Validation

The operator suite checks BF16 outputs, FP32 LSE and input gradients
against independent FP64 and TF32-disabled FP32 calculations using the
`ws1-c1-v2` attention tolerances. It also compares integer views of
individual rows across batch composition, packing, chunk boundaries
and 1,024 one-token decode steps. The reset tests first write NaNs into
all logical slots and then check every new output and LSE against a
clean request.

The dense benchmark times projected Q/K/V against PyTorch Flash SDPA.
It excludes projection and cache maintenance. The paged benchmark
includes suffix writes and attention on shuffled 16-token pages.
It compares the strict operator with vLLM's `reshape_and_cache_flash`
and paged FA3. Both paths start with preallocated storage and prepared
metadata. It verifies outputs against FP64 and checks the strict output
and LSE against their dense counterparts before timing.

Both benchmarks use decode batches 1, 8, 32, 64 and 128 with KV lengths
512, 2,048 and 8,192. Single-request prefill covers 128, 512, 2,048 and
4,096 tokens. The dense run adds training at 1,024, 2,048 and 4,096
tokens. The paged run adds a 129-token suffix after a 421-token prefix.
The recorded H100 NVL and H200 runs used vLLM 0.33.0, three warmups and
15 repetitions. See `reports/experiments/nemotron3/` for the raw samples.

```bash
python -m pytest -q tests/reference/test_nemotron3_nope_gqa.py
python -m pytest -q tests/ops/attention/test_nope_gqa_nemotron3.py
python -m benchmarks.operators.attention.benchmark_nemotron3_nope_gqa \
    --out artifacts/nemotron3/nope-gqa-dense.json
python -m benchmarks.operators.attention.benchmark_nemotron3_paged \
    --out artifacts/nemotron3/nope-gqa-paged.json
```
