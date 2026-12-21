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

`nope_gqa_attention_prefill` and `nope_gqa_attention_decode` both
append to a caller-owned cache. Decode requires one new token per row.
Group requests with the same cursor. The optional host `block_table`
is a permutation of the physical pages covering all rows and capacity.
Pages are exclusive. A paged call gathers the live prefix in logical order
before running the same dense core. This costs a prefix copy and temporary
storage. `reset()` clears the cursor for the whole batch. Cache writes
are inference-only. Train with the complete logical sequence to retain
the KV gradients.

## Validation

The operator suite checks BF16 outputs, FP32 LSE and input gradients
against independent FP64 and TF32-disabled FP32 calculations using the
`ws1-c1-v2` attention tolerances. It also compares integer views of
individual rows across batch composition, packing, chunk boundaries
and 1,024 one-token decode steps. The benchmark times projected Q/K/V
against PyTorch Flash SDPA. It excludes projection and cache maintenance.

```bash
python -m pytest -q tests/ops/attention/test_nope_gqa_nemotron3.py
python -m benchmarks.operators.attention.benchmark_nemotron3_nope_gqa \
    --out reports/experiments/nemotron3/nemotron3-nope-gqa-hopper.json
```
