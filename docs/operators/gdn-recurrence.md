# GDN Token-Serial Recurrence

The FP32 token-serial canonical recurrence of Qwen3.8-27B Gated DeltaNet (RFC #954 row 20): 16 q/k
heads, 48 value heads, K = V = 128, V-major state `[slots, 48, 128, 128]` in FP32 or BF16. One arithmetic
serves prefill, decode, cached continuation and the training forward. Forward only; the backward is row 21.

```python
from rl_engine.backends.cuda.linear_attn.recurrence import gdn_recurrence_cuda

out, new_state = gdn_recurrence_cuda(
    q, k,          # [T, 16, 128] FP32 (normalized, q scaled: output of the row 19 op)
    v,             # [T, 48, 128] FP32 / BF16 / FP16
    g, beta,       # [T, 48] FP32 (row 19)
    state,         # [slots, 48, 128, 128] bank, FP32 or BF16
    cu_seqlens,    # [N + 1]
    slots,         # [N] unique slot per sequence
    out_fp32=False,  # out is FP32, or the dtype of v
)
```

`state` is not modified: `new_state` is the bank with the slots of the call replaced; untouched slots and
empty sequences keep their bits.

## Pinned arithmetic

Per token, per value head (q/k head `hv // 3`) and value row, with the state row `S`:

```text
D = S * exp(g)          dot = R(D * k)          delta = (v - dot) * beta
U = D + delta * k       out = R(U * q)          S = U rounded to the state dtype (after EVERY token)
```

`R` is the reduction of [GDN gates and L2 norm](gdn-gates-l2norm.md): lane `j` of a warp left-folds the
products of elements `j, j + 32, ...`, then the xor butterfly 16, 8, 4, 2, 1. Every multiply, add and subtract
is an explicit IEEE round-to-nearest operation (no FMA contraction). One warp owns one (sequence, value head,
value row) and keeps the state row in registers, so a token depends only on earlier tokens of its sequence:
output and state are bitwise invariant to chunk boundaries, the prompt / response split, batch composition,
packing and the state slot. The CPU reference of `reference/linear_attn` uses a different reduction tree
(`R32`); the bits differ from it.

The Triton port (`backends/shared/triton/linear_attn/recurrence.py`) implements the same contract (RFC #954 §4
item 13): the FP32 accumulator, `R` as an explicit fold in the order above, no FMA contraction, the per-token state
rounding and the cast points. Its one deviation is the decay: `exp` is `tl.exp`, which can differ from the CUDA `expf`
in the last bits. With an exact decay (`g = 0`) output and state equal the specification and the CUDA kernel bit for
bit (tested); with any other `g` the bits differ from CUDA and the port is held to the FP32 golden and to its own
invariances. It needs a power-of-two head dim of at least 16.

Strict-versus-native latency and memory at L1 are only half reported: the strict kernel is measured, the native
pinned-vLLM recurrence is not yet.

## Validation

```bash
python -m pytest tests/ops/linear_attn/test_gdn_recurrence_token_serial.py -q -s
```
