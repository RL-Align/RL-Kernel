# GDN Causal Conv1d (packed)

Width-4 causal depthwise conv over the 10240 `q|k|v` channels of Qwen3.8-27B Gated DeltaNet
(RFC #954 row 18), on packed sequences, with a boundary-state bank in and out. Forward only;
the backward is row 21.

```python
from rl_engine.backends.cuda.linear_attn.causal_conv1d import causal_conv1d_packed_cuda

out, new_state = causal_conv1d_packed_cuda(
    x,            # [T, 10240] packed tokens
    weight,       # [10240, 4]
    state,        # [slots, 10240, 3] boundary-state bank, cache dtype
    cu_seqlens,   # [N + 1], 0 .. T
    slots,        # [N] unique slot per sequence (no implicit null block)
    bias=None,
    activation="silu",
)
```

`state` is not modified: `new_state` is the bank with the slots of the call replaced, all
other slots unchanged bit for bit; an empty sequence leaves its slot unchanged.

## Arithmetic contract

The semantics of `reference/linear_attn/causal_conv1d.py`, applied token by token:

- the incoming token is rounded to the cache dtype; weights keep their dtype;
- a window is the 3 cached values followed by the token; each product is rounded to the
  promoted cache / weight dtype (BF16 x BF16 rounds to BF16, FP32 weights give FP32 products);
- the FP32 accumulation starts at `0 + bias` and adds the taps in order (explicit IEEE
  multiply and add, so the compiler cannot fuse product and accumulate);
- `silu(a) = a / (1 + exp(-a))`, then a cast to the input dtype.

A token's output depends only on the 3 previous tokens of its sequence or the cached state,
so output and state are invariant to packing, to the slot and to where a sequence is split.
The Triton port (`backends/shared/triton/linear_attn/causal_conv1d.py`) implements the same
contract; `tl.exp` differs from `expf` in the last bit, so the port is held to the reference
and to its own invariances, and the CUDA kernel is the strict path.

## Validation

```bash
python -m pytest tests/ops/linear_attn/test_gdn_causal_conv1d_packed.py -q -s
```
