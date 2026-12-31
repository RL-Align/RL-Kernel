# Qwen4 Gated DeltaNet chunked forward

[QW4-16](https://github.com/RL-Align/RL-Kernel/issues/923) runs the post-convolution
GDN recurrence for training forward and prefill. A caller can split a prompt,
skip padding, and pass the returned bank directly to
[recurrent decode](gdn.md#qwen4-35b-a3b-recurrent-decode-rfc-923-qw4-17).
Use [QW4-18](qwen4_gdn_backward.md) for gradients.

## Entry point

```python
import torch
from rl_engine.contracts.operators.gdn import GDNContract
from rl_engine.ops.linear_attn import qwen4_gdn_chunked_forward

contract = GDNContract(16, 32, 128, 128, scale=128**-0.5, profile="vllm_decode_v1")
with torch.no_grad():
    output, next_bank = qwen4_gdn_chunked_forward(
        mixed_qkv, a, b, A_log, dt_bias, state, indices, cu_seqlens,
        contract=contract, chunk_size=64, valid_mask=valid_mask, backend="triton",
    )
```

## Tensor contract

The [GDN contract](../contracts/gdn.md) defines the head counts, scale and
normalization. For the geometry above, let T count physical rows, S sequences
and B state slots.

| Argument | Shape | Requirements |
| --- | --- | --- |
| `mixed_qkv` | [T, 8192] | Flat Q, K, V after convolution. FP32 or BF16 for the fused kernel. |
| `a`, `b` | [T, 32] | Raw gate logits in the input dtype. |
| `A_log`, `dt_bias` | [32] | FP32. BF16 parameters are widened before validation. |
| `state` | [B, 32, 128, 128] | V-major. FP32 for `train_fp32_v1`, FP32 or BF16 for `vllm_decode_v1`. |
| `indices` | [S] | Unique in-range slots, including empty sequences. Int32 or int64. |
| `cu_seqlens` | [S + 1] | CPU int32 or int64 offsets from 0 through T, including padding. |
| `valid_mask` | [T] | Optional CPU bool. False rows produce zeros and leave state unchanged. |

All tensors except offsets and mask reside on the input device. A positive
integer `chunk_size` counts valid tokens separately for each sequence.
The output has shape [T, 32, 128] in the input dtype. The returned bank is a
new tensor with the original shape and dtype. Unused and empty slots retain
their input bits.

## Dispatch and arithmetic

- The default `backend="torch"` follows the sequence reference. Select
  `backend="triton"` explicitly for NVIDIA CUDA. The semantic registry exposes
  `qwen4_gdn_chunked_forward` with backend `rlkernel.gdn.chunked.triton` for
  training and rollout, FP32 or BF16 activations and `world_size=1`. The
  registered callable binds the Triton backend. Supply the profile in the contract.
- SM90 with Triton 3.4.0 or 3.8.0 uses fused four-position groups for the
  geometry and normalization above, up to 65,535 sequences and 2^31 input
  elements. Groups pass exact state in order and stop at chunk boundaries.
  Short tails cannot advance the bank beyond the final valid token.
- For BF16 state, the second projection feeds both the exact update and a
  prediction using a different multiplication order. Each lane predicts one
  coordinate and uses the seven other exact coordinates. The third projection
  overlaps the remaining update and bit check. A mismatch, including signed
  zero, triggers recomputation from the exact input before the fourth step.
  FP32 state uses compact WY with bit checks on the third and fourth inputs.
  Readout precedes rounding the state for the next token.
- Other supported CUDA inputs use batched WY solves and correction with host
  synchronization. The Triton path requires K and V at most 128. It rejects
  FP16 training and the Triton 3.3.1 serving combination of low-precision QKV
  with FP32 state. No CUDA graph capture, backward or ROCm qualification.

## Verification and measurement

```bash
python -m pytest -q tests/ops/linear_attn tests/reference/linear_attn
PYTHONPATH=. python tools/validation/models/qwen4/qwen4_gdn_chunked_forward_check.py --weights "$CHECKPOINT"
python -m benchmarks.operators.linear_attn.qwen4_gdn_chunked_forward --lengths 2048 4096 --fla
```

Tests compare outputs and complete banks with `gated_delta_rule_sequence` on
CPU. Cross-device comparisons use dtype-specific tolerances. CUDA byte checks
use the same profile and device recurrence, including training forward and
decode handoff. The checkpoint check uses one layer, synthetic hidden states,
five chunk sizes and eight decode steps.

The benchmark runs one sequence with BF16 activations, normal and slow decay,
three warmups and 20 synchronized samples in rotating order. It reports median
latency in milliseconds, incremental peak allocated MiB including the returned
tensors, and differing bytes for output and state against QW4-17 recurrence.
QW4-18 and optional FLA run on the training profile only. Omit `--fla` without
`fla-core`. FLA includes normalization and state layout conversion and can
differ numerically. These are forward measurements only.
