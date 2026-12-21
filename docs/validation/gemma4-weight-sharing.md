# Gemma 4 weight sharing

These [RFC #415](https://github.com/RL-Align/RL-Kernel/issues/415) diagnostics
use the [Gemma 4 overlay](gemma4-ablation.md) with fixed inputs and upstream
gradients. Local autograd leaves the caller's parameters and `.grad` untouched.
Both probes disable CUDA TF32 and autocast for the forward and backward
computations and restore the caller's settings on exit.
See [comparing captures](gemma4-captures.md) for the common call options.

## Global K=V projection

Supply hidden states `[T,H]`, one weight `[D,H]` and two `[T,D]` upstream
gradients at the raw projection, before the separate K/V norms and K-only
RoPE. Use FP16, BF16 or FP32 on a single device.

```python
import torch
from rl_engine.validation.ablation.gemma4_weight_sharing import (
    run_global_k_eq_v_ablation as kv,
    run_tied_weight_ablation as tied,
)

x, w = torch.eye(2), torch.ones(2, 2)
quick = kv(x, w, x, w)
assert quick["first_drift"] == "k_weight_grad"
assert quick["arms"]["retied_global_kv_gradient"]["first_drift"] is None

actual = kv(x, w, x, w, runtime_outputs={"v_proj": x @ w.T}, checks=["runtime_outputs"])
assert actual["runtime_outputs"]["bitwise_equal"]
```

- **A2** `independent_global_v_projection` compares each split role with
  the shared projection and gradient. `independent_v_weight` changes only
  this arm's V mapping.
- **A7** `retied_global_kv_gradient` compares autograd's one weight GEMM
  after adding activation gradients with two separate weight GEMMs followed
  by an add. Both roles use the original weights. `shared_grad` adds in the
  weight dtype. `shared_grad_fp32` adds the already-rounded role gradients
  in FP32 and compares with the upcast shared gradient.

This isolates accumulation using PyTorch `F.linear`. A strict `dense_gemm`
integration would need to exercise the same backend for both forward and
weight backward before drawing any kernel-level conclusions.

## Tied embedding and LM head

Pass IDs `[T]`, weights `[V,H]`, hidden states and embedding gradients
`[T,H]`, and logit gradients `[T,V]`. Use a small vocabulary slice with
remapped IDs to limit gradient memory.

```python
ids = torch.tensor([0, 0])
result = tied(ids, w, x, w, x, prior_grad=torch.zeros_like(w))
assert result["first_drift"] == "embedding_grad"
orders = result["gradient_order"]["vs_autograd"]
assert orders["embedding_first"]["bitwise_equal"]
assert orders["head_first"]["bitwise_equal"]
```

- **A6** `untied_lm_head` compares the two sites with an independent LM
  head initialized to the same bits. Forward values can agree even when the
  per-role gradients differ from the shared gradient.
- **A7** `shared_gradient_order` needs an FP32 `prior_grad` shaped like the
  weight. Compare both explicit FP32 addition orders to each other and to
  `prior_grad + d_shared.float()`. Either order, both or neither can match.
  Equality on a fixture cannot establish autograd's internal scheduling.

Use the native operators by default. Set `use_registry=True` for registry
dispatch or `use_triton=True` for the explicit BF16 GPU pair. These options
are mutually exclusive. The registry path checks that each selected class
belongs to the requested operator. Inspect `operators` for the local classes.
Original top-level probe fields and `gradient_order` remain available when
those probes run.

## Comparing external results

For the tied probe, `runtime_outputs` always uses fresh native operators,
even if the local experiments use Triton or registry dispatch. Inspect
`runtime_outputs["reference_operators"]` for those names. With
`checks=["runtime_outputs"]` the selected backend is never dispatched.

Use a subset of `k_proj`, `v_proj`, `shared_grad` for K=V, or `embedding`,
`lm_head`, `shared_grad` for the tied probe. For `control_pairs`, capture
one row of each forward output (keep the leading dimension). Supply the
complete shared weight gradient **before** adding any prior. These weight
probes use `replay_id` to identify the parameter, layer and loss.

```python
def project(parts, name):
    chunks = [x[:1] @ shard.T for shard in w.chunk(parts)]
    return dict(replay_id="layer5-kv", sample_id=0, position=0, ownership_id="all",
                partition_id=name, k_proj=torch.cat(chunks, dim=1))

c0 = {"baseline": project(1, "whole"), "repartitioned": project(2, "split")}
saved = kv(control_pairs={"C0": c0})
assert saved["control_pairs"]["C0"]["bitwise_equal"]
full = kv(x, w, x, w, runtime_outputs={"k_proj": x @ w.T}, control_pairs={"C0": c0})
```

This C0 example reassembles local output shards. It does not start a
distributed process group.

```bash
python -m pytest -q -rs tests/validation/ablation/test_gemma4_weight_sharing.py tests/validation/ablation/test_gemma4_replay.py
```
