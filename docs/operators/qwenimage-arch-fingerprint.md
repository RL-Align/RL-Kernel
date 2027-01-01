# Qwen-Image architecture fingerprint

RFC #386 `qwenimage_arch_fingerprint`. One machine-checked description of the model and
of the arithmetic around it. Other rows refer to its digest, `FINGERPRINT_SHA256`. It has
no kernel, and the module uses neither torch nor a GPU.

> **The digest is provisional.** The dtype of the latents between steps is undecided; see
> [Precision](#precision). Do not store the digest in long-lived artifacts yet.

## What is pinned

| Fact | Value |
| --- | --- |
| Checkpoint | `Qwen/Qwen-Image` at `75e0b4be04f60ec59a75f475837eced720f823b6`; size and SHA-256 of every `transformer/` and `scheduler/` file |
| Transformer | `QwenImageTransformer2DModel`, the released config, and `zero_cond_t`, `use_additional_t_cond`, `use_layer3d_rope` all false |
| Tensors | 1933 tensors, 20,430,401,088 parameters, all BF16; names, dtypes and shapes |
| Scheduler | `FlowMatchEulerDiscreteScheduler` and its released config |
| Sigma table | `linspace(1, 1/N, N)`; exponential shift, 0.5 at 256 tokens and 0.9 at 8192; stretch to 0.02; append 0 |
| Timestep | `bf16(sigma * 1000) / 1000`, both steps in BF16 |
| CFG | `neg + s * (cond - neg)`, times `norm(cond) / norm(comb)` per token; no epsilon. Formula and order only |
| Transition | `sde` branch of Flow-GRPO at `879042cf5707f8b90daa98d147d7deac2317c5da`; mean Gaussian log-density with its constants |
| Graph | Digest of the nodes in `rl_engine/models/qwenimage/graph.py`: order, row, dtype and parameter names |
| Sources | Diffusers v0.44.0 (`20acd92832a021a50b45a06a7f108dec5a09be24`) |

Constants that Diffusers hard-codes, such as the RoPE theta and the norm epsilon, are
pinned through the Diffusers revision. Operator bindings are not part of the digest,
because they change while rows are merged.

`true_cfg_scale`, `noise_level`, the step count, the SDE window and the noise are inputs
of one run. They belong to the trajectory artifact.

## Precision

| Value | Dtype |
| --- | --- |
| Parameters, model inputs, model output of one CFG branch | BF16 |
| Sigma table, noise, SDE step, `logp` | FP32 |
| Latents between steps | FP32 for now, **undecided** |

**Latents (undecided).** Flow-GRPO computes `logp` from the FP32 latent and then stores that
latent in BF16. Its training pass scores the rounded latent, so the two `logp` values differ
even with identical kernels. Two rules make the replay match:

| Rule | `x_t` against upstream | Rollout `logp` against upstream |
| --- | --- | --- |
| Keep `x_t` in FP32 and cast only the model input (pinned for now) | differs | same rule |
| Round `x_next` to BF16, then compute `logp` from the rounded value | same rule | differs |

The choice is one line, `DTYPE_POLICY["latents"]`, and changes the digest.

**Timestep.** Flow-GRPO training divides the FP32 timestep by 1000 and casts once. The
released pipeline, and Flow-GRPO rollout, cast to BF16 before the division. The results
differ. The released order is pinned for both passes.

## Open, outside the digest

| Item | Owning row |
| --- | --- |
| Dtypes of the CFG intermediate results and of the combined velocity | `cfg_combine_renorm` |
| Reduction order of the `logp` mean | `flow_sde_step_logp` |

## Interface

```python
from rl_engine.models.qwenimage import fingerprint as fp

fp.FINGERPRINT_SHA256                       # what other artifacts store
fp.build_fingerprint()                      # the full dict; raises if a fact was edited
fp.expected_tensor_table(fp.transformer_config())  # name -> (dtype, shape)

fp.validate_diffusers_model(model)          # class, config, names, dtypes, shapes
fp.validate_scheduler_config(pipe.scheduler.config)
fp.validate_checkpoint_folder(path)         # a local transformer/ folder
```

Every check raises `FingerprintMismatch`, a `ValueError`. Its `field` names the first wrong
field, for example `transformer.config.zero_cond_t`.

The `*_FORMULA` constants are lists of `(name, expression)`. They are executable, and the
tests run them.

## Limits of the checks

- Qwen-Image-2512, Qwen-Image-Edit and Qwen-Image-Edit-2509 have the same config and tensor
  table. `validate_diffusers_model` accepts them. Only the file hashes of
  `validate_checkpoint_folder` tell them apart.
- `check_files=False` skips file sizes and hashes. Use it for fine-tuned weights only.
- A live model must be in BF16 and must not carry adapters yet.
- The installed Diffusers version is not checked.

## Changing a pinned fact

Run `python tools/weights/snapshot_qwenimage_checkpoint.py` for Hub facts, or edit the
constant. `build_fingerprint()` then raises and prints the new digest. Put that digest in
`FINGERPRINT_SHA256` in the same commit. Artifacts with the old digest become invalid.

## Tests

```bash
python -m pytest tests/models/qwenimage/test_arch_fingerprint.py
```

The comparison with live Diffusers objects needs Diffusers. The test with the released
weights needs `RL_KERNEL_QWENIMAGE_WEIGHTS`, a folder that contains `transformer/`.
