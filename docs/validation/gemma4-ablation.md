# Gemma 4 ablation overlay

The [Gemma 4 roadmap](https://github.com/RL-Align/RL-Kernel/issues/415) groups
model-specific interventions under the existing [replay matrix](../archive/design/ws2-attention-debug-matrix.md).
`gemma4_ablation_overlay()` returns the original A0–A7 and C0–C2 rows plus
`gemma4.subprobes`. Each entry names one RFC task, its parent row, a probe and
the parent row's expectation. The manifest describes cases. It neither runs
them nor changes kernel selection.

## Compare one capture

Freeze inputs, positions, masks, checkpoint, logical ownership and pre-update
state. Change only the factor under investigation. Supply active, aligned
tensors in execution order, using a fresh A0 from the same phase. Save a
copy before an in-place operation could overwrite a capture.

```python
import torch

from rl_engine.validation.ablation.gemma4_overlay import (
    compare_gemma4_boundaries,
    gemma4_ablation_overlay,
)

probes = gemma4_ablation_overlay()["gemma4"]["subprobes"]
print([p for p in probes if p["task"] == "ablation_logit_softcap"])

raw = torch.tensor([[45.0, 0.0]])
capped = 30.0 * torch.tanh(raw / 30.0)
report = compare_gemma4_boundaries(
    "softcap_disabled",
    {"lm_head": raw, "logit_softcap": capped},
    {"lm_head": raw, "logit_softcap": raw},
)
assert report["first_drift"] == "logit_softcap"
assert report["mismatches"] == {"lm_head": 0, "logit_softcap": 1}
```

- **A4** covers known geometry or ownership mismatches. Check identity in the
  capture code first. The comparator rejects A4 probes before reading tensors.
- **C0–C2** require exact preservation of the aligned values across partition,
  batch or prefill/decode changes. A false `control_passed` invalidates that
  replay. Check the controls before interpreting a diagnostic.
- **Diagnostics** may have no drift. Counts use raw bits per element, including
  signed zero. The first changed boundary follows capture order. Its location
  alone does not establish a root cause or certify train/rollout parity.

Both captures must cover the same ordered, nonempty boundaries with matching
shapes, dtypes and devices. Use finite, dense real tensors. Compare a precision
intervention at its common output dtype. For a new factor, add a subprobe
under the relevant existing row and test the intervention separately.

## Validation

```bash
python -m pytest -v -rs tests/validation/ablation/test_gemma4_overlay.py
```

The GPU case uses the shared Triton softcap and selected-logprob operators
on two rows of 262144 logits. It checks one row alone and in a batch, then
omits softcap on fixed inputs. Check that the case for the intended CUDA or
ROCm platform ran. A skipped test provides no hardware evidence.
