# MAGI-2 Preview text conditioning

[RFC #1114 Row 30](https://github.com/RL-Align/RL-Kernel/issues/1114) supplies the two text inputs for the Row 03 sampler. Pass a local `text_encoder` directory. The Preview tokenizer runs separately per branch with right padding, truncation at 7,000 tokens and the split used by SandAI's [Apache-2.0 reference](https://github.com/SandAI-org/MAGI-2-preview/blob/073c84f2102ec3c9287623113a103c14402770ad/inference/model/qwen35.py). Keep whitespace, omit chat templates and select hidden state -3 before final normalization. Use plain text as in Row 03. Render structured scene descriptions to compact Markdown first.

```python
from pathlib import Path
from rl_engine.models.magi2.native_text_conditioning import PreviewTextEncoder

encoder = PreviewTextEncoder(Path("text_encoder"))
features = encoder.conditioning(positive, negative)
# Supply **features to prepare_model_input alongside the latent and CFG arguments.
```

The two keys are `txt_feat` and `null_txt_feat`. Each contains a contiguous BF16 tensor of shape [1, branch length, 5120]. Calling `encode` on one string also returns the exact presentation, CPU token IDs and mask.

## Reproduce the comparison

Use Python 3.12 with PyTorch 2.14.0+cu130, Transformers 5.5.0, tokenizers 0.22.2 and the PyTorch fallback for gated delta attention. The comparison used one B200 with TF32 matmul disabled. Set PREVIEW to SandAI-org/MAGI-2-preview at 073c84f2102ec3c9287623113a103c14402770ad and WEIGHTS to sand-ai/MAGI-2-preview at 2dea51b64db47ee5b4402d36fd90829a0c58913b. Only the text encoder component is needed. Verify the 11 weight shards and tokenizer against PUBLISHED_TEXT_ENCODER_ARTIFACTS and the config and index against the Row 01 hashes. Use a fresh output directory for each profile and keep reference tensors local.

```bash
export HF_HUB_OFFLINE=1
python -m pytest -q tests/models/magi2/test_native_text_conditioning.py tests/models/magi2/test_official_fixtures.py tests/models/magi2/test_checkpoint_identity.py
for precision in bf16 fp32; do
    python -m tools.validation.models.magi2_text capture "$WEIGHTS/text_encoder" "$OUT" \
        --official "$PREVIEW/inference/model/qwen35.py" --precision "$precision"
done
python -m tools.validation.models.magi2_text compare "$WEIGHTS/text_encoder" "$OUT"
```

The validator captures the IDs and mask actually passed to the official text model. The six calibration prompts include the seed 17 positive text, CJK, mixed script and whitespace. Seeds 18 and 19 reuse the same positive text. The common negative and seed 42 positive are held out. Row 03's `compute_tensor_limit` freezes twice the maximum official BF16 to FP32 errors before scoring. The B200 relative L2 limit was 0.041631512218008565 and the maximum error over RMS limit was 1.806979260004955. A candidate outside those bounds must be at least as close to FP32 on both metrics as the official BF16 result.

All eight presentations, token sequences, masks and embedding bytes matched the BF16 reference. The positive lengths were 19 and 18 for seeds 17 and 42, with 429 negative tokens in each case. The held-out negative BF16 to FP32 maximum error over RMS was 1.9813966894545796. Native to official BF16 error was zero. Repeated sampling inputs were byte-identical. This check ends at the conditioning interface and does not run the DiT, image conditioning or media generation.
