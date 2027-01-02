# Inkling 2 Mini: image-text GRPO (CUDA)

RFC #736 rows INK-61 to INK-65 and INK-70. Miles trains Inkling 2 Mini on prompts with images, in
the native and in the strict arm. The vision tower is frozen: it encodes images on both sides and
gets no gradient. The language model trains as in the text recipe.

## Enable

```bash
RLK=<RL-Kernel checkout>
export PYTHONPATH=$RLK/rl_engine/integrations/orchestrators/miles/titan_bootstrap:$RLK
export RL_KERNEL_INKLING2_IMAGES=1                                   # both arms
export RL_KERNEL_INKLING2_STRICT=1 RL_KERNEL_INKLING2_ARITH=v3       # strict arm only
export RL_KERNEL_INKLING2_SGLANG_DECODE_GRAPH=1                      # strict arm only
cd <miles> && python $RLK/scripts/inkling2_miles_geo3k.py --num-rollout 10 \
  --model-dir <models> --data-dir <datasets> --output-dir <out> \
  --extra-args "--sglang-router-policy round_robin"
```

`round_robin` spreads the requests evenly over the engines; the results below use it in both arms.
The launcher runs Miles' own `scripts/run_inkling2_mini.py` and changes its data arguments only:
Geometry3K prompts as message lists, the `math` reward and `--sglang-enable-multimodal`, as in
Miles' `run_inkling2.py --task geo3k`. Without `RL_KERNEL_INKLING2_IMAGES=1` nothing changes: the
strict engine refuses `--enable-multimodal`, and Miles behaves as published.

## What it adds

No Miles, SGLang or TorchTitan file is changed.

| Part | File | What it does |
| --- | --- | --- |
| Vision tower | `integrations/common/inkling2_vision.py` | loads SGLang's encoder with the checkpoint's 422 `model.visual.*` BF16 tensors; encodes **one image per call** |
| Trainer | `integrations/orchestrators/miles/inkling2_images.py` | the image processor that the pinned Miles lacks for this checkpoint; encodes a sample's images and puts the rows into the output of `embed_norm` |
| Strict engine | `integrations/engines/rollout/sglang/inkling2_strict/images.py` | the same encoding rule and the same place for the rows; SGLang keeps the placeholder spans, the embedding cache and the prefill chunks |
| Strict model | `models/inkling2/strict/model.py` | `forward_full` and `forward_cached` take an optional `decoder_input`; without it they run the code they ran before |

**Why one image per call.** The encoder is not batch invariant: with several images in one call, the
rows of an image depend on the others. Stock SGLang encodes all images of a prefill batch at once,
so the native arm has this difference. The strict arm encodes each image alone on both sides.

The tower stays outside the trainer's module tree, as in Miles' own frozen-tower branch, so FSDP,
the optimizer and checkpoints never see it. Miles sends the tower's weights to the engine with every
weight update, as it does for text runs.

## Results

8 x B200, one node, Geometry3K, one image per prompt, 256 samples per step, five GRPO steps per arm.
Times are means over steps 2-5, since step 1 includes warm-up. H100 not run.

| | Miles native | Strict |
| --- | --- | --- |
| Selected tokens with different bits | 2,770,130 of 2,770,132 | 0 of 2,709,225 |
| Selected tokens with different values | 2,558,998 | 0 |
| Mean absolute logprob difference, per step | 0.0138-0.0149 | 0 |
| KL, rollout to trainer, per step | 0.00066-0.00074 | 0 |
| Mean reward, five steps | 0.738 | 0.753 |
| Step time | 193.5 s | 168.5 s |
| Training time | 95.5 s | 64.8 s |
| Rollout time | 75.6 s | 81.7 s |
| Time to first token | 375 ms | 613 ms |
| Decode step | 17.4 ms | 18.9 ms |
| Peak GPU memory | 128.7 GiB | 118.0 GiB |

There is one run per arm and the arms sample different texts, so the times describe these two runs
and are not a speed comparison. Five steps show that training runs; they do not show learning.
Prompts with several images are checked on one GPU only (below), not in a Miles run.

The one-GPU check below had 0 bit mismatches: 16 prompts with one image, 6 with two and 4 without
images, sampled and scored, alone and together, before and after a weight update. With a prefill
chunk of 128 tokens, 13 of its 28 images are cut by a chunk. Text-only logprobs have the same bits
as before images were added, also with `--enable-multimodal`.

## Check

One GPU, inside the Miles image, with `RL_KERNEL_INKLING2_IMAGES=1`. `probe` starts the strict
engine and asks for prompts with one image, with two images and without images, one at a time and
all at once, before and after a weight update. `recompute` encodes the same images with the
trainer's tower and compares every returned logprob with `forward_full`, bit by bit.

```bash
CHECK="python scripts/inkling2_sglang_image_check.py"
$CHECK probe --model <bf16 dir> --data <geo3k dir> --out default.pt --log default.log
$CHECK probe --model <bf16 dir> --data <geo3k dir> --out chunk128.pt --log chunk128.log \
  --extra --chunked-prefill-size 128      # cuts images between two prefill chunks
$CHECK recompute --model <bf16 dir> --probe default.pt chunk128.pt --out images.json
```

## Refused

| Case | Where it raises |
| --- | --- |
| Video, audio, any other multimodal tensor | processor, trainer and engine |
| Precomputed embeddings, a separate encoder server | strict engine, at start or on the request |
| Prompt logprobs of image rows (`logprob_start_len` before the last image row) | strict engine, on the request |
| More than one GPU per engine | strict engine, at start |
| Pipeline or context parallelism in the trainer | trainer, at start |
| `--apply-chat-template` with image prompts | processor |

Training the vision tower is not implemented.
