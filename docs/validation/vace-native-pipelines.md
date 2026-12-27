# Wan VACE native pipelines

[RFC #1353, row 03(a)](https://github.com/RL-Align/RL-Kernel/issues/1353) runs three VACE programs
unmodified on the fixture `vace-recipe` (1.3B, 33 frames at 240 x 416, two reference images,
4,290 tokens, 25 steps). It compares their step time, their memory and the condition that the
transformer receives. Each program encodes and samples on its own, so their velocities have
different inputs. Row 03(b) compares velocities on fixed inputs.

**There are no results on this page yet.** They come from the final run, three rounds in one job.

**All programs run with PyTorch 2.14.0.** The recipe pins 2.6.0, which has no kernels for SM120.
Its result is the result of *the recipe's code on 2.14.0*.

| Arm | Program | Transformer weights | VAE |
| --- | --- | --- | --- |
| `recipe` | Sampler of Identity-GRPO `c46b2c09` on Diffusers 0.35.0 | FP32, BF16 autocast around each call | FP32 |
| `diffusers` | `WanVACEPipeline` of Diffusers 0.43.0, loaded as in its example | BF16, with the modules that Diffusers keeps in FP32 | FP32 |
| `omni` | `Wan22VACEPipeline` of vLLM-Omni `6039984e`, eager | BF16 | BF16, the engine's default |
| `omni-compiled` | The same with the engine's regional `torch.compile`, from an empty cache in each process | BF16 | BF16 |

The programs also differ in inputs that the report does not compare:

- **Timesteps** — Diffusers 0.43.0 computes another table: 999, 986, 971, ..., 208, 113. The other
  arms use 999, 985, 971, ..., 206, 111. Each run records its table in `settings`.
- **Text features** — Relative L2 against `recipe`, measured once: 0.073 for the prompt in all
  other arms; for the negative prompt 0.411 in `diffusers` and 0.028 in the `omni` arms. In
  `diffusers`, `ftfy` changes the characters of the negative prompt and so its tokens. The other
  differences occur with equal tokens, and their cause is not isolated.

## Run on one CUDA GPU

Two environments are needed, because the programs pin different versions of Transformers and the
Hugging Face Hub. Both have PyTorch 2.14.0.

- `RECIPE_PYTHON`: Python 3.10, Diffusers 0.35.0, Transformers 4.51.3, Accelerate 1.8.1.
- `ENGINE_PYTHON`: Python 3.12, vLLM 0.33.0, vLLM-Omni `6039984e`, Diffusers 0.43.0,
  Transformers 5.18.0.

`MODEL` is a complete snapshot of `Wan-AI/Wan2.1-VACE-1.3B-diffusers` at the revision of
[row 01](../../rl_engine/models/wan/checkpoint.json), and `IDENTITY_GRPO` a clean checkout. The
tool stops if a source file, a weight file or an environment variable is not as declared.

The card must be free, and the runs must follow each other: another process on the card changes the
times, and the tool does not look for one.

```bash
unset NVIDIA_TF32_OVERRIDE TORCH_CUDNN_SDPA_DEPRIORITIZED DIFFUSION_ATTENTION_BACKEND \
    DIFFUSERS_ATTN_BACKEND CUBLAS_WORKSPACE_CONFIG
arms=(recipe diffusers omni omni-compiled)
job=$(date +%s)
for round in 0 1 2; do
    for i in 0 1 2 3; do
        arm=${arms[(i + round) % 4]}
        python=$ENGINE_PYTHON
        [ "$arm" = recipe ] && python=$RECIPE_PYTHON
        "$python" -m tools.validation.models.vace_native_pipelines run --arm "$arm" \
            --round "$round" --job "$job" --model "$MODEL" --recipe "$IDENTITY_GRPO" \
            --out artifacts/vace-native
    done
done
"$ENGINE_PYTHON" -m tools.validation.models.vace_native_pipelines report \
    --runs artifacts/vace-native --out artifacts/vace-native.json
```

Each run writes a JSON file and the condition that the transformer received. `report` checks all
twelve runs together. It refuses the job if

- a run is missing, repeated or out of order, or starts before the timed steps of the previous run
  can have ended;
- the PyTorch version, the sources, the weight dtypes or the attention calls of a run are not the
  expected ones;
- a condition has another shape, a value that is not finite, or another digest than its run;
- the inputs or the machine differ between runs, or the settings of an arm changed between rounds.
  A setting with the same wrong value in all rounds is not found; the report shows the settings.

## Measurement protocol

- **Inputs** — All arms get the same prompts, PIL images and initial latents (FP32, CPU generator,
  seed 42), with batch size 1 and no adapter. The recipe itself trains with batch size 4 and LoRA.
- **Step time** — Wall time of one CFG pair, two transformer calls one after the other, with
  synchronization before and after. The scheduler step is not in it. The first 5 of the 25 steps
  are warm-up. The first compiled step contains the compilation and is in `pair_ms`.
- **Order** — One process per arm and round, in an order that rotates over three rounds. Compare
  arms by their ratio within a round, not by times of different jobs. The report holds the load of
  the host around each run, because a busy host slows the launches.
- **Memory** — Peak allocated and reserved bytes, separately for encoding (text and VAE) and for
  denoising. All modules stay on the card in every arm, as in the recipe's training script, so the
  denoising peak contains the text encoder and the VAE. `modules_on_card_bytes` gives their sizes.
  The reserved peak of denoising also contains what the allocator kept from encoding.
- **Attention** — After the timed steps, a second call with two steps runs its last CFG pair under
  the profiler. Its 180 attention calls (30 main and 15 control blocks, self and cross, two
  branches) must all use PyTorch SDPA with the flash kernel and BF16 queries. Under autocast the
  public SDPA function still receives FP32, so the check reads the kernel call.
- **Condition** — Taken at the input of the transformer and compared after one cast to BF16, by
  part (content to keep, content to change, mask) and by latent reference frame. The last
  reference image is latent frame 0.

## Not covered

- Velocities, hints and log-probabilities: row 03(b).
- vLLM-Omni through its server: the engine's worker runs in the measuring process, so that hooks
  can reach the transformer. The engine's scheduler and its warm-up request do not run.
- The attention kernel of the text encoder and of the VAE. They are not part of a step.
- ROCm (row 16), the 14B model (row 14), LoRA in the engine (rows 09 and 21), and other GPUs.
