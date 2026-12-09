# DeepSeek-V4 ROCm through the official verl Plugin interface

**Status: integration preparation on the dsv4-rocm development line. Not GPU-qualified.**

This integration is intended to replace the DSV4-specific glue code in the RL-Align/verl fork with an RL-Kernel EngineRegistry Plugin and a standard verl/vLLM Worker Extension. It does not change the current dsv4-rocm branch used by AMD; this work is reviewed in a separate branch and PR.

## Intended dependency layout

- Official verl, using the extension points already used by the CUDA DSV4 Plugin (model.external_lib, EngineRegistry, worker_cls, and worker_extension_cls).
- RL-Kernel dsv4-rocm, which owns the ROCm DSV4 Actor Engine, model bindings, vLLM Worker and IPC extension.
- The vLLM and Megatron revisions pinned by the ROCm Recipe.

The Plugin module is imported through actor_rollout_ref.model.external_lib. It registers rlk_verl_megatron. The vLLM Worker Extension receives the actor's trainable native tensors through verl's BucketedWeightReceiver; the metadata sentinel is consumed by the extension and is not passed to the model loader.

The current ROCm training path exports only trainable tensors covered by _rlk_checkpoint_export_parameters. The packed FP4/FP8 base weights and their scales remain checkpoint-loaded and frozen. This is not a full-parameter RL claim.

## Install and launch

Use the ROCm image and system dependencies from the DSV4 ROCm Recipe. Install the official verl revision used by the CUDA Plugin example, then install this RL-Kernel checkout:

    git clone https://github.com/verl-project/verl.git
    cd verl
    git checkout 8c047f4d24f333c9106feefa527f711679878ddc
    pip install -e .
    cd ..

    git clone --branch dsv4-rocm https://github.com/RL-Align/RL-Kernel.git
    cd RL-Kernel
    pip install -e .

The vLLM and Megatron commits must match the ROCm Recipe's source lock. Do not use a floating vLLM or Megatron revision for a comparison run.

Set the original 43-layer checkpoint and DAPO parquet paths, then select a required matrix profile:

    PROFILE=M2F-1 \
    MODEL_PATH=/models/DeepSeek-V4-Flash \
    TRAIN_FILES=/data/dapo/train.parquet \
    VAL_FILES=/data/dapo/validation.parquet \
    bash examples/dsv4_rocm/run_grpo_plugin.sh

The initial launcher exposes the required profiles:

| Profile | Actor TP/PP/EP | Rollout TP/PP/DP | Nodes |
| --- | --- | --- | ---: |
| M2F-1 | 1/2/8 | 8/1/2 | 2 |
| M2F-2 | 1/2/8 | 4/1/4 | 2 |
| M2F-3 | 1/2/4 | 8/1/2 | 2 |
| M4-1 | 1/4/8 | 8/1/4 | 4 |
| M4-2 | 1/4/8 | 4/1/8 | 4 |
| M4-3 | 1/4/4 | 8/1/4 | 4 |

The optional cross-node placement profiles M2F-4/5 and M4-4/5 are deliberately not exposed by this initial launcher. They require explicit rank-placement integration and separate GPU qualification.

## Weight-sync contract

1. The Engine exports the trainable native checkpoint tensors and a versioned SHA256 manifest.
2. The standard verl bucketed IPC sender transfers the manifest and tensors.
3. The Worker Extension validates every tensor's name, shape, dtype and bytes.
4. The initial version is a read-only comparison against the vLLM checkpoint. Later versions are applied under the DSV4 numerical version guard.
5. The extension verifies the loaded parameters before acknowledging the new version.

The current format requires the exported trainable state to be replicated across Megatron ranks. A future EP-specific trainable expert state would need an explicit sharded export/sync contract.

## Acceptance still required

- CPU import/configuration checks against the pinned official verl and vLLM revisions.
- Real AMD GPU execution for M2F-1 through M2F-3 and M4-1 through M4-3.
- Verify the colocated synchronous path (hybrid_engine=true, vLLM sleep mode, standard IPC) on the actual ROCm image.
- After the existing fork-based AMD end-to-end runs complete, run a 20-step Plugin regression on a representative two-node and four-node profile. Require per-step zero raw-FP32 logprob mismatch, valid optimizer updates, correct weight versions, and matched performance measurements.

This Plugin preparation does not replace or modify the current fork-based AMD test environment. It is not an upstream verl PR and does not claim GPU acceptance.
