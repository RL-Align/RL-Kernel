# Qwen3-8B single-node Ascend consistency check

[Task 67](https://github.com/RL-Align/RL-Kernel/issues/563) ·
Code revision `5a162b810565695aae9aef6c3fe33646e80aecb2` · 2026-12-27

The table compares each rollout with its own independently loaded actor. Each
version produced token IDs `[7891, 283]` from prompt `[9707, 11, 358, 1091]`.
The comparison uses the FP32 bit pattern of every generated token's raw
logprob, including signed zero. The first native difference is at index 0
in both versions. Both RL-Kernel comparisons passed.

| Path | Version | Bit mismatches / valid tokens | Max absolute difference |
| --- | --- | --- | --- |
| [Native](native.json) | V0 | 2 / 2 | 0.00349614024 |
| Native | V1 | 2 / 2 | 0.00349014997 |
| [RL-Kernel](rl_kernel.json) | V0 | 0 / 2 | 0 |
| RL-Kernel | V1 | 0 / 2 | 0 |

## Execution and limits

- Each run used one Ascend910_9382 device (64 GiB), one rollout worker and
  TP=CP=PP=1. The two roles ran on separate devices on the same host.
  Each process sees its assigned device as `npu:0`. The driver checks the
  pinned index and all five weight shards before loading Qwen3-8B.
- The [fixed configuration](../../../configs/integrations/orchestrators/verl/ascend/qwen3-8b-consistency.json)
  references and validates both Task 39 profiles. This run uses its own
  prompt, greedy sampling, software versions and training step. The Task 39
  910B PPO launch and dataset remain untested.
- vLLM-Ascend loads the BF16 model and runs its scheduler and sampler. Native
  uses stock vLLM and Transformers eager attention. The RL-Kernel run binds
  the loaded vLLM instance to Ascend GEMM, RMSNorm, Q/K norm, RoPE, causal
  attention, FFN and FP32 LM head operators. The separate actor uses the
  unpacked HF weights. Both roles use vLLM raw logprobs and verl's
  `logprobs_from_logits_naive` for independent scoring.
- Each request generates one greedy token from the full prefix. Positions
  start at zero, all prefix tokens are valid and attention is causal. Only
  prefixes and target IDs are sent as replay data. There is no padding,
  KV reuse, prefix caching or chunking. vLLM 0.30 warns that disabling
  chunked prefill is unsupported for this model. This test is limited to
  a single short request at a time, entirely within the token budget.
- A Megatron Core `MegatronModule` wraps the full 36-layer Transformers
  Qwen3 model. The single-stage Megatron forward/backward schedule consumes
  verl `DataProto` batches. After V0 forward-only replay, it recomputes
  the loss with gradients, checks the scores against V0 and takes one
  SGD step on the final RMSNorm scale. Other parameters are frozen.
  Each role changed 2 of 4096 BF16 elements. Gradient norms were
  0.1591292 (native) and 0.1716875 (RL-Kernel).
- The driver requires an idle engine, a successful cache reset at V1,
  unique completed request IDs and exactly one weight acknowledgement.
  It installs the updated tensor via safetensors, checks its SHA-256 again
  after rollout and launches a fresh V1 actor with the same update.
  The JSON files include versioned digests, per-token scores and source
  hashes. Cached decode, distributed execution, Megatron GPTModel, full
  parameter training and the Ray/verl PPO trainer remain untested.

## Reproduction

Run from the checkout root in an Ascend development environment. The host
used Python 3.12.16, CANN 9.2.1, torch 2.10.0+cpu, torch_npu 2.10.0.post7,
vLLM 0.30.0+empty, vllm-ascend 0.30.0 and Transformers 5.14.1.
Build the repository's Ascend extension with CANN and a C++ toolchain
available. Keep the actor's Transformers version separate from vLLM.
The following commands assume the device stack and RL-Kernel dependencies
are already installed. Use fresh target directories outside version control.

```bash
KERNEL_ALIGN_FORCE_ASCEND=1 python setup.py build_ext --inplace
python -m pip install --no-deps -t deps verl==0.6.0 megatron-core==0.18.0
python -m pip install --no-deps -t aux tensordict==0.10.0 pyvers==0.2.3 \
  orjson==3.13.0 hydra-core==1.3.2 omegaconf==2.3.0 antlr4-python3-runtime==4.9.3 \
  codetiming==1.4.0 torchdata==0.11.0 accelerate==1.16.0
python -m pip install --no-deps -t trainlib transformers==4.57.3 huggingface_hub==0.36.0
export PYTHONPATH="$PWD/aux:$PWD:$PWD/deps:$PYTHONPATH"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 VLLM_WORKER_MULTIPROC_METHOD=spawn
driver=rl_engine.integrations.orchestrators.verl.dense_consistency
ASCEND_RT_VISIBLE_DEVICES=0 python -u -m "$driver" --checkpoint /workspace/Qwen3_8b \
  --role rl_kernel --actor-path trainlib --output rl_kernel3.json
ASCEND_RT_VISIBLE_DEVICES=1 python -u -m "$driver" --checkpoint /workspace/Qwen3_8b \
  --role native --actor-path trainlib --output native3.json
```

Each driver exits 1 on differences and 0 on exact agreement. The recorded
native run exited 1. With one available device, run both commands sequentially
on device 0. Audit both files with the following command. The audit rejects
incomplete or inconsistent evidence and requires zero RL-Kernel mismatches.
The checked-in files are byte-for-byte copies with shorter filenames.

```bash
python scripts/check_ascend_qwen3_8b_consistency.py native3.json rl_kernel3.json
python scripts/check_ascend_qwen3_8b_consistency.py \
  reports/experiments/qwen3-8b-ascend-consistency/native.json \
  reports/experiments/qwen3-8b-ascend-consistency/rl_kernel.json
```

## CPU checks

The new test file passed 20 cases on Windows. The Linux run passed all 97
tests in the verl directory. Suppress vLLM startup logs on stdout for
existing CLI tests that parse JSON.

```bash
VLLM_LOGGING_LEVEL=ERROR RL_KERNEL_LOG_STREAM=stderr PYTHONPATH="$PWD:$PWD/aux" \
  VERL_V060_ROOT="$PWD/deps" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python -m pytest -q tests/integrations/orchestrators/verl --tb=short -rs
```
