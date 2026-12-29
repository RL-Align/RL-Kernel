# DSV4 ROCm Plugin migration audit

> Historical #1037 scaffolding snapshot at `0ab84e1`. For the M2F-1 follow-up,
> see [the current integration guide](dsv4-rocm-plugin.md); GPU regression remains NOT_RUN.

Audit snapshot: 2026-12-09. RL-Kernel base `7c307333`, development branch
`dsv4-rocm-verl-plugin-local`. The initial worktree was clean. No branch switch,
merge, cherry-pick, remote write, push or PR creation is part of this change.

This is a CPU-tested integration implementation, **not a completed 43-layer GPU
milestone**. All ten full-model profiles remain BLOCKED. The profile JSONs are
unaltered snapshots of recipes main at
`0df41386b75f17aee03824c57e6aa7e98a25855a`.

## Reference architecture

- [CUDA #635](https://github.com/RL-Align/RL-Kernel/pull/635): audited the
  `rl_engine/integrations/dsv4/verl_engine.py`, `vllm_worker.py`, `vllm_model.py`,
  `verl_config/{model_engine,engine,actor,ref,critic}` and package metadata;
  also reviewed the launcher/setup/environment lock changes. Its engine is an
  independent RLK model backend. ROCm instead reuses the existing native MCore engine.
- [CUDA/V4.1 #867](https://github.com/RL-Align/RL-Kernel/pull/867): checked engine,
  worker, configuration and model-plugin changes. Neither V4.1 nor CUDA kernels
  are migrated. The worker's level-one sleep preserves checkpoint-only bases.
- [Fork #8](https://github.com/RL-Align/verl/pull/8) and
  [official #9033](https://github.com/verl-project/verl/pull/9033) add documentation,
  launch scripts and example naming changes, not an alternate trainer API.
- `model.external_lib` imports the RLK engine registration before TrainingWorker
  selects its backend. Actor strategy remains `megatron`; its nested engine
  strategy is `rlk_dsv4_rocm`. Hydra group selection is `model_engine=dsv4_rocm`.
- ROCm uses vLLM's original AMD model, selected by its own model registry.
  The existing `vllm.general_plugins` entry point stays unchanged and does not
  activate the unrelated Vime path. `worker_cls` supplies binding/loading/sleep;
  `worker_extension_cls` supplies the official colocated IPC extension.

## All Fork PRs and actual changed files

The complete state=all listing contains eight PRs, including closed and merged
PRs. The table inventories every changed file in their API diffs, rather than
limiting the audit to PR summaries. #1–#6 are merged ROCm changes; #7 is closed
without merge and concerns V4.1; #8 is open CUDA documentation. Later cumulative
source at Fork `31290b9af3b1225e928fb9385a1014557fc7484e` was checked for the final
Actor binding and worker implementations. Patch SHA256 below identifies the
actual API diff text used for each decision (not an executable source pin).

Legend: **migrate** = required RLK engine boundary; **replace** = reuse official
verl/vLLM scheduling or transport; **retain** = existing RLK diagnostic stays
independent; **exclude** = outside the Plugin scope; **blocked** = explicitly
unimplemented full-model capability.

### PR #1: [trainer, rollout] feat: add RLK DSV4 GRPO integration

State: closed; merged: `2026-11-18T01:37:02Z`. Head `784346ad07a55b83e6cf77cb937fdadd1c731b45`; base `cc35929bf8eedf5f3eb7c4ace3441dfd9f6d4c0e`.

| Original path | Diff +/− | Decision and destination | Patch SHA256 |
| --- | --- | --- | --- |
| `tests/experimental/rl_kernel/test_contract_on_cpu.py` | 151/0 | replace: new `test_verl_plugin_*` CPU contracts; old phase/diagnostic tests stay with their original path | `cef835b24dbdb9ca9e7e0f6d9840161fefc776b5028408d736a951275c54abdb` |
| `verl/experimental/rl_kernel/README.md` | 116/0 | exclude packaging/readme-only glue; new Plugin documentation and installed package entry points replace it | `f6bebb90c7ada8f3ec4b8899e1af6b3546b44c44c8722de52593703934a08f6d` |
| `verl/experimental/rl_kernel/__init__.py` | 14/0 | exclude packaging/readme-only glue; new Plugin documentation and installed package entry points replace it | `68d4e804b4697760778a2440e00fedd1fae2cf14330fe817f2671a3e53c8790c` |
| `verl/experimental/rl_kernel/acceptance.py` | 327/0 | retain as diagnostic reference; existing RLK response_bitwise remains; full Plugin 20-step acceptance runner is pending | `7aa9bba94fa8565616d4ac154a17a8c1000475157cc4aed57578632f6bd4e05e` |
| `verl/experimental/rl_kernel/config/dsv4_grpo.yaml` | 111/0 | migrate settings to installable `verl_config/`; reject standalone/hybrid mode mixing | `4955acc3f37a626bbae2fabcb782ec1fb4f586f37c12bb3e4aa0f0ab445fa295` |
| `verl/experimental/rl_kernel/main_ppo.py` | 102/0 | replace: official `verl.trainer.main_ppo`; no custom TaskRunner | `19a9ccbc185f3f97783c263537aadf1b065157fe83fbdf627a4008c6ffd9f7ff` |
| `verl/experimental/rl_kernel/rollout_worker.py` | 225/0 | migrate: `plugin_worker.py` bindings and scoped original loading; replace file/bootstrap sync with `weight_protocol.py`; retain diagnostic worker separately | `ca378e3e2bccd3a680b2f38bb77fc38c069c05dbe62b3d9f3712e5c67759ec15` |
| `verl/experimental/rl_kernel/runtime.py` | 71/0 | replace HIP visibility with official ROCm platform management; exclude hardcoded `/opt/dsv4` identity paths | `ec9c85809511fab651276e4129938c81db4446f7f0571e62dd5271263d8204bf` |
| `verl/experimental/rl_kernel/trainer.py` | 347/0 | migrate trainable export coverage to `plugin.py`; replace Trainer/ActorWorker subclass with official TrainingWorker; retain diagnostic comparison separately | `e94c3693dfd6927ef4bfa280e20eb3fe453dfee70e00c7efce151a8886fc742a` |
| `verl/experimental/rl_kernel/trainer_contract.py` | 190/0 | migrate logical token/raw score boundary to `plugin.py`; replace fixed PP2 acknowledgement rules with `ownership.py`/versioned IPC; no copied trainer guard | `632293a83363c964f4c0bcba54c8a83fab298bf038b936ef5b15f22abba96267` |
| `verl/experimental/rl_kernel/trainer_engine.py` | 368/0 | migrate: `actor_bindings.py`, `plugin.py`; retain existing `native_engine.py`; omit hardcoded diagnostic output | `704a3e5a212edb903c37b38a41062424cfbac62e2fb5135ffab7fc214a1741c2` |
| `verl/experimental/rl_kernel/trainer_rollout.py` | 126/0 | replace: official hybrid vLLM server/replica, wake/sleep and cache reset; custom physical placement remains blocked | `596d6f96433faf2451d4e147c49608af021e8c952c15faf69ad9c58db8750971` |
| `verl/experimental/rl_kernel/trainer_sync.py` | 83/0 | replace: official naive/bucketed sync; `weight_protocol.py` provides version, manifest, loader readback; no shared-file orchestrator | `702c2e85550a026a645e079abe36c6fc06b5575db7480ddf4709ddc3a6ac24a1` |

### PR #2: [RLK] Add explicit multi-node DSV4 PP2 integration

State: closed; merged: `2026-11-18T05:14:06Z`. Head `13ffe5472daa092b6482e1d1d9b36909b0d679af`; base `87c2269cdaffa97b107fb2bad58b380b2ad20ed5`.

| Original path | Diff +/− | Decision and destination | Patch SHA256 |
| --- | --- | --- | --- |
| `tests/experimental/rl_kernel/test_multinode_contract_on_cpu.py` | 171/0 | replace: new `test_verl_plugin_*` CPU contracts; old phase/diagnostic tests stay with their original path | `da0a4f5eac0b69b7deb7a373c1ae2562e4fdac3c75bf1f4e26a2315b93688afb` |
| `verl/experimental/rl_kernel/README.md` | 34/0 | exclude packaging/readme-only glue; new Plugin documentation and installed package entry points replace it | `4385c0af32f1086b7d54c0e71c355a7e7c58e5f6a66b84f156c5ec722e296d29` |
| `verl/experimental/rl_kernel/acceptance.py` | 13/29 | retain as diagnostic reference; existing RLK response_bitwise remains; full Plugin 20-step acceptance runner is pending | `96cffe8591d3adcb561aa3401f134889e59c0380def702fe37c5e26466de0002` |
| `verl/experimental/rl_kernel/cluster.py` | 144/0 | replace reservation lifecycle with official resource pools; ordered Recipe map validation in `plugin_launch.py`; runtime mapping adapter blocked | `bd69d0a275b7ff2613177dd27f7c577665e792dab5dc8a7010d3c21ab02170bb` |
| `verl/experimental/rl_kernel/cluster_contract.py` | 81/0 | replace reservation lifecycle with official resource pools; ordered Recipe map validation in `plugin_launch.py`; runtime mapping adapter blocked | `974b57aaa7075e1990e7020723e6f8c6ec58c8c21430894ad54458a367367426` |
| `verl/experimental/rl_kernel/config/dsv4_grpo.yaml` | 5/0 | migrate settings to installable `verl_config/`; reject standalone/hybrid mode mixing | `0f1bfbff0d88d9d776ff792ba5ead1330c9b7f507710ce87e46143a286e62621` |
| `verl/experimental/rl_kernel/main_ppo.py` | 5/6 | replace: official `verl.trainer.main_ppo`; no custom TaskRunner | `51c8006817ba2f7d7a55f7aff977ddc5a7dc3276bba1f8824e9e75f0228e82b6` |
| `verl/experimental/rl_kernel/rollout_worker.py` | 27/25 | migrate: `plugin_worker.py` bindings and scoped original loading; replace file/bootstrap sync with `weight_protocol.py`; retain diagnostic worker separately | `b3660529ccff548fccc5dc2348039ea818219f809880eadbb03b9bd67d6d8976` |
| `verl/experimental/rl_kernel/runtime.py` | 13/2 | replace HIP visibility with official ROCm platform management; exclude hardcoded `/opt/dsv4` identity paths | `9311182a5513ce7337659efe7206269274f719c5583bbc308fa8275538b0348c` |
| `verl/experimental/rl_kernel/trainer.py` | 32/29 | migrate trainable export coverage to `plugin.py`; replace Trainer/ActorWorker subclass with official TrainingWorker; retain diagnostic comparison separately | `c05d047daae147c082b82e141077506844f00080d761b27a1a41f0dc4d6c8669` |
| `verl/experimental/rl_kernel/trainer_contract.py` | 8/15 | migrate logical token/raw score boundary to `plugin.py`; replace fixed PP2 acknowledgement rules with `ownership.py`/versioned IPC; no copied trainer guard | `9ff754fbcbf23b74b5269ae28dcf12039a9d03fa1504ca3a78aa59990c3bcbc4` |
| `verl/experimental/rl_kernel/trainer_rollout.py` | 17/5 | replace: official hybrid vLLM server/replica, wake/sleep and cache reset; custom physical placement remains blocked | `ffaa92a6bd109babcb80d21b4890cba86693bf3458fb2d17b55f64e6cc7d65d4` |

### PR #3: [rollout, hardware] fix: scope native DSV4 W4A16 loading on gfx950

State: closed; merged: `2026-11-20T03:36:31Z`. Head `e62d0db9bba0ef6ddfc07481b7f413dd61e50c57`; base `24c6b7fc02103ea4ca6db67e52cfaa0d361ad6f5`.

| Original path | Diff +/− | Decision and destination | Patch SHA256 |
| --- | --- | --- | --- |
| `verl/experimental/rl_kernel/rollout_worker.py` | 4/1 | migrate: `plugin_worker.py` bindings and scoped original loading; replace file/bootstrap sync with `weight_protocol.py`; retain diagnostic worker separately | `21e77ef8a4519677278ab0b94f8b7793c7e665e712859704913c35b933c345c3` |

### PR #4: [trainer, rollout] fix: align DSV4 MI300X profiles and retain FP32 evidence

State: closed; merged: `2026-11-28T02:25:04Z`. Head `35dd7015a1844afbba0105dcdcc033b7134cdaa9`; base `d154f5aa3d9a5a19210bc2df499db6ef6532db90`.

| Original path | Diff +/− | Decision and destination | Patch SHA256 |
| --- | --- | --- | --- |
| `tests/experimental/rl_kernel/test_batch_evidence_on_cpu.py` | 61/0 | replace: new `test_verl_plugin_*` CPU contracts; old phase/diagnostic tests stay with their original path | `7081623c55b81c60a83be585d92fc2c201d4d2f4d14238891c8cb8ded13080bd` |
| `verl/experimental/rl_kernel/batch_evidence.py` | 78/0 | retain as diagnostic reference; existing RLK response_bitwise remains; full Plugin 20-step acceptance runner is pending | `5abdc975af7945f39af60a5ef8b75dc1be90011858eb7eb62eeaae3c81e6cc69` |
| `verl/experimental/rl_kernel/rollout_worker.py` | 11/3 | migrate: `plugin_worker.py` bindings and scoped original loading; replace file/bootstrap sync with `weight_protocol.py`; retain diagnostic worker separately | `c1bf80fb08e3b5231a96b3d60a470af1a72fc5d04d3d9338d347fa7b5c60107c` |
| `verl/experimental/rl_kernel/trainer.py` | 75/3 | migrate trainable export coverage to `plugin.py`; replace Trainer/ActorWorker subclass with official TrainingWorker; retain diagnostic comparison separately | `cf3ba2fa85c9e2d66c7ff7fb630dd24039ba6c05d25f57fbd2bdc45bab6efb8e` |
| `verl/experimental/rl_kernel/trainer_engine.py` | 12/28 | migrate: `actor_bindings.py`, `plugin.py`; retain existing `native_engine.py`; omit hardcoded diagnostic output | `e1ab8bec9b54e22048a781da5ad9a6b825b679f4cbf9fbc1c0989dcda9f99f89` |

### PR #5: [experimental] Seven-layer DSV4 actor-TP1 native phase execution and recovery

State: closed; merged: `2026-11-28T02:32:06Z`. Head `7b0bec66348ced7d40c9e3d4eec21e5516eac188`; base `508304a3d2e3fb7e3980e95b6d50791633f07cc8`.

| Original path | Diff +/− | Decision and destination | Patch SHA256 |
| --- | --- | --- | --- |
| `tests/experimental/rl_kernel/test_dp_shard_on_cpu.py` | 107/0 | replace: new `test_verl_plugin_*` CPU contracts; old phase/diagnostic tests stay with their original path | `f35a00cbe938b771df7f7cf0cb81761c63bfb40fec0158762a0b4081835f5ba4` |
| `tests/experimental/rl_kernel/test_phase_checkpoint_on_cpu.py` | 105/0 | replace: new `test_verl_plugin_*` CPU contracts; old phase/diagnostic tests stay with their original path | `11880435d908b7b2aeb43fc9d606abcc0bdc91efe6058376e1df891707d47f09` |
| `tests/experimental/rl_kernel/test_phase_layout_on_cpu.py` | 86/0 | replace: new `test_verl_plugin_*` CPU contracts; old phase/diagnostic tests stay with their original path | `5c2075091732257a60cd8453ecf18f870bcc158bd28e1fcec281a93974c5f73b` |
| `tests/experimental/rl_kernel/test_phase_ray_directory_on_cpu.py` | 33/0 | replace: new `test_verl_plugin_*` CPU contracts; old phase/diagnostic tests stay with their original path | `8866cb1e9e40b171ed292cd9e3b9ca52bd6d6dd066678459ab0f9a491397dc00` |
| `verl/experimental/rl_kernel/dp_shard.py` | 87/0 | replace: official TrainingWorker DP batch sharding; no duplicate phase scheduler | `a2db5789fdfb8b8809470276e6260ed9144c98d751cc23af88da12a795435287` |
| `verl/experimental/rl_kernel/phase_acceptance.py` | 172/0 | retain as diagnostic reference; existing RLK response_bitwise remains; full Plugin 20-step acceptance runner is pending | `031597c9c2c4e38904855cc50f2f9e3dd3ac4914b151bb0f92d44fa87921ce6f` |
| `verl/experimental/rl_kernel/phase_checkpoint.py` | 246/0 | exclude: process teardown/reconstruction and phase recovery; plugin uses native training/sleep lifecycle; resume disabled | `896bc4b7f7e0ffc6992132bfb4c0eaa064ab4aa8663e3b731f36bf2c2133b23b` |
| `verl/experimental/rl_kernel/phase_runtime.py` | 813/0 | exclude: process teardown/reconstruction and phase recovery; plugin uses native training/sleep lifecycle; resume disabled | `5e64d4e7cc0997497f47c0680e715d074f521bb8b2c8621734699d76f2659697` |
| `verl/experimental/rl_kernel/phase_update_acceptance.py` | 144/0 | retain as diagnostic reference; existing RLK response_bitwise remains; full Plugin 20-step acceptance runner is pending | `c63bc82eebb1d9cb2d2f5fc702eeb7b1925a122387a6ebf5c4b9ab424fa066d0` |
| `verl/experimental/rl_kernel/probe_topology.py` | 191/0 | retain as diagnostic reference; existing RLK response_bitwise remains; full Plugin 20-step acceptance runner is pending | `2548254d96d765bceba966876667bb3508fe4cd130d844fb9f22c2a8d00e6b85` |
| `verl/experimental/rl_kernel/rollout_worker.py` | 124/10 | migrate: `plugin_worker.py` bindings and scoped original loading; replace file/bootstrap sync with `weight_protocol.py`; retain diagnostic worker separately | `6336798408cec3447d4bb990c8675bf4b9331e2993084199176fbb9aef2cd486` |
| `verl/experimental/rl_kernel/trainer_contract.py` | 8/2 | migrate logical token/raw score boundary to `plugin.py`; replace fixed PP2 acknowledgement rules with `ownership.py`/versioned IPC; no copied trainer guard | `2d3b99ee7c264ca5ace64486bd6bf8642134035c5ac55459c95d8a0c7a523793` |
| `verl/experimental/rl_kernel/trainer_engine.py` | 51/9 | migrate: `actor_bindings.py`, `plugin.py`; retain existing `native_engine.py`; omit hardcoded diagnostic output | `c6badb8277f4ec5508c27297eafc529c3a7c54ac97581248de9e2abc66bba815` |

### PR #6: [rlk] feat: take the DSV4 layer count and pipeline split from the environment

State: closed; merged: `2026-11-27T09:46:43Z`. Head `33cef51c787274b89611b5a5ba51ff8d6ec4c3c8`; base `c39cdd4465233a199b87ef3c3ed6b0e65bff042f`.

| Original path | Diff +/− | Decision and destination | Patch SHA256 |
| --- | --- | --- | --- |
| `verl/experimental/rl_kernel/acceptance.py` | 3/3 | retain as diagnostic reference; existing RLK response_bitwise remains; full Plugin 20-step acceptance runner is pending | `945c34ca79d3b116706f3af1a4aa9da9172f5fe62e4c10ed28cc667e01b3fc2b` |
| `verl/experimental/rl_kernel/cluster.py` | 4/2 | replace reservation lifecycle with official resource pools; ordered Recipe map validation in `plugin_launch.py`; runtime mapping adapter blocked | `722d31ed6476ec712fd81509df78e97dc79e0f0f0782e5aaca19a0fefac310b5` |
| `verl/experimental/rl_kernel/cluster_contract.py` | 25/2 | replace reservation lifecycle with official resource pools; ordered Recipe map validation in `plugin_launch.py`; runtime mapping adapter blocked | `06147d4345ac9c2c49d6e104efbe59cfd90faf19012cb63fdd48b230d55bf8d5` |
| `verl/experimental/rl_kernel/trainer_contract.py` | 6/6 | migrate logical token/raw score boundary to `plugin.py`; replace fixed PP2 acknowledgement rules with `ownership.py`/versioned IPC; no copied trainer guard | `197e6e4d31471e93224980d580b79d859872c40cb5fd5ba562785d478cf99c8c` |
| `verl/experimental/rl_kernel/trainer_rollout.py` | 1/1 | replace: official hybrid vLLM server/replica, wake/sleep and cache reset; custom physical placement remains blocked | `c5551f88af68f64e3c45831347729c5b5074a7e1d7f0c5cc4fd200d134865f12` |
| `verl/experimental/rl_kernel/trainer_sync.py` | 2/1 | replace: official naive/bucketed sync; `weight_protocol.py` provides version, manifest, loader readback; no shared-file orchestrator | `61a48c3e5468c61ffc02c4b6552420ed9045e7fbc738bc6df6d097ca99cebb8f` |

### PR #7: [model, data] fix: DeepSeek-V4.1 config and prompt support (ported from verl #7483)

State: closed; merged: `None`. Head `1f0d42e77dfd5590f49bce9ce444b4db2ddb6834`; base `31290b9af3b1225e928fb9385a1014557fc7484e`.

| Original path | Diff +/− | Decision and destination | Patch SHA256 |
| --- | --- | --- | --- |
| `tests/utils/test_continuous_token_on_cpu.py` | 27/1 | exclude: V4.1 tokenizer/config change; no DSV4 ROCm dependency | `0873ebc094431f9297f554f0cd911896f8a07f9e1cda9db26065a070da994ad7` |
| `tests/utils/test_load_auto_config_on_cpu.py` | 54/0 | exclude: V4.1 tokenizer/config change; no DSV4 ROCm dependency | `3443bc9d64d1dfb9c52adada3e6f93861f0612a00c168e9c3d4f4bafc1958b87` |
| `verl/utils/model.py` | 21/1 | exclude: V4.1 tokenizer/config change; no DSV4 ROCm dependency | `7d25860e48bbec0b1c03d44b573fe855e8efc69496262b1b94e37cae5eed84fe` |
| `verl/utils/tokenizer/continuous_token_wiring.py` | 4/1 | exclude: V4.1 tokenizer/config change; no DSV4 ROCm dependency | `fe38efd2c5fb45e35d761d50dcf445f40cdf4363bd196b024bca7ce34323e870` |
| `verl/utils/tokenizer/deepseek.py` | 30/2 | exclude: V4.1 tokenizer/config change; no DSV4 ROCm dependency | `955936bc20fe521a6ac2354ab14532b2c65fdde8f2ba553f0dd6b46ffd70970d` |
| `verl/workers/config/model.py` | 6/19 | exclude: V4.1 tokenizer/config change; no DSV4 ROCm dependency | `dec13626a8548bb60bce41c2ce7ff7a4d789741e31f6d2a96b3a5e7bbec3cc28` |

### PR #8: [doc, recipe] feat: zero-mismatch DeepSeek-V4 / V4.1 LoRA GRPO with RL-Kernel

State: open; merged: `None`. Head `cf5a4c157a701a04d5752409aa2a3c5c2a38e2fc`; base `31290b9af3b1225e928fb9385a1014557fc7484e`.

| Original path | Diff +/− | Decision and destination | Patch SHA256 |
| --- | --- | --- | --- |
| `docs/advance/rl_kernel_zero_mismatch.md` | 116/0 | exclude implementation: CUDA documentation/example reference only | `accd9c437c1e7081c301bd0d3248391dcb3020b83a291795a6fb7a19ef5bfe57` |
| `docs/index.rst` | 1/0 | exclude implementation: CUDA documentation/example reference only | `aa7bf3dff085bfd74ef7353c6a234dc0cb7d9fcd3581a540269fa1fb30464780` |
| `examples/README.md` | 1/1 | exclude implementation: CUDA documentation/example reference only | `a9498495141c25e808fb3acbf74d3b51f30cf67b8e4897fff2a25282a9a20f56` |
| `examples/tuning/lora/run_deepseek_v4_rlkernel.sh` | 166/0 | exclude implementation: CUDA documentation/example reference only | `7084abbc01ca1c33acacf7e9a0c528e8a2eefa9a3061eef18a5b0f86201bc435` |
| `tests/special_sanity/check_example_naming.py` | 2/1 | exclude implementation: CUDA documentation/example reference only | `8ba20f029f74b5a9b8eb8b9607740524aa2150ed7a269ec08af6289f98cee9c6` |

## Changed-file inventory and reason

Only `pyproject.toml` and `MANIFEST.in` modify existing files; the other 34 files are new. No native operator, existing Engine, diagnostic worker, existing launcher, Trainer or Worker source was changed.

| Status | File | Reason |
| --- | --- | --- |
| A | `.github/workflows/dsv4-rocm-plugin-cpu.yml` | Run only new Plugin CPU contracts against immutable official verl. |
| M | `MANIFEST.in` | Include installed Hydra YAML resources in source distributions. |
| A | `docs/integrations/orchestrators/verl/dsv4-rocm-plugin-audit.md` | Record all eight Fork PRs, every changed file, decisions, source identities and file inventory. |
| A | `docs/integrations/orchestrators/verl/dsv4-rocm-plugin-pr.md` | Provide the requested complete local-only PR description for review. |
| A | `docs/integrations/orchestrators/verl/dsv4-rocm-plugin-validation.md` | Separate actual CPU/static/package results from unsupported environment and GPU cases. |
| A | `docs/integrations/orchestrators/verl/dsv4-rocm-plugin.md` | Document architecture, interfaces, training scope, weight flow and blockers. |
| A | `examples/dsv4_rocm/run_grpo_plugin.sh` | Expose exact profile inspection and a nonzero BLOCKED execution exit. |
| A | `examples/dsv4_rocm/sources.lock.json` | Record audited source pins and distinguish historical versions from unknown AMD runtime evidence. |
| M | `pyproject.toml` | Add the optional Hydra dependency and include YAML in wheels. |
| A | `rl_engine/integrations/engines/rollout/vllm/plugin_worker.py` | Migrate original loading/operator binding, preserve frozen bases on sleep, and implement checked official IPC plus live readback. |
| A | `rl_engine/integrations/orchestrators/verl/actor_bindings.py` | Reuse the final Fork Actor operator wiring without diagnostic or scheduling code. |
| A | `rl_engine/integrations/orchestrators/verl/ownership.py` | Validate actual PP/EP/DP ownership and broadcast each original tensor with replica checks. |
| A | `rl_engine/integrations/orchestrators/verl/plugin.py` | Register the AMD engine, reuse native execution, and enforce raw-score/padding/trainable coverage. |
| A | `rl_engine/integrations/orchestrators/verl/plugin_launch.py` | Validate exact Recipe geometry/rank maps and expose each unresolved full-model blocker. |
| A | `rl_engine/integrations/orchestrators/verl/verl_config/__init__.py` | Make the Hydra resource directory an importable Python package. |
| A | `rl_engine/integrations/orchestrators/verl/verl_config/actor/dsv4_rocm_actor.yaml` | Select native MCore actor scheduling with the RLK engine backend. |
| A | `rl_engine/integrations/orchestrators/verl/verl_config/critic/dsv4_rocm_critic.yaml` | Keep the GRPO critic inactive; no unsupported DSV4 value engine is advertised. |
| A | `rl_engine/integrations/orchestrators/verl/verl_config/dsv4_rocm_grpo.yaml` | Compose official GRPO/sync/hybrid configuration and explicitly propagate Ray worker environment. |
| A | `rl_engine/integrations/orchestrators/verl/verl_config/engine/dsv4_rocm.yaml` | Extend official MCore defaults with the native engine config, disabled fused paths and long-context workspace budget. |
| A | `rl_engine/integrations/orchestrators/verl/verl_config/model_engine/dsv4_rocm.yaml` | Select the installable dsv4_rocm actor/ref/critic Hydra config groups. |
| A | `rl_engine/integrations/orchestrators/verl/verl_config/ref/dsv4_rocm_ref.yaml` | Provide the native language engine in forward-only reference mode. |
| A | `rl_engine/integrations/orchestrators/verl/verl_config/topologies/m2f-1.json` | Preserve the exact M2F-1 ordered topology from the audited Recipe; inspected and validated, not executable admission. |
| A | `rl_engine/integrations/orchestrators/verl/verl_config/topologies/m2f-2.json` | Preserve the exact M2F-2 ordered topology from the audited Recipe; inspected and validated, not executable admission. |
| A | `rl_engine/integrations/orchestrators/verl/verl_config/topologies/m2f-3.json` | Preserve the exact M2F-3 ordered topology from the audited Recipe; inspected and validated, not executable admission. |
| A | `rl_engine/integrations/orchestrators/verl/verl_config/topologies/m2f-4.json` | Preserve the exact M2F-4 ordered topology from the audited Recipe; inspected and validated, not executable admission. |
| A | `rl_engine/integrations/orchestrators/verl/verl_config/topologies/m2f-5.json` | Preserve the exact M2F-5 ordered topology from the audited Recipe; inspected and validated, not executable admission. |
| A | `rl_engine/integrations/orchestrators/verl/verl_config/topologies/m4-1.json` | Preserve the exact M4-1 ordered topology from the audited Recipe; inspected and validated, not executable admission. |
| A | `rl_engine/integrations/orchestrators/verl/verl_config/topologies/m4-2.json` | Preserve the exact M4-2 ordered topology from the audited Recipe; inspected and validated, not executable admission. |
| A | `rl_engine/integrations/orchestrators/verl/verl_config/topologies/m4-3.json` | Preserve the exact M4-3 ordered topology from the audited Recipe; inspected and validated, not executable admission. |
| A | `rl_engine/integrations/orchestrators/verl/verl_config/topologies/m4-4.json` | Preserve the exact M4-4 ordered topology from the audited Recipe; inspected and validated, not executable admission. |
| A | `rl_engine/integrations/orchestrators/verl/verl_config/topologies/m4-5.json` | Preserve the exact M4-5 ordered topology from the audited Recipe; inspected and validated, not executable admission. |
| A | `rl_engine/integrations/orchestrators/verl/weight_protocol.py` | Frame and validate named tensor streams, checkpoint identity, versions and real parameter loading. |
| A | `tests/integrations/common/test_verl_plugin_distributed.py` | Verify real CPU/Gloo PP/EP transfer and replica-divergence rejection. |
| A | `tests/integrations/common/test_verl_plugin_entrypoints.py` | Verify registration/import contracts, raw logprob autograd, logical padding, optimizer/version guards, real Hydra and exact profile maps. |
| A | `tests/integrations/common/test_verl_plugin_upstream_ipc.py` | Exercise the actual pinned upstream two-process CPU ZMQ/SHM bucket lifecycle. |
| A | `tests/integrations/common/test_verl_plugin_weights.py` | Test manifests, metadata, names, shape/dtype/SHA, initial checkpoint readback and ownership failure cases. |
