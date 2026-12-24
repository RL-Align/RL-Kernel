# MiniMax-H3 x verl-omni: the RL-Kernel recipe

This folder reproduces the MiniMax-H3 RL results of RFC #420: FlowGRPO LoRA training of MiniMax-H3
text-to-audio-video (T2VA) in verl-omni, on 8 GPUs, in two arms on the same workload.

- **RL-Kernel (R/R).** The actor and the vLLM-Omni rollout both run RL-Kernel's H3 DiT, and the bytes are the
  same on both sides. On every step, each rollout velocity and SDE mean (192 digests) and each training
  recompute (96 digests) must equal the actor's, and `logprob_abs_diff_max` must be 0.
- **Stock verl-omni (P/P).** Upstream FSDP2 + Ulysses SP2 actor and stock vLLM-Omni rollout, which are separate
  code paths. The train-vs-rollout gap is upstream's `rollout_corr/logprob_abs_diff_*`, and it is never 0.

verl-omni is upstream's, unmodified: RL-Kernel is a plug-in (`rl_engine/integrations/verl_omni`, section 6).

It answers three questions:

1. Does the gate hold on your hardware (every step 0)?
2. What does one RL step cost against stock verl-omni?
3. How do you lay the 8 GPUs out?

Quick start (8 GPUs, ~300 GB disk, Hugging Face and GitHub reachable):

```bash
bash scripts/h3_verl_omni/setup.sh all        # env (~10 min) + MiniMax-H3 and reward weights (~210 GB)
bash scripts/h3_verl_omni/run.sh gate         # 2 steps: "R/R gate PASS on every step"
bash scripts/h3_verl_omni/run.sh rr           # 8 steps RL-Kernel R/R
bash scripts/h3_verl_omni/run.sh stock        # 8 steps stock verl-omni P/P
```

## Reference results

Workload G6:

- 256 x 384 pixels, 121 frames, 10 denoising steps, SDE window 3 in [0, 8];
- 4 prompts x 4 samples per step, mini-batch of 2 prompts (2 optimizer steps per training step);
- LoRA rank 64 / alpha 128, lr 3e-4;
- CLAP + ImageBind reward;
- seeds 42.

Layout:

- 2 nodes x 4 GPUs;
- actor TP4 x DP2 (one TP4 grid per node);
- rollout 2 x TP4 (one engine per node), colocated with the actor.

Code: RL-Kernel at the head of #1064, with the integration still in a verl-omni fork (`d87ba13`, based on the
commit this recipe now pins). Times are medians of steps 2-8, in seconds.

| GPUs | arm | step | gen | old_log_prob | update_actor | update_weights | peak MiB / GPU | gate |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 2 x 4 H100 (94 GB) | RL-Kernel R/R | **71.76** | 28.17 | 8.11 | 28.41 | 4.95 | 79,999 | 0 on 8/8 steps |
| | RL-Kernel, servers awake (`awake`) | 65.87 ¹ | 25.99 | 8.12 | 28.18 | 1.94 | 80,313 | 0 on 8/8 steps |
| | stock P/P (FA3 pair) | **74.71** | 28.63 | 13.25 | 25.00 | 5.50 | 62,747 | gap max 3.55e-5 .. 1.15e-4 |
| 2 x 4 B200 | RL-Kernel R/R | **47.91** | 19.52 | 4.81 | 17.84 | 4.87 | 81,026 | 0 on 8/8 steps |
| | RL-Kernel, servers awake (`awake`) | 42.15 | 16.40 | 4.77 | 18.20 | 2.23 | 81,212 | 0 on 8/8 steps |
| | stock P/P (SDPA pair) | **45.42** | 20.56 | 4.56 | 14.46 | 4.20 | 68,988 | gap max 2.1e-5 .. 1.1e-4 |

Where the reference numbers come from:

- H100 rows: R/R and stock back to back on the same two nodes, 2026-12-10. ¹ The awake run is from the same
  stack on another pair of nodes, earlier the same day.
- 100 steps of the same workload (`STEPS=100`), every gate 0 at all 100 steps for R/R: H100 R/R 74.94 s per step;
  B200 R/R 45.27 s, stock 44.14 s (stock's log-prob gap non-zero at all 100 steps).
- B200 rows: three runs back to back on the same two nodes.
- Each run takes 30-35 minutes, including model load.

Your step times should be within about 5 % of these on the same GPUs. The gate verdict must be identical.

## 1. Setup

### With the image (recommended)

`docker/Dockerfile.h3` builds the image:

- CUDA 13.0.3 devel on Ubuntu 24.04;
- the locked Python env at `/opt/h3-venv`;
- verl-omni at `/opt/verl-omni`;
- a non-root user.

Weights are not in the image. The RL-Kernel CUDA extension is built at job start, on the GPU the job uses,
because the build targets the visible GPU's architecture.

```bash
docker build -f docker/Dockerfile.h3 -t rl-kernel:h3-verl-omni .
enroot import -o h3-verl-omni.sqsh dockerd://rl-kernel:h3-verl-omni         # Slurm + enroot
apptainer build h3-verl-omni.sif docker-daemon://rl-kernel:h3-verl-omni     # Slurm + Apptainer
```

Without Docker, enroot builds the same image from the base image (as your user; the machine needs network
access):

```bash
enroot import -o cuda13.sqsh docker://nvidia/cuda:13.0.3-devel-ubuntu24.04
enroot create -n h3-build cuda13.sqsh
enroot start --root --rw -m "$PWD:/src" -e H3_VENV=/opt/h3-venv -e VERL_OMNI_DIR=/opt/verl-omni \
  -e H3_E2E_ROOT=/tmp/h3ws h3-build bash -c 'bash /src/scripts/h3_verl_omni/setup.sh system \
  && bash /src/scripts/h3_verl_omni/setup.sh env && rm -rf /tmp/h3ws /root/.cache \
  && printf "H3_IN_CONTAINER=1\nH3_VENV=/opt/h3-venv\nVERL_OMNI_DIR=/opt/verl-omni\nCUDA_HOME=/usr/local/cuda\n" >> /etc/environment'
enroot export -o h3-verl-omni.sqsh h3-build && enroot remove -f h3-build
```

Then point the scripts at the image with `CONTAINER`. `run.sh` and `setup.sh data` re-run themselves inside it,
on each node: an image name means Docker, `*.sqsh` means enroot, `*.sif` means Apptainer. The workspace and this
checkout are bound at their own (real) paths. If the weights are symlinks into other directories, add those
directories to `H3_EXTRA_BINDS` (colon-separated).

```bash
export H3_E2E_ROOT=/shared/h3-verl-omni-e2e CONTAINER=$PWD/h3-verl-omni.sqsh
bash scripts/h3_verl_omni/setup.sh data    # weights and prompts; the env is in the image
```

### On the host

You need `uv`, `git`, a CUDA 13.0 toolkit (`CUDA_HOME`, for `nvcc`), `ffmpeg`, and an NVIDIA driver R580 or newer.

```bash
export H3_E2E_ROOT=/shared/h3-verl-omni-e2e     # default ~/h3-verl-omni-e2e; must be on storage both nodes see
bash scripts/h3_verl_omni/setup.sh all
```

**Success:**

- `setup.sh env` ends with `h3 env ok` and the versions: torch 2.14.0+cu130, vllm 0.33.0, diffusers 0.43.0,
  transformers 5.19.0, ray 2.60.0, quack-kernels 0.6.5, flashinfer-python 0.7.2.post1.
- `setup.sh data` ends with `data ok`. Before that it reports `missing []` for the shards of
  `FL2VA/transformer`, `FL2VA/text_encoder` and `transformer`, an `OK` from the ImageBind sha256 check, and the 16 + 4 prompts.

What is pinned, and where (`env.sh`, `h3-env.lock.txt`):

| piece | pin |
|---|---|
| verl-omni | `verl-project/verl-omni@a634f4d8`, unmodified |
| Python packages | `h3-env.lock.txt`: the frozen env of every published run, installed with `--no-deps` |
| reward code | ImageBind `53680b02`, pytorchvideo `6cdc9293` (git, `--no-deps`) |
| MiniMax-H3 | `MiniMaxAI/MiniMax-H3@42ed227e`, `FL2VA/` (rollout pipeline) + `transformer/` (actor config) |
| CLAP | `laion/larger_clap_general@ada0c23a` |
| ImageBind weights | `seung275/imagebind_huge.pth@b17ac77b`, sha256 `d6f6c22b...2157` (Meta's URL returns 403) |
| stock FA3 kernel (Hopper) | `kernels-community/flash-attn3` v1, staged into `HF_HOME` by `setup.sh data` (runs are offline) |
| prompts | `prompts/{train,test}.txt` (16 + 4), made into parquet by `make_prompts.py` |

## 2. Gate (2 steps, ~15 min)

```bash
bash scripts/h3_verl_omni/run.sh gate                                   # one node x 8 GPUs
NNODES=2 sbatch -N 2 --gpus-per-node=4 -p <partition> --export=ALL,VARIANT=gate \
  scripts/h3_verl_omni/slurm/h3.sbatch                                  # 2 x 4 under Slurm
```

Always request the GPUs (`--gpus-per-node`): on some clusters `--exclusive` alone gives the node without its GPUs,
and `run.sh` then stops at the idle-GPU check (exit 96).

`run.sh` does the following, in order:

1. Refuses to start unless the node's GPUs are idle.
2. Builds RL-Kernel's CUDA extension in this checkout, for this GPU. The log is `build.log`; the build takes
   about 1 min.
3. Checks that `rl_engine` and `verl_omni` are imported from the two checkouts.
4. With two nodes, starts Ray, with a token on shared storage.
5. Runs verl-omni's own H3 T2VA script with the overrides of the arm, and summarizes the run.

The output is in `$H3_E2E_ROOT/runs/<variant>-<layout>-<tag>/`:

- `train.log` and `argv.txt`;
- `run_info.txt` (commits, GPUs, versions, exit code);
- `summary.json` (every gate value per step, phase medians, peak MiB per GPU);
- `smi_node*.csv`.

**Success:** exit 0, and the last lines read `steps 2: R/R gate PASS on every step`.

**Send back:** `summary.json`, `run_info.txt`.

## 3. RL-Kernel R/R and stock verl-omni (8 steps each, ~35 min each)

```bash
bash scripts/h3_verl_omni/run.sh rr
bash scripts/h3_verl_omni/run.sh stock
bash scripts/h3_verl_omni/run.sh awake     # optional: rollout servers keep their weights between steps
```

`STEPS=100` runs longer. The launchers cap a run at 15 epochs, which is 60 steps; `run.sh` raises the cap to
fit. Run the arms one after another on the same nodes, so they compare on the same hardware.

**Success:**

- `rr` and `awake`: `R/R gate PASS on every step`.
- `stock`: a non-zero `logprob_abs_diff_max` on every step.
- Step medians close to the reference table.

**Send back:** the three `summary.json` and `run_info.txt` files.

## 4. Parallel layouts

The recipe's actor is a grid of `ACTOR_TP x ACTOR_CP x ACTOR_DP` = 8 ranks (`docs/operators/h3-parallel.md`).
The rollout runs `8 / ROLLOUT_TP` vLLM-Omni engines on the same GPUs. Set the layout in the environment:

```bash
ACTOR_TP=2 ACTOR_DP=4 bash scripts/h3_verl_omni/run.sh rr                # B200: 4 x TP2 rollout engines
ACTOR_TP=1 ACTOR_DP=8 bash scripts/h3_verl_omni/run.sh rr                # B200: rollout TP2 by default
ACTOR_TP=4 ACTOR_CP=2 ACTOR_DP=1 bash scripts/h3_verl_omni/run.sh rr     # context parallel (Ulysses)
```

### Layouts and measured cost

Measured on 8 x B200 (one node), G6, at #982's head, R/R. The default layout's time on the final head is in
the reference table above.

| layout | `ACTOR_*` | rollout | step s | peak GB / GPU | fits a 94 GB H100 | gate |
|---|---|---|---:|---:|---|---|
| **TP4 x DP2 (default)** | `TP=4 CP=1 DP=2` | 2 x TP4 | 49.3 | 73-82 | yes (80 GB on H100) | 0 |
| TP4 x CP2 | `TP=4 CP=2 DP=1` | 2 x TP4 | 82.7 (see notes) | 72-80 | yes | 0 |
| TP2 x DP4 | `TP=2 CP=1 DP=4` | 4 x TP2 | 36.7 | 116-124 | no | 0 |
| TP1 x DP8 | `TP=1 CP=1 DP=8` | 4 x TP2 (`ROLLOUT_TP=2`, default) | 33.9 | 149-157 | no | 0 |
| TP1 x DP8 | `TP=1 CP=1 DP=8 ROLLOUT_TP=4` | 2 x TP4 | 40.7 | 122-131 | no | 0 |

Notes on the table:

- Stock P/P on the same day was 46.7 s.
- Every layout gives the same training bytes. `h3_grid_train_step.py` (G5) checks every layout against the
  one-GPU reference, rank by rank, and `docs/operators/h3-parallel.md` lists that evidence.
- The TP4 x CP2 row is from this recipe's own run on 2 x 4 B200 at this branch's head (`run.sh rr` with
  `ACTOR_CP=2 ACTOR_DP=1`; peak 80,086 MiB). It keeps every gate at 0; its actor update takes 47.4 s of the
  82.7 s step (TP4 x DP2: about 18 s), so prefer a layout without CP when one fits.
- Across nodes NCCL needs InfiniBand: without `libibverbs` it falls back to TCP sockets. That hardly changes
  TP4 x DP2, but measured on 2 x 4 B200 it made TP4 x CP2 340.5 s and stock P/P 515.7 s per step. `setup.sh system`
  installs the libraries and `run.sh` warns when they are missing.

### The rules, and where they are enforced

- **Tensor parallel `TP ∈ {1, 2, 4, 8}`.** The 56 attention heads split as `56 / TP / CP`; the grid refuses
  other shapes.
- **`attention=fa4` needs Ulysses context parallelism** (`cp_mode=ulysses`). `run.sh` passes both for every
  R/R variant.
- **Rollout TP equals actor TP.** The rollout replicas then load the actor's LoRA shards one to one. The one
  exception: a TP1 actor exports the cut of a TP2 or TP4 rollout. A TP1 rollout replica (whole DiT + text
  encoder, ~115 GB) does not fit next to a TP1 actor. Each replica stays inside one node, because its TP runs
  over NVLink.
- **The launchers accept the grids `4x2x1`, `4x1x2`, `2x1x4` and `1x1x8` on 8 GPUs.** The verl-omni engine
  refuses any other grid at start-up (`SUPPORTED_GRIDS`).
- **Across nodes,** ranks are packed node-major: node 0 holds ranks 0-3. The grid's collectives use the
  hierarchical (intra-node first) reduction, which gives the bytes of one node.

### Topology

| setting | 1 node x 8 GPUs | 2 nodes x 4 GPUs |
|---|---|---|
| how to start | `bash run.sh <variant>` | `sbatch -N 2 --gpus-per-node=4 ... slurm/h3.sbatch`, or `run.sh` on each node with `NNODES=2 NODE_RANK=0/1 MASTER_ADDR=<node 0> RUN_TAG=<same>` |
| storage | local is fine | `H3_E2E_ROOT` and this checkout on storage both nodes see (the LoRA sync files and the Ray token go there) |
| GPUs per node | 8 | 4; on 8-GPU nodes `run.sh` uses the first 4 visible GPUs (`CUDA_VISIBLE_DEVICES` picks others) |
| network | - | set `NCCL_SOCKET_IFNAME` / `GLOO_SOCKET_IFNAME` to the interface the nodes reach each other on if the default route does not |

### What changes per GPU

| | Hopper (H100) | Blackwell (B200) |
|---|---|---|
| RL-Kernel arm | FA4 grid attention, quack GEMMs (SM90) | FA4 grid attention, quack GEMMs (SM100) |
| stock arm | the recipe's FA3 Hub pair (`_flash_3_varlen_hub` / `FLASH_ATTN_3_HUB`) | SDPA pair (`native` / `TORCH_SDPA`); vLLM-Omni refuses FA3 off Hopper |
| memory | only TP4 layouts fit (94 GB) | every layout in the table |

`run.sh` picks the stock arm's attention pair from the GPU.

## 5. Compare and report

`python scripts/h3_verl_omni/summarize.py --brief <run dir>` prints three lines for a run:

- the step count and gate verdict;
- the phase medians;
- the highest peak.

The full JSON is in `summary.json`. Compare it with the reference table, same GPU type.

## 6. How RL-Kernel plugs in

`run.sh` runs verl-omni's `run_minimax_h3_t2va_lora_v1.sh` for both arms. For R/R it adds the plug-in:

| override | what it does |
|---|---|
| `hydra.searchpath`, `+rl_kernel=h3_t2va_lora` | selects the actor engine, the rollout pipeline and the vLLM-Omni worker (`hydra_config/rl_kernel/`) |
| `actor.strategy=rl_kernel_h3` | the engine's name; verl-omni's script sets `fsdp2` |
| `model.attn_backend=native`, `rollout.rollout_attn_backend=TORCH_SDPA` | the parts of the model outside RL-Kernel's grid |

The LoRA goes through verl-omni's own colocated sync, which pairs each actor rank with the rollout worker on its
GPU: the engine sends that worker its shard. Checkpoints hold one
file per rank (LoRA shard, optimizer, RNG) and resume on the same layout; they are not PEFT adapters.

The gate wants `actor/rlk_{velocity,mean}_mismatch`, `actor/rlk_train_{velocity,mean}_mismatch` and
`rollout_corr/logprob_abs_diff_max` at 0 on every step, with `actor/rlk_digests_compared` above 0.

The plug-in's CPU tests run in the recipe's environment (`pip install pytest` first):
`PYTHONPATH=$VERL_OMNI_DIR:$PWD pytest tests/integrations/verl_omni`.

## Not covered

- **Speed on other GPUs.** The gate is bitwise on H100 and B200. Other GPUs have not been run.
- **More or fewer than 8 GPUs.** The launchers take exactly 8.
- **Larger video.** The reference is G6 at 256 x 384. The 768p rollout is measured in #1060 / #1064, but the
  full RL step at 768p is not.
- **A trained model.** 8 steps measure the step, not the reward curve.

## Files

| file | what |
|---|---|
| `env.sh` | paths and pins; export a variable before running to override it |
| `setup.sh` | `system` (image builds), `env`, `data`, `all`, `check` |
| `h3-env.lock.txt` | the exact Python package set |
| `run.sh` | one run: `gate`, `rr`, `stock`, `awake` |
| `../../rl_engine/integrations/verl_omni/` | the plug-in |
| `slurm/h3.sbatch` | Slurm template, one `run.sh` task per node |
| `summarize.py` | run directory to gates, medians and peaks |
| `make_prompts.py`, `prompts/` | the G6 prompts |
| `../../docker/Dockerfile.h3` | the image |
