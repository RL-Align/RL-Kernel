# 8x H100 first hour: fresh-box restore and staged release run (release v1)

Scope: the first 8x H100 run of release v1 (`release/muse-miles-v1` = `a47d9f6aa`, notes `20fdc6fee`, branch
`miles/muse`): 4 strict SGLang TP1 engines on GPUs 4-7 + TorchTitan FSDP2 DP4 trainer on GPUs 0-3,
`scripts/miles_e2e_lora/run_8x.sh`. Written 2026-12-25 ~04:25Z on the 2x box after a CPU-only walk through
`~/rlk-muse/export/RESTORE.md`, `export/make_export.sh`, `envs/miles-env/{restore.sh,env.sh,BUILD.md,READINESS_NOTE.md}`,
`wheelhouse/miles-env`, `out-release/final/build_src.sh`, `run_8x.sh` and `preflight.py`. Nothing here was run on an
8x box. The times are measured on the 2x box unless marked "estimate".

## Stop rule (read first)

- Run the stages in order. Each stage has a PASS line. **Stop at the first FAIL.** Do not rerun the same command
  hoping it passes. The strict path is deterministic, so a rerun of a bitwise failure gives the same failure and
  costs another 8x slot.
- On a FAIL: keep the output directory and copy the last 50 lines of the stage log. Look the symptom up in the
  "Likely failures" table of that stage. Retry only when the table says the cause was transient (network or
  download, a GPU still busy from an earlier job, a cap that was too short).
- Never "fix" a FAIL by changing pins (torch / triton / nvidia-* / sglang / torchtitan / Miles), by editing the
  release tree (a dirty tree fails P08 and makes every marker FAIL), by setting `SGLANG_RUST_BUILD_MODE=auto`, by
  `--bitcheck never`, or by `--no-smoke` before the smoke has passed once on this box.
- `run_8x.sh` exit codes: 0 PASS, 1 FAIL, 2 refused (preflight or usage). Exit 2 means nothing ran on the GPUs.

## Stage -1: on the 2x box BEFORE it is returned (gaps in the 18:08Z export)

The export in `~/rlk-muse/export` (STATUS `COMPLETE finished=2026-12-24T18:08:19Z`) is **older than the release**. On
its own it cannot restore the release run.

| # | gap | effect on the 8x box if not carried |
|---|---|---|
| E1 | `git/bundles/RL-Kernel.bundle` has `refs/heads/miles/muse` = `7a32e547d`. That is 128 commits behind `20fdc6fee`. The tag `release/muse-miles-v1` is not in any bundle. | `~/rlk-muse/miles/src` restores at the wrong tree. P08/P09/P11/P14 refer to a tree that is not there. |
| E2 | `probes/gen2all/` is not in the export (`g2_gate.py` was written 19:58Z). | P14 (bit check) and P16 (tools) FAIL. |
| E3 | `probes/tpgate/gate7_status.py` changed at 18:10Z, after the export. `out-miles-m1/g7/state` (P13's state dir in the passing rehearsal) is not in the export. Only `out-gate7` is. | P13 runs a stale tool against a fallback state dir. This was not tested. |
| E4 | `wheelhouse/miles-env` (5.3 GB, including `src/*.bundle`, `rust/{dist,prebuilt,rustup-init,cargo-registry-seed...}`, `built/sglang-1.0.2.dev115+g0a126aaf9-*.whl`) is not in the export. It was made without `--with-wheelhouse-src`, although `TODO_BEFORE_EXPORT.md` asks for it. | `envs/miles-env/restore.sh` dies at its first check (`$WH/SHA256SUMS`). Rebuilding needs the PyPI, NVIDIA and PyTorch cu134 downloads, public git clones and online rustup. RUST=cargo builds sglang's Rust code (about 14 min). |
| E5 | `probes/phaseB/bcuts` (68 GB) is excluded. | Re-make on the 8x box (Stage 3). P12/P14 need `{m10,m15}-L4`. |
| E6 | `out-release/` (release reports, `preflight-stamps`, `final/build_src.sh`) is not in the export. | No functional effect. The first preflight re-hashes all shards (about 60 s per variant). |

Carry these from the 2x box (CPU only, read-only on the release tree). `$DST` is the transfer location (the RL-kernel
copy or the 8x box):

```bash
cd ~/rlk-muse
# E1: the release branch + tag + this fixes branch (full history, about 25 MB)
git -C miles/src bundle create /tmp/release-muse-miles-v1.bundle refs/heads/miles/muse refs/tags/release/muse-miles-v1 refs/heads/rel/8x-fixes
git bundle verify /tmp/release-muse-miles-v1.bundle
# E2-E6: runtime inputs newer than the export, plus the miles-env wheelhouse
tar -cf /tmp/8x-carry.tar probes/gen2all probes/tpgate probes/m2 probes/phaseB/*.sh probes/phaseB/*.py out-miles-m1/g7/state out-gate7 \
    data/m2-mix envs/miles-env kernels/gpu_run.sh out-release/final/build_src.sh out-release/RELEASE_SUMMARY.md 8X_READINESS.md
tar -cf /tmp/bcut-prov.tar probes/phaseB/bcuts/*/muse_glimmer_provenance.json   # evidence tensor hashes of the 6 cuts (small)
rsync -a /tmp/release-muse-miles-v1.bundle /tmp/8x-carry.tar /tmp/bcut-prov.tar ~/rlk-muse/wheelhouse/miles-env "$DST"/      # wheelhouse 5.3 GB
# optional, saves Stage 3 (17.4 GB): rsync -a probes/phaseB/bcuts/m10-L4 probes/phaseB/bcuts/m15-L4 "$DST"/bcuts/
```

If the 2x box is already gone, the restore still works, but slower: build the wheelhouse again from `envs/miles-env/BUILD.md`
("How the wheels were downloaded", about 40 s of downloads plus the public git sources), and run `RUST=cargo`. The
release tree can then only come from wherever `miles/muse` was pushed. There is no other copy of `20fdc6fee`.

## Stage 0: base box checks (2 min)

```bash
date -u; nvidia-smi -L | wc -l                      # 8
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | sort | uniq -c   # 8 x H100 80GB HBM3, driver >= 580
python3.12 -c 'import sys; print(sys.version)'      # must be 3.12.3 (restore.sh asserts it)
ls /usr/include/python3.12/Python.h; g++ --version | head -1   # libpython3.12-dev; g++ 13.3 (original)
free -g | awk '/Mem/{print $2" GiB"}'               # >= 256 (P05 FAIL below), WARN below 600
df -h /home/ubuntu                                  # need >= 400 GB free: models 111 + cuts 17-68 + wheelhouse 5.3 + venv 12.3 + out >= 50
whoami; echo $HOME                                  # must be ubuntu, /home/ubuntu: venv and scripts hold absolute paths
```

Stop if the user is not `ubuntu`, or `$HOME` is not `/home/ubuntu`. The venv, the CUDA_HOME shim symlinks and the
scripts are not relocatable. A different SKU (not `H100 80GB HBM3` with 132 SMs) still runs, but P14 becomes
mandatory, and the bytes may differ.

## Stage 1: restore files, git, miles-env (about 10 min with the carried wheelhouse)

```bash
# 1a. export (RESTORE.md steps 0, 2, 3)
mkdir -p ~/rlk-muse-export && rsync -a <src>:rlk-muse/export/ ~/rlk-muse-export/
cd ~/rlk-muse-export && cat STATUS && sha256sum -c --quiet SHA256SUMS && echo MANIFEST-OK
mkdir -p ~/rlk-muse && rsync -a --exclude=/_home files/ ~/rlk-muse/ && rsync -a files/_home/ ~/
bash ~/rlk-muse-export/git/restore_git.sh           # NOT --with-pins: restore.sh clones the pins from the wheelhouse bundles
# 1b. carried files (Stage -1), on top of the export
cd ~/rlk-muse && tar -xf <dst>/8x-carry.tar
mkdir -p ~/bcut-evidence && tar -xf <dst>/bcut-prov.tar -C ~/bcut-evidence   # NOT into probes/phaseB/bcuts (the cut tool writes there)
rsync -a <dst>/miles-env/ ~/rlk-muse/wheelhouse/miles-env/     # the carried wheelhouse dir
(cd ~/rlk-muse/wheelhouse/miles-env && sha256sum -c --quiet SHA256SUMS && echo WH-OK)
# 1c. the release tree at the tag (or at the head of rel/8x-fixes when it carries code fixes)
# (miles/muse is checked out in the miles/src worktree: git refuses to fetch into it, so fetch to a side ref)
git -C ~/rlk-muse/RL-Kernel bundle verify <dst>/release-muse-miles-v1.bundle
git -C ~/rlk-muse/RL-Kernel fetch <dst>/release-muse-miles-v1.bundle '+refs/heads/miles/muse:refs/export/release/miles-muse' \
    '+refs/heads/rel/8x-fixes:refs/heads/rel/8x-fixes' '+refs/tags/release/muse-miles-v1:refs/tags/release/muse-miles-v1'
git -C ~/rlk-muse/miles/src merge --ff-only refs/export/release/miles-muse   # 7a32e547d -> 20fdc6fee (fast-forward, 128 commits)
git -C ~/rlk-muse/miles/src rev-parse --short=9 HEAD release/muse-miles-v1   # 20fdc6fee / a47d9f6aa (docs-only between)
git -C ~/rlk-muse/miles/src status --porcelain -uno                        # must print nothing (P08)
# 1d. miles-env, offline. RLK_BUILD=0: the _C that matters is the release tree's (Stage 2)
cd ~/rlk-muse && RLK_BUILD=0 bash envs/miles-env/restore.sh /home/ubuntu/rlk-muse/miles-env 2>&1 | tee ~/miles-env-restore.log
diff envs/miles-env/freeze.txt miles-env.freeze-restored.txt   # only the torch_memory_saver file:// line may differ
```

1d must print, in order: `python 3.12.3`, `rust: ... 1.92.0` (or a rustup-offline step), `CPU smoke OK (...)` and
`restored /home/ubuntu/rlk-muse/miles-env`. Measured: `RUST=prebuilt` took 275 s including a 61 s `_C` build (212 s for
restore-test2 without it). `RUST=cargo` takes about 14 min. With `RLK_BUILD=0`, step 11b (the RL-Kernel-miles `_C`
check) is skipped. That `_C` (68edae5c7) is not used by the release run. `run_8x.sh` uses `PYTHONPATH=~/rlk-muse/miles/src`.

What restore.sh sets up (it needs no environment variables, the defaults are correct for `/home/ubuntu`):
`miles-env/constraints.txt` (= `PIP_CONSTRAINT` for every pip call: torch 2.15.0+cu134, triton, nvidia-*),
`miles-env/cuda-home-cu134` (the CUDA 13.4 shim from the pip nvidia-* wheels, `make_cuda_home_shim.sh`; its symlinks
are absolute), `miles-env/src/{sglang-miles@0a126aaf, torchtitan@45e33cd4, torch_memory_saver@118b09b3}`,
`~/rlk-muse/miles-src` + worktree `~/rlk-muse/miles-v021@95d7d277`, and rust 1.92.0 in `~/.cargo` and `~/.rustup` (offline
mirror). The sglang Rust extensions: with `RUST=prebuilt` (the default), the 4 `.so` files are unpacked from
`rust/prebuilt` and sha256-checked. They are byte-identical to the evidence env. The wheel in `built/` is a reference
copy that restore.sh does not install. Runtime env: `source ~/rlk-muse/envs/miles-env/env.sh /home/ubuntu/rlk-muse/miles-env`
(CUDA_HOME = shim, venv bin + shim bin + cargo first on PATH, `SGLANG_RUST_BUILD_MODE=never`, `PIP_CONSTRAINT`, HF
offline, `PY`). `run_8x.sh` sources it itself. Source it by hand only in a subshell: it breaks venv-t37 and e2e builds in
the same shell.

| symptom | cause | action |
|---|---|---|
| `FATAL: wheelhouse sha256 check failed` / `SHA256SUMS: No such file` | E4: wheelhouse missing or partly copied | rsync the wheelhouse again (`rsync -a`, not `-L`), then rerun. Transient, retry allowed. |
| `FATAL: /home/ubuntu/rlk-muse/miles-env exists` | earlier attempt | `rm -rf ~/rlk-muse/miles-env*` (the venv and its `.log/.txt` siblings), then rerun |
| python assert `3.12.x` | the box image has another python | stop. Use an Ubuntu 24.04 image (python 3.12.3). |
| `rustc is not 1.92.0` | a different rust in `~/.cargo` | `mv ~/.cargo ~/.cargo.box; mv ~/.rustup ~/.rustup.box`, then rerun (installs 1.92 offline) |
| `Miles requirements.txt not satisfied` | wrong or missing wheels | stop, do not pip install online. Compare against `envs/miles-env/wheelhouse-manifest.tsv`. |
| `CPU smoke failed` | import error in the restored env | stop. Read `miles-env.cpu-smoke.log` and compare with `envs/miles-env/restore-test2-cpu-smoke.json`. |

## Stage 2: build the release tree's `_C` in place (about 100 s, 1 visible GPU)

The same command as the release build (`out-release/final/build_src.sh`, 2026-12-25 03:03-03:05Z, 98 s with MAX_JOBS=40).
`build_tools/extensions.py` checks torch.cuda, so one GPU must be visible:

```bash
( source ~/rlk-muse/envs/miles-env/env.sh /home/ubuntu/rlk-muse/miles-env
  cd ~/rlk-muse/miles/src
  CUDA_VISIBLE_DEVICES=0 CXX=$HOME/rlk-muse/envs/miles-env/cxx20-wrap/g++ TORCH_CUDA_ARCH_LIST=9.0 \
    KERNEL_ALIGN_FORCE_SM90=1 KERNEL_ALIGN_DET_GEMM_SM90=1 MAX_JOBS=40 $PY setup.py build_ext --inplace > ~/c-build.log 2>&1
  cd /tmp && PYTHONPATH=$HOME/rlk-muse/miles/src RL_KERNEL_REQUIRE_EXT=1 CUDA_VISIBLE_DEVICES= $PY -c "
import rl_engine._C as c, hashlib; print('EXT', c.__file__, hashlib.sha256(open(c.__file__,'rb').read()).hexdigest())
from rl_engine.ops import muse_overlay as m
[m.require(n, c) for n in m.OPS]; print('overlay require OK', sorted(m.OPS), c.gated_attention_ov_attn_build_id())" )
git -C ~/rlk-muse/miles/src status --porcelain -uno     # still nothing: _C*.so and build/ are git-ignored
```

The build must print `EXT /home/ubuntu/rlk-muse/miles/src/rl_engine/_C.cpython-312-x86_64-linux-gnu.so <sha256>` and
`overlay require OK ['gated_attn', 'lmhead_logp', 'res_f1'] gated_attn@6ceb637ed...;sm90a=1`. On the evidence box the
sha256 was `4de8500ccf20d0367c492dc1a71dfdc8b2cac7007df8b10885967dc099d05fe9`. If it is the same here, the build is
byte-identical. If it differs, P14 decides: the bytes that matter are the kernel results, not the `.so` file. (`envs/miles-env/cxx20-wrap/g++`
and `probes/miles/cxx20-wrap/g++` are the same file. The release build used the second.)

| symptom | cause | action |
|---|---|---|
| `detected CUDA version (13.4) mismatches` / system nvcc 12.x picked up | env.sh not sourced in this shell, or CUDA_HOME overridden | rerun in a fresh subshell exactly as above |
| `no CUDA GPUs` / `torch.cuda.is_available() False` during build | `CUDA_VISIBLE_DEVICES` empty | `CUDA_VISIBLE_DEVICES=0` |
| `overlay require` raises | `_C` built without SM90 or the det-gemm flags | delete `build/` and `rl_engine/_C*.so`, rebuild once with the flags above. If it raises again, stop. |

## Stage 3: models and layer cuts (download 2.5-12 min, cuts about 3 min CPU)

```bash
python3 -m venv ~/rlk-muse/hf-venv && ~/rlk-muse/hf-venv/bin/pip install --require-hashes -r ~/rlk-muse/envs/hf-venv/requirements-hashed.txt
~/rlk-muse/hf-venv/bin/hf download meta-models/Muse-Glimmer-30B     --revision 1b461a261934254dc8f8a1cdce71687c72498b50 --local-dir ~/models/Muse-Glimmer-30B     --max-workers 16
~/rlk-muse/hf-venv/bin/hf download meta-models/Muse-Glimmer-1.5-30B --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa --local-dir ~/models/Muse-Glimmer-1.5-30B --max-workers 16
```

The paths are fixed. `run_8x.sh` and `preflight.py` default to `~/models/Muse-Glimmer-30B` (1.0) and
`~/models/Muse-Glimmer-1.5-30B` (1.5). Set `HF_TOKEN` in this shell only if the repo needs it. Never write the token into
any file under `~/rlk-muse`. The revisions are the HF commits in the evidence box's `.cache/huggingface/download/*.metadata`.
P10 re-hashes every shard against the pins and fails closed on a wrong revision.

Cuts (P12 requires `{m10,m15}-L4`; L1/L16 give only a WARN when missing). Either copy them from the 2x box (Stage -1),
or make them on CPU with the release tree's tool:

```bash
( source ~/rlk-muse/envs/miles-env/env.sh /home/ubuntu/rlk-muse/miles-env; cd ~/rlk-muse/miles/src
  for v in 1.0:m10:Muse-Glimmer-30B 1.5:m15:Muse-Glimmer-1.5-30B; do IFS=: read var tag dir <<<"$v"
    CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD $PY -s -P tools/weights/muse_glimmer_layer_cut.py ~/models/$dir \
      ~/rlk-muse/probes/phaseB/bcuts/$tag-L4 --layers 4 --variant $var & done; wait )
```

(The historical path is `probes/phaseB/m0_bcuts.sh --wt ~/rlk-muse/b0/src ...`, which also runs the fail-closed
negatives. It takes about 3 min for all six cuts.) Check the cut against the evidence box. The per-tensor hashes must
match the copy kept in the export:
`python3 -c "import json,sys; a,b=(json.load(open(p))['tensor_sha256'] for p in sys.argv[1:]); print('CUT-OK' if a==b else 'CUT-DIFF')" ~/rlk-muse/probes/phaseB/bcuts/m10-L4/muse_glimmer_provenance.json ~/bcut-evidence/probes/phaseB/bcuts/m10-L4/muse_glimmer_provenance.json`
(the same for m15-L4). The evidence copy is the 2x box's provenance file, from `bcut-prov.tar` (Stage -1). A different cut changes the P14 inputs, and then P14 fails for a reason
that has nothing to do with the kernels.

## Stage 4: preflight only (dry run 16 s, then the real preflight about 2-4 min, GPU)

```bash
cd ~/rlk-muse/miles/src
scripts/miles_e2e_lora/run_8x.sh --variant 1.0 --dry-run --out ~/rlk-muse/out-8x/dry-m10     # prints the plan and the full Miles argv
( source ~/rlk-muse/envs/miles-env/env.sh /home/ubuntu/rlk-muse/miles-env
  bash scripts/miles_e2e_lora/preflight.sh --variant both --out ~/rlk-muse/out-8x/preflight-both )
```

The dry run ends with `DRY RUN: nothing launched`. Its preflight lines may read `SKIP (dry-run; WOULD FAIL)` only for
hardware checks. Any other `WOULD FAIL` is a real FAIL: fix it before the real preflight. The real preflight must end
with `[preflight] PREFLIGHT PASS -> .../preflight.json`, and each line must read:

| id | must print |
|---|---|
| P01 | `8 x NVIDIA H100 80GB HBM3, driver >= 580, cc 9.0` |
| P02 | `no compute process` |
| P03 | `132 SMs, cc 9.0 = evidence box` (another SKU: P14 becomes mandatory) |
| P05 | PASS, or WARN when RAM is below 600 GiB (FAIL below 256 GiB or MemAvailable below 200 GiB) |
| P06 | >= 50 GB free under `--out` (WARN below 150 GB) |
| P07 | `torch 2.15.0+cu134, sglang 0a126aaf9, torchtitan 45e33cd41, Miles 95d7d2776, nvcc 13.4` |
| P08 | `HEAD 20fdc6fee... tree ... tag release/muse-miles-v1` (or the fixes head), no dirty files |
| P09 | `_C sha256 ..., 27 sm90 entry points present` |
| P10 | `OK ~/models/... all shards hashed, prompt identity OK, model_id: meta-models/...` for each variant |
| P11 | `gen 2 both sides, CUBLAS env, 4 x TP1 engines + DP4, seq 16384, 1 update/step, LoRA r32/a64 x7, exact gate; decode CUDA graph ON` |
| P12 | `present [... 'm10-L4' ... 'm15-L4' ...]` (WARN if the L1/L16 cuts are missing) |
| P13 | `recorded ... gate7_8x.json from <state dir>` (record only) |
| P14 | `digests == evidence box ({'m10': '121/121 digests equal', 'm15': '121/121 digests equal'})` |
| P15 | `pinned sha256 OK ['m10', 'm15', 'both', 'selection']; correctness reward right/wrong = 1/0` |
| P16 | `8 files present` |

| failing check | likely cause | action |
|---|---|---|
| P02 | a leftover process (an earlier stage, or an orphaned sglang or ray) | `nvidia-smi`, then kill only your own leftover PIDs (`ray stop --force`). Rerunning after that is allowed. |
| P07 | a checkout not at its pin or dirty, or CUDA_HOME is not the shim | `git -C ~/rlk-muse/miles-env/src/<x> status`. Do not edit the pins. Restore again (Stage 1d). |
| P08 | a dirty release tree (an edit, or a stray file that is tracked) | `git -C ~/rlk-muse/miles/src status`. Stash or remove the change. Never commit to the release tree on the 8x box. |
| P09 | `_C` missing or not from this tree | Stage 2 |
| P10 | shards incomplete or wrong revision | download again with the exact `--revision` (a transient download error may be retried). Stop if the hashes still differ. |
| P12 | cuts missing or bad provenance | Stage 3 cuts |
| P13 | `gate7_status.py` or state dir missing | E3: carry `probes/tpgate` and `out-miles-m1/g7/state` (or set `GATE7_STATE_DIR`). Record only, but run_8x still refuses on a FAIL. |
| P14 | **digests differ from the evidence box** | Stop. Do not run the main stage. This is the "bytes depend on the build environment" case: the driver, SKU, cuts (Stage 3 check) or `_C` build differ. Record `preflight/bitcheck-*.log` and the `nvidia-smi -q` driver line. |
| P15 | `data/m2-mix/selected-full` missing or not at the pinned hashes | copy `data/m2-mix` from the export (the hashes there match the pins) |

## Stage 5: smoke only (8x layout, L4 cut, 3 steps; cap 900 s, about 3-6 min estimate)

```bash
cd ~/rlk-muse/miles/src && scripts/miles_e2e_lora/run_8x.sh --variant 1.0 --smoke-only
```

It runs the preflight again (about 2 min), then `launch smoke (cap 900s)`, then the referees. It must end with
`RELEASE RUN VERDICT: PASS (<out>/RELEASE_VERDICT.json)`, exit 0. The 2x rehearsal measured preflight 119 s and smoke
149 s (2026-12-25 04:02-04:07Z, 1 trainer + 1 engine). The 8x smoke adds the DP4 rendezvous and 4 engine loads.
On FAIL: `<out>/smoke/` (`train.log`, `rollout_engine*.log`, `verdict.json`, `m2/`). Typical first-8x failures:

| symptom | likely cause | action |
|---|---|---|
| timeout at cap, engines never ready | an engine did not start on a GPU in 4-7 (port in use, too little memory, a Rust ext not found) | grep `rollout_engine*.log` for the first Traceback. Stop and report. Do not raise the cap blindly. |
| NCCL broadcast hangs or times out (world 5) | NCCL/IB environment of the new box, or the topology | record `preflight/topology.txt` and the NCCL lines. Stop. Do not set `NCCL_*` overrides in the release run without a decision. |
| `mismatches > 0` or `k3_sum != 0` | a bitwise mismatch between trainer and engine | stop. This is the release gate. Keep the whole `<out>`. |
| reward or data error | `probes/m2` or `data/m2-mix` not carried | carry them (Stage -1), then rerun once |

## Stage 6: main 1.0 (21 trained / 20 judged steps; cap 900 + 180 x 21 = 4680 s)

```bash
cd ~/rlk-muse/miles/src && scripts/miles_e2e_lora/run_8x.sh --variant 1.0
```

This runs preflight, smoke and main again (about 5 min of extra time). That is on purpose: `RELEASE_VERDICT.json` must
carry `preflight`, `smoke` and `main` from one invocation. There is no 8x step time yet (2x 52L: 93.5-102.1 s per
step). Estimate: 30-60 min. Must print `launch main (cap 4680s)`, then `RELEASE RUN VERDICT: PASS`, exit 0. Then read
`<out>/RELEASE_VERDICT.json` and `<out>/main/verdict.json` in the order given in `docs/releases/muse-glimmer-miles-v1.md`
("What to look at"): `mismatches 0`, `k3_sum 0.0`, `recount.status: AGREE`, `layout: engines 4, engine_tp 1,
trainer_dp 4, global_batch 64`, the contract sha256 `5dae282f...a1a97a`.

## Stage 7: main 1.5 (6 trained / 5 judged steps; cap 1980 s)

```bash
cd ~/rlk-muse/miles/src && scripts/miles_e2e_lora/run_8x.sh --variant 1.5
```

Same checks as Stage 6. Optional controls come only after both PASS: `--control nc-b --steps 2` must end
`PASS-AS-CONTROL`.

## Time budget (first hour)

| stage | wall | GPU |
|---|---|---|
| -1 carry (2x box) | 5-15 min (network) | none |
| 0 base checks | 2 min | none |
| 1 restore (export, git, carried files, miles-env prebuilt) | about 10 min | none |
| 2 release `_C` | about 2 min | 1 GPU visible, no load |
| 3 models + cuts | 3-15 min download (in the background during 1-2) + about 1-3 min cuts | none |
| 4 dry run + preflight | 16 s + 2-4 min | P14 about 45 s on GPU 0 |
| 5 smoke | about 5-8 min with its preflight (estimate) | 8 |
| 6 main 1.0 | about 35-65 min (estimate; cap 78 min) | 8 |
| 7 main 1.5 | about 15-30 min (estimate; cap 33 min) | 8 |

The CPU stages (-1 to 3) take about 30-40 min. Start the model downloads first, because they run in the background.
