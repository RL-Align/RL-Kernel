# INK-56 joint regression for the strict stack

One entry point that re-runs the bitwise gates of every layer together, so a change in one layer cannot
silently break another. Run it after any change to the strict model, the kernels, the Miles binding or the SGLang
binding.

| Layer | Code | Own gate (inventory) | In the joint run |
| --- | --- | --- | --- |
| strict model | `rl_engine/models/inkling2/strict/` | P0 identity, P1 unit suite per ARITH, P2 real weights per ARITH (`inkling2_strict_p1_check.py`) | CPU: imports, contract tables; GPU: P0, P1, P2 v1/v2/v3 |
| Miles trainer binding | `rl_engine/integrations/orchestrators/miles/` | M1 (1 GPU): Miles model through the strict package == `forward_full`, tiny + real v1/v2/v3 | CPU: bootstrap, recipe; GPU: M1 |
| SGLang rollout binding | `rl_engine/integrations/engines/rollout/sglang/inkling2_strict/` | S0-S7 (`inkling2_sglang_strict_check.py`) | CPU: stubbed package tests; GPU: S0, S4-S7 (+ S1-S3 in `full`) |
| ablations / sequence | `scripts/inkling2_ablation_model_probes.py`, `inkling2_sequence_model_checks.py` | A0-A7 per ARITH | GPU: A0-A7 v1/v2/v3 |
| WS2 | `rl_engine/integrations/common/inkling2_ws2.py` | W0 preflight (EP / FSDP2 unit tests on 4/2/1 cards) | GPU `full`: W0 |
| pair gates | `rl_engine/validation/models/inkling2/` | `validate_pair` (INK-66), `compare_performance` (INK-72), `miles_run_report` | CPU: synthetic reports; GPU: optional `e2e.report` on a real pair |

Not in the joint run (too long or a different resource): Miles M2 / E (2 x 4 H100, hours), WS2 W1-W3, SGLang
decode-profile stages, Miles M0 (pins one tree). They stay layer runbooks; point `e2e.report` at their reports to put
their verdict in the same summary.

## CPU tier (no GPU, about 10 s)

```bash
bash scripts/ink56_joint/cpu_tier.sh
```

Prints `JOINT_CPU_PASS` or `JOINT_CPU_FAIL`. It runs `tests/validation/ink56_joint` plus the CPU-capable suites of
each layer (`CPU_SUITES` in `joint_regression.py`) with `CUDA_VISIBLE_DEVICES` empty. The joint tests pin what no
layer owns:

- the arithmetic table, defaults and variable names that the env contract, the SGLang package and the strict model each
  carry (they must be the same table), and that trainer, rollout and model resolve the same backends for every ARITH
  and every diagnostic override; every contract backend is registered in the strict model;
- the readback written by the SGLang recorder and by the trainer, read back through `miles_run_report`: a trainer on
  another contract, a per-op override, or a step with no readback is caught;
- both arms of the paired run use the same recipe (same argv, only mode / arith / environment differ);
- `validate_pair` and `compare_performance` accept a clean pair and refuse a missing visit / fallback evidence, an
  unmatched pair, or a nonzero strict mismatch count;
- the GPU tier's own gate list: unique ids, every layer and every ARITH covered, each command runs the stage and ARITH its
  gate names, and every verdict parser fails when its gate's output shows a failure, is missing, or is partial.

## GPU tier (one sbatch, one verdict)

The gates are the layers' existing runbook scripts (**not part of this repository**, see below), run in parallel on the 4 cards of one node, one card per
slot (`GATES` in `joint_regression.py`, `python -m rl_engine.validation.models.inkling2.joint_regression plan`):

| slot | quick | full adds |
| --- | --- | --- |
| 0 | strict P0, P1, Miles M1, ablations v1 | |
| 1 | strict P2 v1, v2, v3, ablations v2 | |
| 2 | SGLang S0, S4, S5, ablations v3 | |
| 3 | SGLang S6, S7 | S1, S3, S2 |
| whole node, after | | WS2 W0 |

Time on one 1 x 4 B200 allocation: `full` took 1 h 06 min, of which SGLang S2 (eager v1) took 33 min; the `quick` gates
of that run were done after 28 min. H100 is slower for some stages: ask 2.5 h for `quick` and 4 h for `full`.

One card (`quick`): add `--gres=gpu:1 --cpus-per-task=8 --mem=200G --time=04:00:00` to the sbatch line. The same
gates run one after another (about 2 h of gate time on the B200 sums) and are judged the same way. The driver takes
`EXPECTED_CAP` (ablations A0) from the card; when it is not 9.0, `run.log` and `summary.log` say "this is not an H100
result". The one-card `quick` mode and the four-card `full` profile have run on B200; H100 has not been run.

Prerequisites: the container image at `<WORK>/images/miles-inkling2-mini.sqsh`, the BF16 checkpoint at
`<WORK>/models/Inkling-2-Mini-bf16`, `<W>` a clean worktree of the tree under test, the runbook folders under `$H`
(see below), and idle cards (a layer's idle check exits 96 otherwise, and that gate then shows `NOT_RUN`). Install
nothing.

```bash
sbatch -p <partition> --time=02:30:00 --output=<WORK>/jobs/exp-%j.out \
  --export=ALL,W=<W>,WORK=<WORK>,TAG=<new tag>,PROFILE=quick <W>/scripts/ink56_joint/gpu_tier.sbatch
```

Every layer refuses to reuse a `TAG`; use a new one for each run. Results: `<WORK>/joint/<TAG>/`:
`SUMMARY.md` and `summary.json` (one row per gate: `PASS`, `FAIL`, `NOT_RUN` plus the reason), `summary.log` (last line
`JOINT_PASS` or `JOINT_FAIL`; the job exit code follows it), `run.log`, `plan.txt`, `env.txt`, and one log per gate
under `gates/`. The layers' own outputs stay where their READMEs say (`<WORK>/runs/...`, `<WORK>/ink56*/...`).

A gate is judged only from what its runbook leaves behind (`gate.txt` ending `ALL_PASS`, `verdicts.txt`, the M1 JSONs,
the pytest return codes), never from the exit code of the script, and a missing file is `NOT_RUN`, which fails the
summary. Only `e2e.report` may be `NOT_RUN`. To judge an existing native + strict pair as well (INK-66 / INK-72), add
`JOINT_NATIVE_E2E`, `JOINT_NATIVE_PERF`, `JOINT_STRICT_E2E`, `JOINT_STRICT_PERF` (the perf variables take comma-separated
files) to `--export`; the throughput ratio is printed but not gated.

To judge a run that was started by hand (or to re-judge one) without a job:

```bash
python -m rl_engine.validation.models.inkling2.joint_regression summarize --work <WORK> --tag <TAG> --profile quick
```

### The layer runbooks

The GPU tier calls scripts it does not ship. `$H` (default `<W>/h100-handoff`, and inside `<W>` so that the job mounts
it) must hold `ink56-strict-model`, `ink56-sglang-binding`, `ink56-miles-binding`, `ink56-ablations-seq` and, for
`full`, `ink56-ws2`. Two things are needed from them:

- the ablation runbook must accept `EXPECTED_HEAD=any EXPECTED_TREE=any` instead of pinning one commit (the gate
  command sets both);
- the SGLang stage script must use a short `TMPDIR` (ZMQ IPC paths are limited to 107 characters).

Without them only the CPU tier and `summarize` (on the outputs of runs started by hand) are usable.

### Adding a gate or a layer

Add a `Gate` to `GATES` (command with `$H`, `$W`, `$WORK`, `$TAG`, `$GPU`), a verdict function that reads its output
files, and a case in `test_one_failing_gate_fails_the_summary_and_only_that_gate`. The CPU tier then checks that the new
gate is wired to the stage it names and that its verdict fails when its output does.

## Shared nodes

Jobs on one node share `127.0.0.1`. Each SGLang gate takes a free port, and the probe refuses to start when its port
is in use.

To rerun named gates, add `ONLY=<id>:<id>` to `--export` (new `TAG`). The other gates show `NOT_RUN`, so such a run
ends in `JOINT_FAIL` by construction: read the rows of the named gates.
