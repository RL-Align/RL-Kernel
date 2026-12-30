# Wan paired performance measurements

[Row 21 of RFC #1352](https://github.com/RL-Align/RL-Kernel/issues/1352)
uses the timing routine from the [native reference](wan-native-reference.md).
The harness takes bound callbacks so the rollout and training adapters can
supply their own models. The harness tests alone do not qualify a model.

## One comparison

Call `compare_modes(fixture, profile, build)` from
`rl_engine.validation.models.wan_perf` in one process on the current GPU.
Run once per fixture (`wan13-short`, `wan13-long`, `wan5-recipe`) and per
profile selected by the block gate. Keep the hardware and software versions
with the report. Record the GPU count and logical parallel configuration.

For each of `eager` and `compile`, return a fresh mapping from `native`,
`aligned` and `strict` to `Arm`. Bind the actual execution mode and use
`torch.compile` for the compiled comparison. Check the backend in the adapter.
The harness checks the supplied identities, it cannot inspect a bound engine.
Hash the same starting weights, adapter, prompts, noise and step selection
for all arms. Keep independent state and reset mutable inputs between steps.

- `first_request` runs once before warmup. This includes lazy compilation on
  first use. Arms may share a compiler cache. The report records their order.
- `denoise` runs one inference step. `train` runs one trained CFG pair with
  backward. `optimizer` uses separate state and prepared gradients.
- Warm measurements use five warmups and twenty synchronized samples per arm
  in each of three rounds, reversing order between rounds.

Serialize the returned mapping with `json.dump(report, file, allow_nan=False)`.
Each mode has its own fixture, profile, input digest, order and measurements.
Each operation retains all elapsed times, median milliseconds, peak allocated
bytes and peak bytes above the live baseline. Time ratios divide each median
by the native median. Peak ratios use total allocated bytes when the native
peak is positive. Other resident arms contribute to the live baseline.

## Sign-off runs

Declare three distinct seeds and more than three updates before running
`paired_report(seeds, updates, run)`. The callback receives the arm name,
seed and update count and must reload the initial state for each run. Return
`seed`, `inputs_sha256` and an ordered `updates` list. Each zero-based
`step` records `reward`, `rollout_corr/logprob_abs_diff_max` and `seconds`.
The report keeps both arms for every seed, including negative outcomes.
Independent replay and the model-specific acceptance checks remain separate.

Run `python -m pytest -q tests/models/wan/test_perf.py` to exercise the protocol
with the three fixture identities and a small CUDA workload.
