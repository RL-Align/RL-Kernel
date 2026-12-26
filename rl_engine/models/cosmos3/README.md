# Cosmos3-Edge T2I trajectory record

Capture one complete batch of Edge text-to-image denoising transitions in
`Cosmos3Trajectory`. Latents, velocities and the model timestep values use FP32.
`all_latents` and `all_next_latents` use [B, T, C, F, H, W] with the corresponding
start and end for each transition. Provide one `sigma` and `sigma_next` per sample
and denoising step. Save both prompt token ID arrays and their padding masks.

Set `sde_steps` to the batch's sorted stochastic step indices, which can be
noncontiguous. `noise` and `rollout_log_probs` contain the draws and per-sample
log-probabilities in that order. A deterministic trace uses an empty tuple and
empty stochastic tensors. Pass observed cache, adapter and profile
identities from the capture owner. The comparator checks those values and
exact tensor bytes, returning the first differing field, step and sample.

```python
from rl_engine.models.cosmos3.trajectory import Cosmos3Trajectory, compare_trajectories

baseline = Cosmos3Trajectory.load("baseline.pt")
candidate = Cosmos3Trajectory.load("candidate.pt")
print(compare_trajectories(baseline, candidate))
```

The stock VeRL-Omni FlowGRPO rollout emits `trajectory_timesteps` and
`trajectory_log_probs`, which correspond to `all_timesteps` and
`rollout_log_probs` in the training batch. The stock capture can omit
nonselected steps and does not provide the noise or cache identity needed for
this full record. Supply those fields at the capture point. This helper records
and compares evidence without running inference or recomputing scheduler values.
