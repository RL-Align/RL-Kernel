# GLM-5.4 MLA + RoPE Onepager (RFC #1388 row 14)

**What:** strict reference for the GLM-5.4 MLA front end — low-rank Q/KV
RMSNorms, the 192+64 QK split, interleaved RoPE with position offsets, and a
KV cache whose reconstruction is bitwise identical to the direct call for
matching shapes. The
DSA indexer rotation is a separate entry point with its own table.

**Where:** `rl_engine/models/glm_loop/{config,rope,mla}.py` ·
`tests/models/test_glm54_mla_rope.py` ·
[design doc](glm54-mla-rope-design.md) ·
[operator page](../operators/glm54-mla-rope.md) ·
`reports/experiments/glm54-mla-rope/h100-2026-12-29.md`

**Contract per token:** `q_nope [64,192]`, `q_rope [64,64]` rotated,
`k_nope [64,192]`, `v [64,256]` not rotated, `k_rope [1,64]` rotated and
shared across heads. FP32 arithmetic everywhere with one final rounding;
FP32 cos/sin table; GPT-J interleaved pairs.

**Pinned values (release `config.json`):** theta **8,000,000** (not 10,000),
`rope_type="default"` (no YaRN), `rope_interleave=True`,
`partial_rotary_factor=1.0`; eps 1e-5; ranks 2,048/512; indexer 32 heads x
128 dim sharing the same theta. `mrope_section` is vision-only and out of
scope.

**Key numerical finding:** the FP32 `inv_freq` (from `pow`) diverges by up
to 1.82 ULP between CPU and CUDA on 4/32 pairs, and the angle error grows
linearly with position — measured table deviation 4.5e-5 at pos 4,095,
1.56e-2 at the 1M config limit (trig itself correctly rounded on both).
Qualification uses an FP64 oracle sharing the FP32 table plus a
position-scaled envelope `pos * 2^-22 * row_max`; GEMM and norm outputs hold
a tight 2e-5 tolerance (worst measured ratio 0.166). Real defects miss the
envelope by ~3 orders of magnitude.

**Status:** 41/41 tests pass on H100 (SM90), 37/41 on CPU (4 CUDA-only
skip). Lands in parallel with rows 12/13; `strict_linear` / `strict_rmsnorm`
are the integration hooks for their qualified kernels. `strict_linear` pins
FP32 arithmetic against autocast and TF32.
