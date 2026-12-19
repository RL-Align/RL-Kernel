# QW4-33 · Ulysses SP local validation evidence (CPU/Gloo candidate)

This is a local CPU/Gloo validation record for branch `feat/qw4-33-ulysses-sp`.
No CUDA or ROCm device was present (`nvidia-smi` absent,
`torch.cuda.is_available() == False`). CUDA/ROCm hardware and GPU arithmetic
SP1-equivalence are **not** claimed or measured here.

## Environment

- Python 3.12.3, PyTorch `2.15.0+cpu`, Linux x86_64, little-endian
- CPU capability: `AVX512` on the default run; `AVX2` for the forced subset
  (`ATEN_CPU_CAPABILITY=avx2` exported before Python import)
- Gloo available; no CUDA/HIP; `torch.distributed` not initialized for unit tests
- Execution threads forced to 1 inside harness/contexts (`ambient=1` in runs)
- Measured allowlist recorded in `tests/validation/distributed/test_qwen4_ulysses_sp.py`:
  `{torch_version: 2.15.0+cpu, platform: linux, cpu_capability: AVX512|AVX2, byteorder: little}`

## Commands and measured results

Focused suite (includes real 2-rank and 4-rank CPU Gloo exchange/autograd tests,
including uneven and zero-token shards; QSA/GDN harness reports; layout/slicing;
tensor comparison; suite manifest; hardware-gated tests skipped locally):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. python3 -m pytest \
  tests/distributed/collectives/test_ulysses_sp.py \
  tests/distributed/transports/test_ulysses_sp_transport.py \
  tests/distributed/transports/test_ulysses_sp_zero_shard_supervisor.py \
  tests/models/qwen4/test_ulysses_sp_layout.py \
  tests/contracts/operators/test_attention_contract.py \
  tests/validation/common/test_tensor_comparison.py \
  tests/validation/distributed/test_qwen4_ulysses_sp.py \
  tests/distributed/transports/test_ulysses_sp_nccl.py \
  tests/distributed/transports/test_ulysses_sp_nccl_sp4.py \
  tests/distributed/transports/test_ulysses_sp_nccl_zero_shard.py -q -rs
```

Result: **83 passed, 3 skipped** in 50.66s (after code-review blocking fixes). Skipped items:

- `test_ulysses_sp_nccl.py`: requires 2 visible CUDA GPUs + NCCL (unrun locally)
- `test_ulysses_sp_nccl_sp4.py`: requires 4 visible CUDA GPUs + NCCL (unrun locally)
- `test_ulysses_sp_nccl_zero_shard.py`: opt-in supervised world 2/4 CUDA zero-shard probe (unrun locally)

Forced-AVX2 bounded harness subset:

```bash
ATEN_CPU_CAPABILITY=avx2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
python3 -m pytest tests/validation/distributed/test_qwen4_ulysses_sp.py -q -rs \
  -k "qsa_harness or gdn_harness_reports or gdn_oracle"
```

Result: **4 passed, 8 deselected** in 12.71s. Both QSA and GDN harness reports
passed with the AVX2 fingerprint; QSA strict-reference head-slice invariance and
GDN per-head/batched oracle cases passed.

Repository layout check:

```bash
PYTHONPATH=. python3 ci/run.py layout -q
```

Result: **40 passed, 1 skipped** in 11.61s (after final implementation/test files).

Pre-commit on all changed files: trailing-whitespace, end-of-file, large-file,
black, isort and flake8 hooks **Passed** (check-yaml no files).

Not run: `mkdocs build --strict` (mkdocs not installed locally); CUDA/ROCm hardware
tests; ROCm qualification; 4-rank GPU arithmetic invariance.

## Harness claims and limits measured

- QSA dense causal stand-in: oracle self-check cases (`fp32`, `bf16`, `fp16`,
  actual-geometry `fp32/bf16/fp16`, `reduced_hkv1_fp32`) passed; tested reports were
  SP1/SP2 FP32 equal, SP2 BF16/FP16 uneven `(5,3)`, and SP2 FP32 zero-token `(0,8)`;
  bounded SP1/SP2 FP32 report cases passed under forced AVX2.
- GDN recurrence proxy: oracle self-check cases (closed-form ratio 2/3, two-token
  FP32/BF16-state with raw-bit BF16 state and rounding discriminator, packed
  multi-slot K=40, QK L2 norm K!=V, softplus threshold, actual geometry one/two
  token, batched ratio2/two-token) passed. Tested reports were SP1/SP2 FP32 baseline
  equal shards, SP2 two-step carry, SP4 BF16-state/zero-shard `(0,2,0,2)` with
  per-head norm and non-default `channel_order`, and the suite-manifest SP1/SP2 FP32
  cases; bounded SP1/SP2 report cases passed under forced AVX2.
- Real Gloo exchange/autograd (2-ranked and 4-ranked) compared raw-bit against
  independent simulation index math, including zero-token shards, QSA SP2 and GDN
  SP2/SP4 wrappers, QSA default SP2 and dense-proxy SP4 fail-closed behavior.
- Every harness report is in-process simulation (`exchange_execution:
  "in_process_simulation"`, `exchange_simulated_in_process_no_collective_ran` in
  `notes`); the bounded 2-rank Gloo wrapper-vs-simulation cross-check is covered
  in the transport test suite as the linked real-collective evidence.

## Unrun hardware / known gaps

- 2-rank and 4-rank NCCL modules and the supervised zero-shard probe are
  hardware-gated and unrun here. The zero-shard probe sidecar is the release gate
  for any CUDA zero-token claim; `rccl` fails closed (unsupported).
- CUDA QSA strict-reference head-slice check in the exchange module is
  diagnostic-only (sidecar `qsa_cuda_reference_head_slice`); pass-gated GPU
  arithmetic invariance and production-kernel SP1 equality are owned by
  WS1/QW4-14..24 or an explicit maintainer waiver.
- GDN conv/SiLU/gated-RMSNorm/QK-norm/gates and QSA sparse/indexer paths are
  unexercised dependencies; GDN harness is a pre-conv recurrence proxy and QSA is
  a dense causal stand-in.
- ROCm is unqualified and not claimed; follow-up maps to QW4-51/QW4-34 maintainer.
- Suite manifest `ws2_suite/v1` is a new local format with no existing repo
  consumer; CLI/CI registration remains a maintainer decision.
- The harness implementation was reviewed in one zero-context code review round
  after commit; blocking findings were fixed, remaining non-blocking findings and
  coverage gaps are recorded in the design §9 and PR draft. Hardware NCCL modules
  remain unrun minimal smoke/diagnostic implementations (2-rank QSA diagnostic is
  diagnostic-only; SP4 main module covers equal/uneven positive shards; world 2/4
  zero-shard probe is opt-in supervised); production GPU arithmetic invariance stays
  with WS1/QW4-14..24 or maintainer waiver. The suite manifest loader/test matrix
  gaps, oracle fixture recipe divergence, unpinned SHA-256 constants, and edge-case
  validation gaps from code review are recorded as follow-up, not claimed fixed.
