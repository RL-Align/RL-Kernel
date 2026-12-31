# QW4-33 · Ulysses SP local validation evidence (CPU/Gloo candidate)

This is a local CPU/Gloo validation record for branch `feat/qw4-33-ulysses-sp`.
No CUDA or ROCm device was present (`nvidia-smi` absent,
`torch.cuda.is_available() == False`). CUDA/ROCm hardware and GPU arithmetic
SP1-equivalence are **not** claimed or measured here; all CUDA/NCCL tests are
hardware-gated and unrun, and CUDA acceptance remains pending target-GPU execution.

## Environment

- Python 3.12.3, PyTorch `2.15.0+cpu`, Linux x86_64, little-endian
- CPU capability: `AVX512` on the default run; `AVX2` for the forced subset
  (`ATEN_CPU_CAPABILITY=avx2` exported before Python import)
- Gloo available; no CUDA/HIP; `torch.distributed` not initialized for unit tests
- Execution threads forced to 1 inside harness/contexts (`ambient=1` in runs)
- Harness/oracle numeric context pins `torch.set_default_dtype(torch.float32)` and
  disables CPU autocast; all fixture/oracle tensors specify CPU + dtype explicitly,
  so global default dtype changes do not change fixture bytes/results
- Measured allowlist recorded in `tests/validation/distributed/test_qwen4_ulysses_sp.py`:
  `{torch_version: 2.15.0+cpu, platform: linux, cpu_capability: AVX512|AVX2, byteorder: little}`
- Pinned default fixture SHA-256 constants (`PINNED_FIXTURE_SHA256` in the same test module):
  - QSA default: `caf0cd15b01b335f925c3577a1cc978e772ea2dbbc6bc5dd816c04035f33cf85`
  - GDN default step 1: `dae166517ce46803660d47a88fdd01859cf4dc3b59dc1b917f08c133cbd2b08a`

## Commands and measured results

Focused suite (includes real 2-rank/4-rank CPU Gloo exchange/autograd tests,
SP1-reference closed loop, invalid-input synchronized preflight tests, ownership
fault-injection tests, QSA/GDN harness reports, layout/slicing, tensor comparison,
suite manifest, CPU fixture tests in hardware-gated modules; hardware tests skipped):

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

Result: **116 passed, 3 skipped** in 101.40s (after independent review P1/P2 fixes,
second re-review P1 fixes, zero-context review round-1 fixes, and PR review
follow-up fixes). Skipped items (all hardware-gated):

- `test_ulysses_sp_nccl.py`: requires 2 visible CUDA GPUs + NCCL (unrun locally)
- `test_ulysses_sp_nccl_sp4.py`: requires 4 visible CUDA GPUs + NCCL (unrun locally)
- `test_ulysses_sp_nccl_zero_shard.py`: opt-in supervised world 2/4 CUDA zero-shard
  probe (unrun locally)

The three hardware-gated modules also contain CPU fixture-validity tests, which
pass locally (included in the 116 passed above) and validate the shared world-2/4
exchange geometry/patterns without GPUs.

Forced-AVX2 bounded harness subset:

```bash
ATEN_CPU_CAPABILITY=avx2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
python3 -m pytest tests/validation/distributed/test_qwen4_ulysses_sp.py -q -rs \
  -k "qsa_harness or gdn_harness_reports or gdn_oracle"
```

Result: **4 passed, 19 deselected** in 11.34s.

Forced-AVX2 pinned fixture hash check:

```bash
ATEN_CPU_CAPABILITY=avx2 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
python3 -m pytest tests/validation/distributed/test_qwen4_ulysses_sp.py -q -rs \
  -k "default_fixture_sha256"
```

Result: **1 passed, 22 deselected** in 12.98s (same pinned hashes as AVX512).

Repository layout check:

```bash
PYTHONPATH=. python3 ci/run.py layout -q
```

Result: **40 passed, 1 skipped** in 11.23s.

Pre-commit on all changed files: trailing-whitespace, end-of-file, large-file,
black, isort and flake8 hooks **Passed** (check-yaml no files). `ruff check` on the
changed Python files reports only pre-existing B007/B018/B905 findings; the PR
follow-up removes prior B023 closure findings and introduces no new ruff findings.

Not run: `mkdocs build --strict` (mkdocs not installed locally); all CUDA/ROCm
hardware tests; ROCm qualification; GPU arithmetic invariance.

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
- GDN ownership expected slices now use independent fixed-geometry arithmetic
  (`_independent_gdn_rank_geometry`), not `GDNHeadSlicing`/`global_channel_range`;
  fixture sizing also comes from independent geometry, and per-rank/per-role metadata
  controls compare tested channel order, channel totals, global/local channel ranges
  and canonical local conv-channel restoration against independent geometry;
  fault-injection tests for Q/K channel swap, wrong rank, channel offset, ignored
  non-default channel order (including equal-width `("k","q","v")` Q/K swap), broken
  local restore, and inflated `channel_total` all fail ownership controls as required.
- Fixture generation/oracles are isolated from global default dtype (explicit
  CPU/FP32 tensors + pinned numeric context); a test runs both harnesses and cleared
  oracle caches under `torch.set_default_dtype(torch.float64)`, comparing fixture
  hashes equal to the FP32-default run; pinned SHA-256 constants match on AVX512 and
  AVX2.
- Simulation wrappers now enforce the same fixed-shape/dtype/dense-CPU boundary
  contract as real wrappers (including int64/sparse/wrong-head-dim/cross-rank dtype
  negative tests).
- Real Gloo exchange/autograd (2-ranked and 4-ranked) compared raw-bit against
  independent simulation index math in both directions, including zero-token shards,
  uneven shards, FP32/BF16/FP16, distinct asymmetric gradients, QSA SP2 and GDN SP2
  wrapper forward/inverse backward, GDN SP4 `to_head_sharded` forward/backward (SP4
  inverse not covered), full per-role gradient checks, mixed `requires_grad`/unused
  outputs (GDN SP2), non-default subgroup with group-local ranks, and QSA default
  SP2/dense-proxy SP4 fail-closed behavior.
- Real 2-rank Gloo SP1-reference closed loop passed: SP1 full reference -> token shard
  -> real Gloo all-to-all -> local per-head GDN / dense QSA reference -> real inverse
  exchange -> SP1 output/state/LSE raw-bit comparison.
- Single-rank invalid inputs fail synchronously without hanging peers: rank-0 CSR
  `a` (legal CSR fixture, GDN wrapper), sparse-COO output gradient (backward), and
  nested-tensor GDN Q (rank 0 or rank 1), QSA Q, GDN/QSA inverse `out` all surface as
  `UlyssesSPPreflightError` on both ranks in bounded 2-rank Gloo fork workers
  (nested fixtures are built before fork to avoid fork/threadpool deadlocks).
  Nested tensors are rejected via `is_nested` before any `.shape`/shape transform in
  Qwen4 wrappers, algorithm observation/output validation, simulation/slicing helpers
  and transport; nested output gradients passed to public `Tensor.backward` are
  rejected by PyTorch autograd before the custom backward and are a documented caller
  precondition.
- Gathered record validation rejects contradictory peer records (`api_available=false`,
  `backend_supported=false`, `group_world_size` mismatch, mismatched/missing
  `observed_shape`, `shard_lengths` containing `None`, role/general error with
  `validation_ok=true`, mixed-topology index overruns) as synchronized preflight errors
  without TypeError/IndexError crashes.
- Supervised probe kills the entire process group with bounded waits (SIGTERM grace
  then SIGKILL group even after direct-child exit); descendant-ignores-SIGTERM
  regression test passes; both main NCCL modules use `run_supervised_probe`.
- Every harness report is in-process simulation (`exchange_execution:
  "in_process_simulation"`, `exchange_simulated_in_process_no_collective_ran` in
  `notes`); the real-Gloo tests above are the linked real-collective evidence.

## PR review follow-up (maxiaosong1124 CHANGES_REQUESTED)

All blocking/should-fix/nit items were addressed locally on CPU:

- Blocking: `TorchDistributedUlyssesTransport.observe()` now queries
  `torch.cuda.is_available()`/`current_device()` only when the backend device type is
  CUDA; Gloo/CPU and unknown backends return `current_cuda_device=None` with zero CUDA
  calls. Unit tests monkeypatch CUDA available and assert zero call counts for Gloo,
  one call for NCCL, and a fork-started 2-rank Gloo worker test mirrors the
  `Cannot re-initialize CUDA in forked subprocess` failure. Real CUDA-host fork
  rerun remains pending target GPUs.
- CUDA sidecar diagnostic: the success path now clears `error` to `None` and records
  actual `output_bitwise_equal`/`lse_bitwise_equal` booleans; a CPU unit test covers
  the update contract. Refreshing the SM89 sidecar's actual booleans requires a GPU
  rerun (the previous run recorded `error: not_run`).
- `slice_gdn_conv_channels` validates state Tensor/dtype/nested-ness before touching
  `state.device`; non-tensor/nested/meta state tests added.
- `proxy_fidelity_sp1` is computed once per step with control failure aggregated
  across all ranks (including persistent ownership failures) instead of overwriting
  per rank; a rank-0-only no-exchange fault-injection test verifies rank 1 does not
  mask it.
- Strict suite manifest: removed the silent `extra` pop and `extra` allowlist entry;
  loader rejection and non-silent runner failure tests added.
- `tensor_comparison.py` returns clean mismatch/`None` metrics/`False` tolerance for
  cross-device inputs instead of raising `RuntimeError` (meta-vs-CPU unit test).
- Nits: P=1 multi-role helper now rejects `group` and `transport` both supplied while
  a lone object stays ignored; removed unused `_validate_split_lists(other_splits)`;
  device index parsing in `transport` and snapshot/record validation requires ASCII
  digits (`isascii() and isdigit()`), with unicode-digit rejection tests.

## Unrun hardware / known gaps

- 2-rank and 4-rank NCCL modules and the supervised zero-shard probe are
  hardware-gated and unrun here. Test code now covers both exchange directions,
  FP32/BF16/FP16, full wrapper forward/backward gradients, subgroups, distinguishable
  per-rank/head/token patterns, per-rank gathered diagnostic records, and
  `num_heads=4` world-2/4 zero-shard probes with nonzero gradient routing; none of
  these has target-GPU evidence yet. The zero-shard probe sidecar remains the release
  gate for any CUDA zero-token claim; `rccl` fails closed (unsupported).
- CUDA QSA strict-reference head-slice check in the exchange module is
  diagnostic-only (sidecar per-rank `ranks` entries with aggregate status and
  `error: null` on completed runs); pass-gated GPU arithmetic invariance and
  production-kernel SP1 equality are owned by WS1/QW4-14..24 or an explicit
  maintainer waiver. The SM89 sidecar has not been re-run after the `error`/boolean
  reporting fix because no GPU was used for this follow-up.
- GDN conv/SiLU/gated-RMSNorm/QK-norm/gates and QSA sparse/indexer paths are
  unexercised dependencies; GDN harness is a pre-conv recurrence proxy and QSA is a
  dense causal stand-in.
- ROCm is unqualified and not claimed; follow-up maps to QW4-51/QW4-34 maintainer.
- Suite manifest `ws2_suite/v1` is a new local format with no existing repo
  consumer; CLI/CI registration remains a maintainer decision.
- Independent review (`/tmp/qw4-work/fix/codex-review-33.md`) P1/P2 findings were
  fixed in follow-up commits with two zero-context review rounds; round 2 found no
  blocking/major issues. Second independent re-review (`/tmp/qw4-work/fix/review2-33.md`)
  found two remaining P1s (GDN ownership oracle false positives; single-rank nested
  tensor bypassing synchronized preflight); both fixed in `c2f61b12`, with
  zero-context review round 1 follow-ups fixed in `c3ff24e0`. Zero-context review
  round 2 over the full fix diff returned **PASS** with no blocking findings (only
  non-blocking nits recorded). Remaining minor follow-ups (not blocking): prepending
  repo root to child `PYTHONPATH` in hardware-gated test subprocesses, strengthening
  the real-wrapper side of the contract test with per-rank-correct fake records,
  timing robustness of the supervisor descendant test (pid-file wait/zombie check),
  fork DeprecationWarning in bounded invalid-input workers, reference-helper nested
  input `RuntimeError` outside the preflight contract, malformed-return tuple
  unpacking in ownership helper checks, layout convenience-property oracle coverage,
  and rank-symmetric nested test parametrization. Hardware NCCL execution evidence
  remains the primary open item before CUDA acceptance.
