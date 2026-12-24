# Wan `attention_fa4` implementation report (RFC #1352 row 12)

| Item | Value |
| --- | --- |
| Branch | `feat/rfc1352-row12-attention-fa4` |
| Base | `origin/test-wan` @ `dcfea9a2` |
| Implementation baseline commit | `64d3e810` |
| Code review records commit | `3ff3f55f` |
| Latest commit | see `git rev-parse HEAD` (this report commit) |
| Scope | Local implementation/tests/benchmark/docs only; no push, PR, or GitHub comments |
| Hardware executed | CPU-only container (no GPU, `nvidia-smi`, CUDA, or FA4 CuTe package) |

## Changed files

New:
- `rl_engine/backends/cuda/model_specific/__init__.py`
- `rl_engine/backends/cuda/model_specific/wan/__init__.py`
- `rl_engine/backends/cuda/model_specific/wan/fa4_attention.py`
- `rl_engine/validation/operators/wan_attention_fa4.py`
- `tests/ops/attention/test_wan_attention_fa4.py`
- `tests/validation/operators/test_wan_attention_fa4_reference.py`
- `benchmarks/operators/attention/benchmark_wan_attention_fa4.py`
- `docs/operators/wan-attention-fa4.md`
- `docs/architecture/wan-attention-fa4-design.md`
- `docs/architecture/wan-attention-fa4-onepager.md`
- `docs/architecture/wan-attention-fa4-review-log.md`
- `reports/experiments/wan-attention-fa4/reviews/round-01..03.md`
- `reports/experiments/wan-attention-fa4/code-reviews/round-01.md`
- `reports/experiments/wan-attention-fa4/code-reviews/SUMMARY.md`
- `reports/experiments/wan-attention-fa4/README.md`
- `reports/experiments/wan-attention-fa4/implementation-report.md`

Modified:
- `rl_engine/backends/cuda/attention/flash_attn.py` (minimal `_validate_strict_controls()` guard before dense and paged launches)
- `tests/backends/cuda/test_flashinfer_pr7_attention.py` (core guard negative tests)
- `docs/operators/README.md` and `docs/.nav.yml` (new operator page link/nav)

## Implementation summary

- `WanAttentionFA4`: BSHD BF16 non-causal MHA wrapper over `StrictFlashAttention4Core`, fixed
  `scale = 1/sqrt(128)`, `H ∈ {12, 24}`, `D = 128`, `causal=False`, `pack_gqa=False`,
  `num_splits=1`, `deterministic_backward=True`, `return_lse=True`. Immediate core construction at
  class init; lazy module-level `attention` / `forward_with_lse` / `readback`.
- Fail-closed guards: rejects Split-KV `fixed`/`auto`, non-`True` `deterministic`, bad inputs/GQA/mask
  keywords, non-`StrictFlashAttention4Core` injection, post-construction/missing core control
  mutations, and malformed/missing result provenance fields (strict int/bool type checks) before
  returning output. No fallback path; missing FA4 propagates `StrictFlashAttentionUnavailable`.
- Shared core guard `_validate_strict_controls()` re-checks core identity/schedule,
  `num_splits`, `deterministic_backward`, disabled Split-KV, `fallback`, and `reference_only`
  before dense and paged launches.
- Shared qualification helper: per-shape deterministic FP32->RMS-calibrated->BF16 input generation,
  query-chunked FP32 reference (`chunk_size=256`, manual chunked backward, FP32 dK/dV accumulation),
  WS1 tolerance comparison via `resolve_tolerance`, raw-bit (`uint8` view) comparison helpers,
  `NativeAttentionOp` parity harness, and degenerate `Sq=Skv=1` (`dQ/dK == 0`) handling.
- Tests: CPU contract/negative/fake-FA4/provenance/chunked-reference tests (run here); GPU
  accuracy matrix (self 12/24 heads, tile boundaries + 2640/9360 fixtures; cross 512/1024 text
  tokens), exact repeats, alone-vs-batch (including shuffled and shared text values), shared-KV
  leaf semantics, non-contiguous, LSE/call bits, real readback, and mixed-device rejection
  (skipped on CPU).
- Benchmark `--qualify`: environment/version collection (device, driver, torch, CUDA, Python, FA4
  source/version, git, WS1 contract hash), chunked-reference parity, six 32,760 shapes with
  accuracy + forward/backward exact repeats (same and new wrapper) + alone-vs-batch + alternating
  3-round 5-warmup/20-timed timing and independently reset peak memory; JSON includes
  `accuracy_pass`, `repeat_equal`, `batch_equal`, `fwd_ms`, `fwd_bwd_ms`, peak
  allocated/reserved/baseline, chunk size, and reference peak memory; nonzero exit on failure.
- Design adjustment: `Sq=Skv=1` self-attention has a one-element softmax so `dQ/dK` are
  mathematically zero and cannot be RMS-scaled to 1; design §4.4.1 records this degeneracy and the
  tests assert zero for that shape. Cross-attention shapes with `Sq == Skv` remain allowed per
  design.

## CPU verification commands and results

```bash
python3 -m pytest tests/validation/operators/test_wan_attention_fa4_reference.py \
  tests/ops/attention/test_wan_attention_fa4.py \
  tests/backends/cuda/test_flashinfer_pr7_attention.py -q
# 262 passed, 123 skipped (skips are CUDA/FA4-gated GPU tests)

python3 -m pytest tests/ops/attention \
  --ignore=tests/ops/attention/test_triton_batch_invariant_attention.py \
  tests/validation/operators tests/contracts/operators \
  tests/backends/cuda/test_flashinfer_pr7_attention.py -q
# 741 passed, 976 skipped

python3 -m pytest tests/contracts/operators/test_attention_contract.py \
  tests/ops/attention/test_attention_correctness.py -q
# 51 passed, 127 skipped

python3 benchmarks/operators/attention/benchmark_wan_attention_fa4.py --qualify --json
# exit 1 + valid JSON: status=failed, errors=["CUDA is unavailable; ..."] (fail-closed precheck)

ruff check --output-format concise <changed files>
# new/changed files clean; remaining pre-existing flash_attn.py:46 B009 on unrelated baseline line
```

Notes: `tests/ops/attention/test_triton_batch_invariant_attention.py` cannot be collected in this
container because `triton` is not installed (baseline environment limitation); `mkdocs` is also not
installed, so `mkdocs build --strict` was not run.

## Zero-context code review loop

- Reviewer: independent zero-context Orca worker, `claude` + `--model deepseek,deepseek-flash
  --effort max`, task `task_92ad36059156` / dispatch `ctx_c15792be3568`.
- Input: task requirements + design docs + commit diff/files only.
- **Round 1: 通过 (pass), 0 blocking, 8 non-blocking suggestions.** Per task instruction the loop
  stopped immediately after the pass; the non-blocking suggestions are recorded in
  `reports/experiments/wan-attention-fa4/code-reviews/round-01.md` and `SUMMARY.md`, not applied.
- Raw output captured from the worker session transcript; the helper ended its turn without
  sending `worker_done` (Orca idle escalation), and was settled with `worker-stop`.

## Unresolved blockers / risks

- No known code-review blocking issues.
- No H20/CUDA/FA4 evidence has been produced or claimed: accuracy, exact repeats, alone-vs-batch,
  and 32,760 timing/peak memory remain to be run on the target H20 with the installed FA4 CuTe
  package. Bitwise claims are valid only for the recorded GPU/driver/PyTorch/CUDA/FA4 version and
  shapes.
- Residual design risks from the design doc remain (FA4 package compatibility, runtime provenance
  values on the installed FA4 version, 32,760 memory/time, batch invariance on H20, chunked
  reference acceptance); any failing qualification must be reported without fallback or threshold
  relaxation.
- Non-blocking review suggestions (e.g., JSON evidence on early failure, stricter split-KV
  nested-field value checks, `Sq=Skv=1` candidate-zero assertion, peaked-logit supplementary test)
  are intentionally left recorded as follow-ups.

## GPU acceptance commands (H20 96GB / SM90, after obtaining FA4 CuTe package)

```bash
nvidia-smi -L
python3 - <<'PY'
import torch
from rl_engine.backends.cuda.attention.flash_attn import StrictFlashAttention4Core
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
print(torch.cuda.get_device_capability(0), torch.cuda.device_count())
c = StrictFlashAttention4Core()
print(c.core_id, c.strict_schedule, c.backend_id, c.api_source, c.package_version)
print(c.num_splits, c.deterministic_backward, c.split_kv.to_dict())
PY

python3 -m pytest tests/ops/attention/test_wan_attention_fa4.py -q
python3 -m pytest tests/validation/operators/test_wan_attention_fa4_reference.py -q
python3 -m pytest tests/backends/cuda/test_flashinfer_pr7_attention.py -q
python3 -m pytest tests/contracts/operators/test_attention_contract.py -q

python3 benchmarks/operators/attention/benchmark_wan_attention_fa4.py --qualify --json \
  --output artifacts/wan-attention-fa4/h20-results.json
```

Optional further regression on GPU host: `python3 -m pytest
tests/ops/attention/test_deterministic_attention_cuda.py -q`; docs build:
`mkdocs build --strict -f mkdocs.yaml`.
