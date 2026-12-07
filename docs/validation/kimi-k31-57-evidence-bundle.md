# Task 57 — CUDA reproduction handoff

Complete after items 03, 29, 38, 53–55 and the runtime integrations. CUDA only; ROCm is a separate delivery.

Required files: comparison.json (53), strict/consistency.json (54), performance.json (55), native/run.json, strict/run.json, both command.txt and runtime.log files. Include raw token captures, update manifests, checkpoint verification, actual image/engine revisions, raw timing data, GPU inventory, topology and rank traces, dataset fingerprints, evaluation protocol and figures as additional explicit artifacts. Store large raw data in controlled-access storage if necessary; record its digest and durable location. Review logs before sharing: do not publish credentials, private prompts, or checkpoint weights.

Example with the required core files (add --artifact for each raw input, trace, manifest and chart):

    python -m tools.validation.kimi_k31_evidence_bundle --root ./results --manifest ./bundle.json create --revision <40-hex-rlk-commit> --artifact comparison.json --artifact strict/consistency.json --artifact performance.json --artifact native/run.json --artifact strict/run.json --artifact native/command.txt --artifact strict/command.txt --artifact native/runtime.log --artifact strict/runtime.log

    python -m tools.validation.kimi_k31_evidence_bundle --root ./results --manifest ./bundle.json verify

The checker binds run identities and hashes the actual files. Hash integrity alone is not evidence of correct execution. Review actual kernels, raw token captures, nonzero updates and measured results before acceptance. Publish pinned commands, the verified model/LoRA scope, topology, quality, throughput and peak memory. Upstream adapter PRs depend on items 39–42. No measured result or upstream delivery is claimed by this tool.

For single-H100 operator probes, use `create-probe` with the same explicit
artifact and revision flags. The manifest uses a dedicated probe schema and
the same `verify` command. Keep the raw results, command log, and any figures
together so the recorded hashes can be checked.

The [H100 probe manifest](../../reports/kimi-k31-h100/evidence/probe-manifest.json)
covers the sibling PRs' raw inputs, logs and figures at their recorded
repository-relative paths. To verify it, stage those files together
under one root. The [verification log](../../reports/kimi-k31-h100/evidence/verification.txt)
records checks against the actual outputs, a modified trace and a missing trace.
