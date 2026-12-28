# Task 53 — matched CUDA experiment

C0: pinned native Miles W4A16 LoRA (task 03). C1: same image, workload, score-centering loss, seeds, model, engines and 32 H200 topology, with RL-Kernel Strict bound on the actual trainer and rollout paths. Preserve sampling settings and R3 behavior in both arms. Independent same-policy scoring is an observation in both arms, not a change to the optimization objective. Do not force generated token sequences to match after the policies diverge.

Task 29 (full text chain), task 38 (full distributed closeout), and tasks 39–42 (runtime adapters) must be available before starting C1. A strict mode environment variable alone is not a working adapter. This PR does not launch C1 or claim those hooks are merged.

Export separate JSON manifests from the resolved runtime configuration and raw logs, schema kimi-k31.comparison-run.v1. Required root fields: run_id, arm (native/strict), state (observed), rlk_revision (full SHA), match, provenance. See validate_run and the CPU test fixture for the exact format. Populate match with actual engine/image/dataset identities, topology, workload, sampling, precision, seed, steps and algorithm. Workload and sampling dictionaries must contain all effective settings (prompt/sample counts, response cap, LoRA parameters, reward, filters, seed, temperature/top-p etc.), not only overrides. A manifest is operator-recorded evidence; the guard does not attest that a declaration is true. Store resolved worker logs separately. Strict provenance includes actual mode, zero fallback count, actual train/rollout backend IDs and independent_logp. Verify these against the runtime trace.

    python -m tools.validation.kimi_k31_comparison --native native/run.json --strict strict/run.json --out comparison.json

Pass means the reported conditions match, not zero mismatch or a speedup. Use task 54 for numerical/update evidence and task 55 for timing. Start with a short matched pilot, then 10/100 steps if both paths fit. The 32 H200 cell is the initial scope; additional layouts are separate comparison cells, not silently mixed.

## Real hardware and baseline identity

The `gpu` field is the **H200 recipe name**, not a hardware assertion. Record
`topology.gpu_actual` as H200 or B200 and `topology.gpu_nodes` as four entries
of `node_id` and eight observed `devices` (`uuid` and `name`) per node.
Both arms must use exactly the same identities, not just matching device families.

The released Miles image used by #1111 reports Miles
`921999cc037adad1eb8f7d10216e7aa8ae52e95b`; the earlier #4667
recipe revision `e48b55133a96758c4c3de47a21c4aa14882faa47` is an
explicit alternative, never silently substituted. Both arms must resolve to
the same Miles source commit. Adapter bindings belong to RL-Kernel and must
not patch Miles source; if a patched Miles source is required, record it as a
different comparison cell rather than hiding a changed revision.

The single-H100 projection probe is an independent numerical smoke test,
not a Miles native-vs-strict performance or train/rollout parity result.

Export both native/run.json and strict/run.json with `gpu_nodes` sorted by
`node_id` and each node's `devices` sorted by `uuid`. The comparison
rejects an unsorted manifest instead of silently changing its contents:
merged #995 checks raw run[`match`] against comparison.json[`match`], so
all three must remain exactly equal. Extra node or device metadata is
preserved and compared, not discarded during canonicalization.

Node and device identities must be stable and unique across the two runs.
The raw inventory may be kept private, or GPU UUIDs may be consistently
pseudonymized **before** writing both manifests. A blanket replacement
of every UUID with `<gpu-uuid>`, as in #1111's public redacted collection,
is **not sufficient** for a 32-device identity check. Only share safe
identifiers and the resulting comparison verdict.
