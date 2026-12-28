# Comparing Gemma 4 captures

Use the same `run_*_ablation` call for a local replay, a comparison against
your implementation, or two saved captures. Each probe guide lists its fields
and the local checks it supports.

| Goal | Arguments | Read |
| --- | --- | --- |
| Replay the local reference and its probes | Usual positional inputs | `repeat_control`, `arms` |
| Compare one run with the local reference | Also pass `runtime_outputs` with one or more output tensors | `runtime_outputs` |
| Compare two real runs | Pass `control_pairs` with or without local inputs | `control_pairs["C0"]`, `["C1"]` or `["C2"]` |
| Select a subset | `checks=["runtime_outputs"]`, `["repeat_control"]`, probe names or control IDs | Only selected checks run |

Omit `checks` to run all applicable checks, including any supplied captures.
Unknown, duplicate, empty or unavailable selections raise `ValueError`.
An omitted check has no verdict. A local repeat and a batch comparison (C1)
test different properties. Supply a real C1 pair to test batch composition.

## Capture one aligned token

Run both conditions yourself. Capture one token in global logical order on
each side and clone each tensor **when you capture it**, before a buffer is
reused. Matching fields with overlapping byte spans are rejected, including
views at different offsets. Disjoint slices of a shared allocation are fine.
Use separate copies for interleaved views. The caller establishes that the
executions and recorded identities are genuine.

| Control | Pair names | Required metadata |
| --- | --- | --- |
| C0 | `baseline`, `repartitioned` | Same `ownership_id` and distinct `partition_id` strings. Reassemble shards before comparing. |
| C1 | `alone`, `batch` | Integer `batch_size` equal to 1 and greater than 1, respectively. |
| C2 | `prefill`, `decode` | Last row of a multi-query prefill and one decode query at the same position. `query_count` must be greater than 1 and then 1. |

Use the same nonempty `replay_id`, `sample_id` and zero-based `position` in
each pair. Also include `layer_index` for layer-specific probes. IDs are
nonempty strings, except `sample_id` can also be a nonnegative integer.
`replay_id` should identify the same checkpoint, prefix, positions, masks,
logical head or weight ownership, and pre-update state. For gradients, keep
the same loss, upstream gradients and reduction domain. Isolate the sample
before comparing gradients from different batches.

Supply the same nonempty subset of output fields in both records. Match
shapes, dtypes and devices exactly. Local `runtime_outputs` instead uses
the shape of the original local call. Saved pairs are compared independently
of local inputs. No model or inference engine is launched for a saved pair.

## Reading the result

`first_drift` names the first differing **supplied** boundary in computation
order. `mismatches` counts elements with different bit patterns, including
+0 and -0. The runtime and saved comparisons give `bitwise_equal`,
`first_mismatch_index` for each changed field and `signed_zero_only` for
changed floating fields. Local interventions describe possible signatures.
An observed mismatch alone does not identify a unique cause.

Only interpret a comparison for the values you captured. For example, an
identical attention output can conceal different cache positions.
