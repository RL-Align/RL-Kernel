# Pilot-a seed-3 consistency rows (task 18)

The first 10 rows (updates 1-10) of the H100 pilot-a seed-3 runs' `launch/stats.jsonl`, reduced to
the `compute_logp/consistency/*` stats; the row fields (`global_step`, `index`, `wall_time`, ...)
are unchanged. Source: fork branch `handoff/h100-rfc872-t18-pilot-a-results-20261203` at
f5d5874c0, `h100-handoff/rfc872-t18-pilot-a-20261203-results-seed3/`:

- `pilot_a-B1-s3`: B1 strict, `runs/pilot_a-B1-s3/` (zero same-version mismatches);
- `pilot_a-B0-s3`: B0 native fused, `b0/runs/pilot_a-B0-s3/` (observed mismatches from update 1).

They carry every counter the strict gate needs, in the current stats format; the round-1
fixtures predate the non-finite, mixed-sequence and maximum |delta logp| counters.
