# Task 55 — performance and memory

Collect timing from the real native and strict RL loops (task 53). Use wall time with device and rank synchronization at step boundaries, and record per-phase elapsed time without assuming phases are disjoint. Collect HBM peaks on every rank and host peak RSS/cgroup memory per node with the same measurement method in both arms; record the allocator/API used. Per-step JSONL schema kimi-k31.perf-step.v1: run_id, contiguous zero-based step, clock="synchronized_wall", step_s, rollout_s, train_s, logprob_s, sync_s, generated_tokens, optimized_tokens, peak_hbm_bytes_by_rank, peak_host_bytes_by_node. Token counts must represent global unique tokens, not replicated TP ranks. Arrays must follow the recorded rank/node order. Provide raw traces, actual allocation and method to reviewers.

    python -m tools.validation.kimi_k31_perf_report --conditions comparison.json --native native/perf.jsonl --strict strict/perf.jsonl --warmup 1 --out performance.json --chart comparison.png

The optional chart requires matplotlib. It uses only input measurements, with matched conditions from task 53, no fabricated points. Report weighted throughput (sum tokens / sum step time), median step/phase latency, maximum per-rank and per-node peaks and measured-window GPU-hours. The latter excludes provisioning, warmup and idle costs; it is not the cloud invoice. Do not equate a single-operator roofline result with complete RL step efficiency. Kernel-level profiling traces and optimization follow-ups are separate. This PR supplies analysis/plotting code; actual instrumented runtime and GPU results are pending.

The single-H100 selected-token projection probe measures forward operation
latency with CUDA events, including work queued by each public operator
call. It runs eight warmup calls and records 30 synchronized per-call samples per
configuration; only the 30 timed calls enter the median. Throughput is
rows divided by median latency. Memory includes live inputs and uses
absolute peak PyTorch allocated and reserved bytes after clearing unused
cache and resetting allocator peak statistics. It excludes allocations
outside that allocator. The figure labels these as operator measurements.

    python -m tools.validation.kimi_k31_h100_perf /tmp/h100-new.json /tmp/h100-new.png

The results are in `reports/kimi-k31-h100/performance/`: `raw-table.md` has the
median latency and the memory of every configuration, and `h100.png` shows
latency, throughput, speedup and memory.
