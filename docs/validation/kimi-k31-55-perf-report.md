# Task 55 — performance and memory

The B200 measurements of the RL loop are described in
[kimi-k31-55-miles-b200.md](kimi-k31-55-miles-b200.md). This page covers the single-H100 probe.

The single-H100 selected-token projection probe measures forward operation
latency with CUDA events, including work queued by each public operator
call. It runs eight warmup calls and records 30 synchronized per-call samples per
configuration; only the 30 timed calls enter the median. Throughput is
rows divided by median latency. Memory includes live inputs and uses
absolute peak PyTorch allocated and reserved bytes after clearing unused
cache and resetting allocator peak statistics. It excludes allocations
outside that allocator. These are operator measurements, not end-to-end timing.

The results are in `reports/kimi-k31-h100/performance/`: `raw-table.md` has the
median latency and the memory of every configuration.
