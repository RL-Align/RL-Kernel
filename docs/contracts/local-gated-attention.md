# Local gated attention arithmetic

The F3 operator uses the [F4 arithmetic](global-gated-attention.md) on Q and K
that already carry the local F2 rotary embedding. All positions are relative to
the start of each logical sequence. The visibility predicate for query i and
key j is `0 <= i - j < 2048`. The current query counts toward the window.
The first query that cannot see key zero has index 2048.

Apply this predicate before every row maximum and exponential, and during the
reconstruction of probabilities in the delta, dQ and dK/dV passes. An excluded
entry contributes zero, even when a whole tile is excluded. The dK/dV partition
is defined on the complete sequence. Pruning its empty intersections must not
renumber partials. The gate and its backward use the same saved BF16 attention
output as F4. Apply the F4 accuracy gates to the FP64 masked reference.

## Cache and eviction

A query chunk of length a ending at exclusive position E covers [E-a,E). It
needs indices [max(0,E-a-2047),E). The cache may evict any older value. Merge
chunks remain aligned to multiples of 512 from logical position zero, even
after a wrap. For the paged interface, start the block table at a multiple of
512 at or before the first required key.

Pass the absolute post-append E in `seq_lens` and the absolute first position O
of each table row in `kv_origin` (default zero). For each row, require
`0 <= a <= E <= 131072`, `O >= 0`, `O % 512 == 0` and
`O <= max(E - a - 2047, 0)`. The wrapper uses E - O for page validation and
dispatch. With E = 2560 and O = 512 a single query is legal, but two queries
still need key 511. Moving E to 2561 makes both queries legal. A page ID
cannot identify the absolute position of its contents. Callers must report
evictions accurately to preserve the FP32 merge order.

The ring has C = 16 ceil((2047 + max_append)/16) rows per tensor. Row i is
written to i modulo C. The required interval has at most C distinct rows, so a
staged write cannot overwrite live history. The table may name a physical page
twice for an old, masked prefix and a new suffix. All accessed pages must be
allocated, with finite contents, including masked lanes. The helper initializes
both buffers to zero. Use a single stream per cache or synchronize externally.
The cache does not support rollback, sharing or speculative appends.

## Split decode with a full page table

For nonempty KV length L, the first visible chunk index is
`floor(max(L - 2048, 0) / 512)`. The last is `ceil(L / 512) - 1`. Keep the
absolute chunk positions for loading keys and for masking. Only the FP32
scratch indices start at zero. A single-token query can touch at most five
chunks, so neither split scratch nor the number of split partials per head
grows beyond that point. Page validation still checks all supplied live pages.
The ascending merge skips rows with no new query.

## Backward workspace

For one sequence, process at most 16384 key rows per launch. Each key still
has all eight query partitions and four head groups. Store the two FP32
partial tensors at offsets relative to the first key in the current launch.
Only the combine step advances the destination. Stream order ensures that
the previous combine finishes before the workspace is reused. These two
buffers use at most 1 GiB combined. Packed batches retain their full layout.
