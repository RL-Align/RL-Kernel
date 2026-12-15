# DeepSeek-V4.1-Flash-1214 Multi-Shard Vision Loader Audit (#1125 Task 02)

## Vision Tensor Inventory & 1017 -> 1214 Relocation

| metric | `1017` (`08c8657f`) | `1214` (`8108c1f4`) |
|---|---|---|
| Total vision + aligner + delimiter tensors | 266 | 266 |
| `vision.blocks.{0..31}.*` count / BF16 size | 256 (822.5 MB) | 256 (822.5 MB) |
| Total vision BF16 payload | 970.5 MB | 970.5 MB |
| Shards touched by vision loader | 2 (`00001..00002`) | 34 (`00001..00034`) |
| `vision.blocks.{0..31}.*` shard placement | All in `model-00001` | 1 block/shard in `model-00003..00034` |

## Per-Shard Unmap Lifecycle Verification (34-Shard Synthetic 1214 Layout)

| mode | shards touched | tensors loaded | peak open shards | open after load | bitwise |
|---|---|---|---|---|---|
| `unmap_per_shard=True` (default) | 34 | 266 | 1 | 0 | True |
| `unmap_per_shard=False` | 34 | 266 | 34 | 34 | True |
