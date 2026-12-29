# Muse Glimmer on a VIME Megatron actor

This provider binds the packed text path of the native Megatron Bridge
`MuseGlimmerModel` to the strict training operators tracked in
[Muse Glimmer #501](https://github.com/RL-Align/RL-Kernel/issues/501).
It is scoped to BF16 actor training with one pipeline stage, CP1, TP1/2/4/8,
unit temperature and optional metric-only entropy. Sequence parallelism,
vision inputs, LoRA, speculative decoding, top-p replay and entropy gradients
are outside this path.

## Dependencies and model arguments

Use the `test-museglimmer` branch with the corresponding operator work
integrated. The binding needs the Q/K norm and shared RoPE tables
[#589](https://github.com/RL-Align/RL-Kernel/pull/589), canonical projections
[#865](https://github.com/RL-Align/RL-Kernel/pull/865), attention and KV
replication [#1252](https://github.com/RL-Align/RL-Kernel/pull/1252), and
vocabulary-parallel softcap [#1199](https://github.com/RL-Align/RL-Kernel/pull/1199).
Build the SM90 extension after combining the sources. The output head uses
the projection-returning forward and VJP in #1199 at `59dc5f9`. Recheck
these internal interfaces when rebasing.

Use [VIME b9ecdf5](https://github.com/RL-Align/vime/tree/b9ecdf5d6b359e9421aabc9a90ffb6bb666f6716)
and a Bridge build containing the native Muse Glimmer builder
([source](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/a89b593/src/megatron/bridge/models/muse_glimmer)).
Check that the installed Transformers version supports the Muse config.
The default VIME image may predate the builder. Use a matching Megatron Core
and Transformer Engine installation. Install RL-Kernel on every actor worker.

Run from the RL-Kernel checkout with `VIME_ROOT` set to a clean VIME checkout.
The companion patch selects the split HF loader for this actor after DDP
construction. It leaves the optimizer refresh in VIME.

```bash
patch="$PWD/rl_engine/integrations/orchestrators/vime/patches/muse_glimmer.patch"
git -C "$VIME_ROOT" apply --check "$patch"
git -C "$VIME_ROOT" apply "$patch"
export RL_KERNEL_STRICT_CANONICAL_TP=8 RL_KERNEL_MUSE_BACKEND=cuda
source configs/integrations/orchestrators/vime/muse_glimmer/model.sh
```

Pass `"${MODEL_ARGS[@]}"` to the VIME launcher alongside the training arguments.
Use the same local snapshot of `meta-models/Muse-Glimmer-30B` at
`a4e59da52a7bc87ae7251dd5545c0dd437c44b68` for `--hf-checkpoint` and `--load`.
Do not override either provider, the strict mode or the padded vocabulary.
This loader expects the original HF shards and checks their SHA-256 digests.
Native distributed checkpoint resume and rollout weight export require separate integration.

## What enters the loss

The builder creates the original model and freezes the vision modules.
Before optimizer construction the binding replaces `linear_qkv` with separate
Q, K, V and gate parameters and `linear_fc1` with gate and up parameters.
In a fused Bridge weight, each complete group contains 16 query heads,
16 gate heads, one key and one value, in that order. The HF loader copies
627 logical tensors directly from the HF files, including
the unmodified final norm weight. At TP4/8 each KV head is replicated within
its contiguous group of query ranks. The attention VJP combines its gradients.
The first rank of each group contributes that head's K and V gradients to
the Megatron clipping norm. Other copies carry Megatron's `shared` marker.
Every copy receives the same clipping factor and optimizer update.
The canonical reduction tree always has eight leaves.

Packed THD boundaries reset positions and shifted targets. Each local layer
uses the shared RoPE table and a 2048-token causal window. Every fourth layer
uses global attention without RoPE. The head produces local logits, selected
log probabilities and LSE from one projection. The 704 padding rows are
excluded from the normalizer and receive zero gradient. VIME checks the
captured partition and shifted targets before using those scores. The
provider returns the workload identity, backend, actual TP, KV layout,
RoPE digest and checkpoint revision. The revision identifies the source
weights, not the state after optimizer updates.

## Packed batch capacity

The FFN input gradient reduces two BF16 lanes of width 6656. All ranks
agree on the total row count before growing the TP collective. This count
includes VIME padding and every sample in the packed stream. For example,
two 2048-token sequences need 104 MiB of reduction capacity per rank.
The binding also updates the KV layout. Older graphs retain the collective
used in their forward pass.

## Reproduce one training step

The opt-in test needs the dependencies above and room for weights, gradients
and temporary buffers. Start with a single node and four SM90 GPUs.

```bash
export MUSE_HF_CHECKPOINT=/path/to/pinned/snapshot
torchrun --standalone --nproc-per-node=4 -m pytest -q -s \
  tests/integrations/orchestrators/vime/test_muse_glimmer_training.py
```

The test loads the HF weights once and runs the actor on token IDs 1 through
96 and 1 through 256. Every rank checks exact equality of its local logits
and the captured log probabilities for the first 95 predictions. The last
row of the shorter input has no next token. The packed SFT step rejects
native scoring, checks every text gradient, compares valid rows after
repacking and runs an SGD update. It does not launch Ray or a rollout worker.

## Interpreting the training results

On two H20 GPUs with BF16 weights and TP2, extending the input above left
the strict prefix unchanged. On the same weights, the native Bridge score
for token 90 changed from -15.0263 to -13.5909. The strict score stayed at
-15.5972. This accounts for the largest absolute difference (2.0062) in
the 256-token comparison. Recomputing the strict scores from their own
logits in FP64 over the real vocabulary gave a maximum error of 0.000031.
That check covers scoring only.

The following timings use the same 256 tokens and 255 SFT targets. Each
entry is the median of three synchronized runs after two warmups, taking
the slower rank per run. The native path masks the 704 padded logits.
Totals exclude checkpoint loading, gradient clearing and optimizer updates.

| Path | Forward including loss (ms) | Backward (ms) | Total (ms) |
| --- | ---: | ---: | ---: |
| Native Bridge | 104.93 | 126.32 | 231.15 |
| Strict CUDA | 4413.66 | 8986.21 | 13399.72 |

The fixed-tree CUDA GEMM uses a generic kernel for TP2 reduction widths
2048 and 9984. In a separate backward profile, the FFN gate and up
projections together took 77% of the time. These measurements cover this
specific training configuration.

## Comparing training and rollout

To check train versus rollout, transfer the same logical weights, verify
their sync digest and independently rescore identical token IDs with matching
positions and sampling settings. Align response predictions by sample and
within-sample offset, dropping padding and last-token placeholders. Compare
FP32 bit patterns and record the first divergent row and both execution
identities. Training-only replay cannot establish this cross-engine property.
