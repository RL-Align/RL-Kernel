# QW4-03 · VeOmni BF16 text reference

The first run uses the first four released decoder layers (GDN, GDN, GDN, QSA),
the original embedding, final HC mixer and untied LM head. PLE runs on
`layers.1` (config ID 2). The 40-layer run uses the same loader and objective.
This is a single-GPU eager reference. It excludes vision, MTP, distributed
training, optimizer updates and rollout parity.

## Reproduction environment

Use the PR head with the following external sources. The target branch
does not include both trace adapters. Stage them in a disposable directory
so that this validation does not replace code in your checkout. The CLI
checks the four trace source files and the VeOmni modeling file by SHA-256.

| Source | Git revision | Files |
| --- | --- | --- |
| RL-Align/RL-Kernel #1002 | `51d86a3d5a972276ef86ce62df5e2612187ec679` | `rl_engine/models/qwen4/trace_topology.py`, `rl_engine/runtime/provenance/qwen4_trace.py` |
| RL-Align/RL-Kernel #1272 | `85d7b435aaeebbd529d3f5a1a7d98b58a8490d58` | `rl_engine/validation/models/qwen4_veomni_trace.py`, `rl_engine/validation/models/qwen4_ws1_forward_chain.py` |
| ByteDance-Seed/VeOmni #1497 | `3336c403bc86e68927bbc1259571402333e0facb` | `veomni/` |
| verl-project/verl #8825 | `64aef647d08113b2dc3643624ec916dbf025926d` | Compatibility target only. The runner calls VeOmni directly. |

Both adapters use physical PLE layer ID 1 for config ID 2.
Transformers 5.16.1 canonicalizes full attention to qwen_sparse_attention.
The loader restores the released full_attention spelling before construction
so VeOmni prepares shared QSA metadata and QW4-29 sees the checkpoint schedule.

The H100 run used Linux, Python 3.12.3, PyTorch 2.8.0+cu129 and driver
595.112.13. CPU checks used Python 3.11 and PyTorch 2.16.0. Start at the PR root in an isolated
environment with CUDA PyTorch installed. The commands below copy the
committed validation sources and fetch the exact external revisions.

```bash
set -eu
stage=$(mktemp -d)
echo "$stage"
git archive HEAD rl_engine tools/validation/models/qwen4 tests/validation/models/test_qwen4_reference_golden.py tests/models/qwen4/fixtures/config.json | tar -x -C "$stage"
cd "$stage"
rlk=https://raw.githubusercontent.com/RL-Align/RL-Kernel
for f in rl_engine/models/qwen4/trace_topology.py rl_engine/runtime/provenance/qwen4_trace.py; do
  curl -fsSL "$rlk/51d86a3d5a972276ef86ce62df5e2612187ec679/$f" -o "$f"
done
for f in rl_engine/validation/models/qwen4_veomni_trace.py rl_engine/validation/models/qwen4_ws1_forward_chain.py; do
  curl -fsSL "$rlk/85d7b435aaeebbd529d3f5a1a7d98b58a8490d58/$f" -o "$f"
done
curl -fsSL https://codeload.github.com/ByteDance-Seed/VeOmni/tar.gz/3336c403bc86e68927bbc1259571402333e0facb -o veomni.tar.gz
mkdir upstream
tar -xzf veomni.tar.gz --strip-components=1 -C upstream
export PYTHONPATH="$PWD:$PWD/upstream" OMP_NUM_THREADS=6
python -m pip install transformers==5.16.1 tokenizers==0.23.3 huggingface-hub==1.33.0 safetensors==0.8.0 accelerate==1.16.0 numpy tabulate rich psutil einops pytest
python -c 'from tools.validation.models.qwen4.reference_golden import check_sources; check_sources()'
python -m pytest -q -rs tests/validation/models/test_qwen4_reference_golden.py
QW4_03_TEST_DEVICE=cuda python -m pytest -q -rs tests/validation/models/test_qwen4_reference_golden.py -k 'native_replay and 4-11'
```

Expect 16 CPU passes and one synthetic CUDA smoke pass. A skipped replay
means an optional source is missing. Resolve it before running the checkpoint.

## Real checkpoint

Use an existing full snapshot or stage the 33 published safetensors and metadata
on the CUDA host. The file set is 105.84 GiB. The loader verifies the HF file
digests, metadata, index and complete text layout before selecting layers.
Reserve space for the checkpoint, downloads and each retained export.

```bash
python - <<'PYTHON'
from huggingface_hub import snapshot_download
snapshot_download(
    "Qwen/Qwen4-35B-A3B",
    revision="849378c8db0d4537b7c6731738147378729d8920",
    allow_patterns=["model-*.safetensors", "model.safetensors.index.json",
                    "config.json", "tokenizer_config.json"],
    local_dir="./hf",
)
PYTHON
python -m tools.validation.models.qwen4.reference_golden ./hf ./golden-4-11
```

Use a fresh output directory for every attempt. Check the first manifest
and measured peak allocation before adding `--length 33` or `--depth 40`.
Only a completed export has a matching manifest.json. A partial directory
is diagnostic evidence only.

| Depth | HF text subset | Gradient storage budget | Trace records | Parameter gradients | Activation gradients |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 | 46.42 GiB | 9 GiB | 33 | 104 | 21 |
| 40 | 103.41 GiB | 66 GiB | 285 | 941 | 201 |

These estimates exclude runtime padding, allocator overhead, activations and
temporary gradients. On an 80 GB H100, validate a second four-layer run with
`--host-ple` before using that placement at full depth. This keeps the frozen
BF16 table shards (about 38.2 GiB) in host RAM. VeOmni computes n-gram IDs on
CUDA and gathers the addressed rows on CPU. The returned BF16 rows, projections,
convolution and trainable weights stay on CUDA during model computation.
Trace headers identify the placement. Check every trace record, decision and
gradient digest across placements, excluding the placement field from the
header comparison only.

```bash
python -m tools.validation.models.qwen4.reference_golden ./hf ./host-4 --host-ple --sparse-files
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m tools.validation.models.qwen4.reference_golden ./hf ./host-40 --depth 40 --host-ple --sparse-files
```

On Linux filesystems with sparse file support, `--sparse-files` uses
`fallocate --dig-holes` to reclaim zero-filled disk blocks. It preserves
the complete safetensors layout, including every unrouted expert. Use
`du -sh` for physical size. A copy or extraction can expand to the full
logical size. Use a new output directory for each request.

## What to compare

- `request.safetensors` holds int64 IDs, next-token targets, raw BF16 logits,
  FP32 selected log probabilities and FP32 cotangents. The 11-token QW4-31
  request repeats three times for length 33. Truncate the last cotangent once,
  after repetition. The row at T−1 has no target. Positions start at zero.
  There is one unpadded causal sequence, no explicit mask and no cache.
- `forward.json` is the QW4-02 trace produced by QW4-29. The weight digest
  covers the publisher's full file manifest. Compare depth as well as digest.
  `decisions.safetensors` stores ordered int32 dispatch IDs, native routing
  weights and compact QSA token selections. The route hash sorts IDs per row.
  The ordered tensors retain slot order. Short requests exercise causality
  and tails but do not exceed the QSA selection budget.
- Each gradient file holds one named tensor. The PLE boundary is the residual
  after addition, before attention HC. The 128 BF16 PLE tables are frozen,
  with zero padding from 1,250,028 to 1,250,304 rows. Projections train.
  Three indexer weights per QSA have no gradient under discrete selection.
  Every other trainable leaf must produce a finite gradient.
- The profile is BF16_KV_FP4_GDN_FLOAT32. QW4-07 supplies the independent
  post-RoPE PyTorch NVFP4 round trip with identity STE. The QW4-31 live CUDA
  candidate adapter currently requires QW4-21 CUDA. Compare saved evidence
  or call this reference directly for the independent side. Keep the two
  backend labels distinct.
- Two uncached forward traces must agree. Both gradient-enabled passes must
  reproduce the prompt, logits, scores and decisions. The runner compares
  each repeated gradient and the persisted gradient bytes with the first
  digest. Before writing the manifest, it checks the saved trace bytes and
  reloads the request and decision files to verify tensor names, shapes,
  dtypes and contents. The manifest includes hardware, versions and peak memory.
  Agreement measures repeatability. Candidate parity needs a separate run.

## H100 observations

The original captures used QW4-02 `b10f3afe` and QW4-29 `c24de5b8`.
For the 11-token host-PLE traces at both depths, changing only
`records[9].layer_id` from 2 to 1 in memory reproduces the native payload
digests in [QW4-29's H100 results](https://github.com/RL-Align/RL-Kernel/blob/85d7b435aaeebbd529d3f5a1a7d98b58a8490d58/docs/validation/qwen4-ws1-forward-h100.json).
The gradient and memory measurements below come from the original runs.

The three runs used the same real checkpoint, one 11-token sequence and
two complete captures per configuration. The host control changes only
frozen-table placement and output storage. Both placements used CUDA for
the trainable layers. Memory numbers are PyTorch's per-process peaks
including weight loading. They exclude host memory.

| Layers | Frozen tables | Trace records | Gradient tensors | Peak allocated (GiB) | Peak reserved (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| 4 | CUDA | 33 | 125 | 49.18 | 50.17 |
| 4 | CPU | 33 | 125 | 10.93 | 11.92 |
| 40 | CPU | 285 | 1142 | 68.65 | 69.12 |

The four-layer placement control matched on 33 trace records, nine
decision tensors, ten selected log probabilities and all 125 gradients.
The first 31 records matched across depths. The four-layer run then
uses its own final mixer and LM head. This comparison does not cover
the long-context selection budget, packed inputs or training/rollout parity.

For a local check after the three commands above, run the following from
the staging directory. The digests include the tensor bytes, shape and
dtype in separate fields. The headers must agree apart from placement.

```bash
python - <<'PYTHON'
import json
from pathlib import Path

def read(folder):
    root = Path(folder)
    manifest = json.loads((root / "manifest.json").read_bytes())
    trace = json.loads((root / "forward.json").read_bytes())["payload"]
    return manifest, trace

a, x = read("golden-4-11")
b, y = read("host-4")
c, z = read("host-40")
assert x["header"].pop("ple_placement") == "cuda"
assert y["header"].pop("ple_placement") == "cpu"
assert x == y
for key in ("gradients", "decisions", "input_ids", "cotangents", "selected_logp"):
    assert a[key] == b[key], key
assert len(x["records"]) == 33 and len(z["records"]) == 285
assert y["records"][:-2] == z["records"][:31]
assert len(a["gradients"]) == 125 and len(c["gradients"]) == 1142
PYTHON
```

The following SHA-256 values identify the observed gradient inventories
for the pinned environment. Compute each with
`hashlib.sha256(json.dumps(manifest["gradients"], sort_keys=True).encode()).hexdigest()`.
They provide a compact check on repeat runs with the same inputs and stack.
Cross-device equality remains untested.

- 4 layers · `102dbb90959baebeeee2817e4f926032d2311c6a9defbe434196f8fee47f9853`
- 40 layers · `a64621660a6dc431ce8d259dcb83d2f85e82bc9ba08544bfe582cd46b237f264`
