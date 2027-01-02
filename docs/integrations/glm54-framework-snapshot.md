# GLM-5.4 framework snapshot

[Row 02 of RFC #1388](https://github.com/RL-Align/RL-Kernel/issues/1388) checks which
Miles recipe, model code and framework interfaces can be reproduced before reserving
a training cluster. The CLI writes one JSON section per check. A failed check keeps
the other results and makes the process exit with status 1. Omitted inputs leave
their sections out. Review `environment.result.modules` for mismatched or unknown
commits even if all requested probes ran successfully.

## Which code is in the image?

The observed `radixark/miles:glm-5.4` index is
`sha256:240e81d9ff9f3f2389f3ff8636b00e76d7e402c5563f1324b1a4bc14e5ca9e99`.
Its Linux amd64 manifest is
`sha256:aeab9ff9ce00a1dcebb5f767c69eb1bf8ba8d6f6290abc60c3cde8c3f51348cd`.
The final four layers contain these Git references.

| Image checkout | HEAD | Commit |
| --- | --- | --- |
| `/root/miles` | `glm-5.4` | [a0fd881a736c5ee275cf72ba1e3a1c54997fd308](https://github.com/radixark/miles/tree/a0fd881a736c5ee275cf72ba1e3a1c54997fd308) |
| `/root/Megatron-LM` | detached | [42fd63693b7d9012c0d0bb80f5ec85553f6f2ead](https://github.com/radixark/Megatron-LM/tree/42fd63693b7d9012c0d0bb80f5ec85553f6f2ead) |
| `/sgl-workspace/sglang` | detached | [9f36269954fef60ae53dccdc50d7008461ac9096](https://github.com/sgl-project/sglang/tree/9f36269954fef60ae53dccdc50d7008461ac9096) |

The [Dockerfile](https://github.com/radixark/miles/blob/a0fd881a736c5ee275cf72ba1e3a1c54997fd308/docker/Dockerfile.glm-5.4)
uses a moving Miles branch. The RFC revision `96842d30` and the inspected
[Miles #5634](https://github.com/radixark/miles/pull/5634) revision `2d308b01`
both differ from the image HEAD. All three matched byte for byte on ten files
checked separately — the Dockerfile, `scripts/run_glm_loop_754b_lora.py`, the two
`scripts/models/glm5.4-754B*.py` BF16 recipes and the six Python files under
`miles_plugins/models/glm_loop/`. Other files may differ.

## Reproduce the image check

Run from the RL-Kernel root with PyTorch installed. This example retrieves the pinned descriptors and
approximately 493 MB of compressed layers from Docker Hub. Keep the original
bytes. Reformatting the JSON changes its digest. The checker verifies all six
digests before reading Git refs and never extracts or starts the image.

```bash
work=$(mktemp -d)
python - "$work" <<'PY'
import hashlib
import json
import shutil
import sys
from pathlib import Path
from urllib.request import Request, urlopen
from rl_engine.validation.models.glm54_framework_snapshot import INDEX, AMD64

directory = Path(sys.argv[1])
auth = "https://auth.docker.io/token?service=registry.docker.io&scope=repository:radixark/miles:pull"
with urlopen(auth, timeout=60) as response:
    token = json.load(response)["token"]

def fetch(kind, digest, filename):
    url = f"https://registry-1.docker.io/v2/radixark/miles/{kind}/{digest}"
    request = Request(url, headers={"Accept": "application/vnd.oci.image.index.v1+json, "
                                    "application/vnd.oci.image.manifest.v1+json"})
    request.add_unredirected_header("Authorization", "Bearer " + token)
    path = directory / filename
    with urlopen(request, timeout=120) as response, path.open("wb") as stream:
        shutil.copyfileobj(response, stream)
    return path

fetch("manifests", INDEX, "index.json")
manifest = fetch("manifests", AMD64, "amd64.json").read_bytes()
if "sha256:" + hashlib.sha256(manifest).hexdigest() != AMD64:
    raise ValueError("unexpected manifest")
layers = json.loads(manifest)["layers"]
for i in range(121, 125):
    fetch("blobs", layers[i]["digest"], f"{i}.tar.gz")
PY

python tools/validation/models/glm54_framework_snapshot.py \
    --image-dir "$work" --output "$work/image.json"
```

## Check the installed frameworks

Use a Python environment with the three checkouts above and their dependencies,
including Transformer Engine and Mooncake. Point `MILES`, `MEGATRON` and `SGLANG`
at their checkout roots, and `VERL` at a local
[verl checkout](https://github.com/verl-project/verl/tree/5444681aca8382dab4839aa9dfced1d44dcd6893).
The verl scan can also run alone. Some native libraries require a CUDA driver
even with devices hidden. Use the full BF16 `config.json` with SHA-256
`ba027299a802475dab5c850239736383e191098fe92ab003166aa18e67ea8ff0`.

```bash
work=$(mktemp -d)
curl -fsSL -o "$work/config.json" \
    https://huggingface.co/zai-org/GLM-5.4-BF16/resolve/a546af7b525aac32187222e5fcff6a67ed960a08/config.json
export PYTHONPATH="$MILES:$MEGATRON:$SGLANG/python:$PWD:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1
unset WANDB_API_KEY
python tools/validation/models/glm54_framework_snapshot.py \
    --config "$work/config.json" --verl-root "$VERL" --output "$work/runtime.json"
```

Add `--image-dir` to collect both sets of results in one report. The environment
section records the loaded modules' file paths, Git commits where available, and
distribution versions separately. Paths and exception messages may contain local
details. Review the JSON before sharing it.

## What the probes established

The launcher probe supplies `hardware="H200"` and intercepts `execute_train` once
per BF16 recipe. It combines the model arguments with the train arguments.
The two GPUs in the first row size **one rollout engine**. The colocated actor
still requests eight GPUs.

| Recipe | Physical layers / slots | Experts | Actor nodes × GPUs | Actor EP | GPUs per engine / attention DP / EP | KV dtype flag | Mooncake segment |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Reduced | 15 / 19 | 16 | 1 × 8 | 8 | 2 / 2 / 2 | omitted | 16 GB |
| Full | 78 / 106 | 256 | 4 × 8 | 32 | 32 / 32 / 32 | bfloat16 | 32 GB |

Both request TP 2, sequence parallelism, PP 1, CP 4 with all-gather, the raw
Megatron GLM spec, matching reference and HF checkpoint paths, LoRA rank 16
and alpha 32, GRPO, DeepScaler rewards, temperature 1 and rollout routing replay.
SGLang flags select FlashInfer DSA top-k, Triton LoRA and consistent hashing.
The report includes the target modules, prompt path and TCP output-store settings.
These are launcher arguments. Worker and server settings still need a live run.

| Component | Observed with the pinned sources | Remaining check |
| --- | --- | --- |
| Miles and Megatron | The native validator accepted the full layout and rejected PP 2, CP without all-gather, FP8, FP4, 78 slots and an extra dense slot. With PP rank fixed at zero, `get_glm_loop_spec` produced 78 `GlmLoopTransformerLayer` specs with `GlmLoopDSASelfAttention` and 28 `GlmLoopAliasLayer` specs at slots 54–81. All share one loop region and the parameter transpose cache is disabled. | Initialize the real provider and process groups, load weights and run a training step. The reduced model was checked at the launcher only. |
| SGLang | `get_lora_layer_slots` on a layout-only object covered all 106 slots exactly once. Layer 26 owns slots 26 and 54. Layer 54 owns slot 82. The probe resolved `rebind_shared_parameters`, `_forward_by_chunk` and `compute_logprobs`. | Check rebinding and scoring in a running engine, including after a weight refresh. |
| Mooncake | The CLI runs Miles' availability check and resolves `MooncakeBundleTransfer`. Separately, two local clients exchanged a synthetic 2 × 8 int32 route via a loopback TCP master, released the read and removed the reference. A later read failed. | Verify the production segment sizes, distributed transport and replay of real rollout data. |
| verl | At `5444681aca8382dab4839aa9dfced1d44dcd6893` neither `glm[_-]?loop` nor `glm[-_]?5[.-]?4` matched any of 338 Python files in a case-insensitive scan under `verl/`. | Runtime support remains unknown. Training, update and vLLM refresh require independent tests. |

All three imported Git revisions matched the image refs in a separate host
environment with Python 3.12.16, PyTorch 2.14.0+cu130 and Mooncake 0.3.14.
The image's Transformer Engine 2.17.0+miles required a newer glibc than the host.
The spec check used a locally built 2.16.1. The entire image, Ray, SGLang server,
model weights and GRPO were outside this run.

## Regression checks

Run the offline fixtures from RL-Kernel without any model or registry downloads.

```bash
python -m pytest -q tests/validation/models/test_glm54_framework_snapshot.py
```

With the framework environment active, check the source projects separately.

```bash
(cd "$MILES" && python -m pytest -q --confcutdir=tests/fast/launch_scripts \
    tests/fast/launch_scripts/test_run_glm_loop_754b_lora.py)
(cd "$SGLANG" && python -m pytest -q --confcutdir=test/registered/unit/models \
    test/registered/unit/models/test_glm_loop.py \
    -k 'TestLoopParameterAliasing or TestLoopLoraLayerSlots or TestLoopTopkSchedule or TestLoopWindowSlots')
```
