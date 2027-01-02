# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors
"""Pinned checkpoint identity and metadata-only validator for MAGI-2 Preview.

Implements RFC #1114 row 01 (``checkpoint_identity``):
- Pins upstream SandAI code revision (``073c84f...``), HuggingFace weights revision
  (``2dea51b...``), published config/index/code/shard/component byte sizes and
  SHA-256 digests (with source repository attribution), and per-component license
  metadata (including ``stable-audio-community`` for bundled ``stable-audio-open-1.0``).
- Separates published reference hashes from locally verified hashes computed during a
  validation run (published hashes are never copied into locally verified fields;
  multi-GB weight shards stay ``published_only`` unless ``hash_weights=True``).
- Performs fast metadata-only validation without loading multi-GB weight tensors:
  checks revisions, both code ``LICENSE`` and weights ``README.md``, architecture/
  MoE/mHC/gating/sinks/evaluation config invariants, safetensors index completeness,
  exact shard byte sizes, safetensors header layout (offset bounds, non-overlap,
  EOF alignment, no extra tensors, exact canonical dtype & shape per key), and
  bundled component presence (marking intentionally skipped components ``not_checked``).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence

# ---------------------------------------------------------------------------
# Pinned upstream revisions & license expectations (RFC #1114 §2)
# ---------------------------------------------------------------------------

MODEL_ID = "magi2-preview-114b"
SANDAI_CODE_REPO = "https://github.com/SandAI-org/MAGI-2-preview"
SANDAI_CODE_REVISION = "073c84f2102ec3c9287623113a103c14402770ad"
SANDAI_WEIGHTS_REPO = "sand-ai/MAGI-2-preview"
SANDAI_WEIGHTS_REVISION = "2dea51b64db47ee5b4402d36fd90829a0c58913b"
EXPECTED_LICENSE_SPDX = "Apache-2.0"

ALL_COMPONENTS: tuple[str, ...] = (
    "code",
    "preview",
    "refiner",
    "text_encoder",
    "vae",
    "turbo_vae",
    "stable_audio",
)

# ---------------------------------------------------------------------------
# Published SHA-256 digests & byte sizes for pinned SandAI code and HF weights
# (verified against 073c84f2102ec3c9287623113a103c14402770ad and
# 2dea51b64db47ee5b4402d36fd90829a0c58913b)
# ---------------------------------------------------------------------------

PUBLISHED_CONFIG_HASHES: Mapping[str, str] = MappingProxyType(
    {
        "configs/magi2_preview.json": (
            "7d521d49a683b954da00d52ffcd5d744a187954385df1be008f2cf3d8322c447"
        ),
        "configs/magi2_refiner.json": (
            "6994052419231c4818e4d882b80262323fadf5a329b3e9d53de02f57b3afe8bd"
        ),
        "text_encoder/config.json": (
            "f8d190c5b89c1521220f935d2567a587d6e291ed69066a45a106560b05a2174c"
        ),
        "stable-audio-open-1.0/model_config.json": (
            "09c80cd36688fdcd4ba954dce3b86b3812da85eec9c2e60bbd7e5ff54e1e1c69"
        ),
        "turbo_vae/TurboV3-Wan22-TinyShallow_7_7.json": (
            "f3e02e4eba5f1cb5bd3fffb7fa464029e87d0a3a26ec8dd419fe65182b3df103"
        ),
    }
)

PUBLISHED_INDEX_HASHES: Mapping[str, str] = MappingProxyType(
    {
        "preview/model.safetensors.index.json": (
            "1ae1259f181e33df1237331a57d7372487b5623757d280918c145f1d7420177c"
        ),
        "refiner/model.safetensors.index.json": (
            "bca7b9232333ccdc42903b841f7c9a68bb8fb115ac1ea91877002e6ccc0a01d7"
        ),
        "text_encoder/model.safetensors.index.json": (
            "b3737e9d00bda0e37f0b873629d98bf9b407bef35735b9193c23d9844bcc96a6"
        ),
    }
)

PUBLISHED_CODE_COMPONENT_HASHES: Mapping[str, str] = MappingProxyType(
    {
        "inference/common/magi2_config.py": (
            "f26314e2bae6edf0a519cd10ffff8e8b69ae871b522499fd10fd458b302d1ee7"
        ),
        "inference/model/magi2_preview.py": (
            "8177d7e9eff9382bd842f8b430a58edd773c4856f06c9e37dafd9764aeb500f9"
        ),
        "inference/model/magi2_refiner.py": (
            "41bc5998b3b39385838dcd780d459a20c42ea2c01c73b13a65f59ff50676ca35"
        ),
        "inference/pipeline/sampler.py": (
            "6e927a1cbb226528fb10761262c03d6d52e8d7ef085f13051324fa6edcd6f3a3"
        ),
        "inference/pipeline/inference_engine.py": (
            "3c09469297d68d47379271e26b4f5e3213836c68c9876dac01c2adad104dfd79"
        ),
        "inference/pipeline/pipeline.py": (
            "42d99d9bccb83a527496c6eb7ac8f5beb3db30d29352d9d7a09441f9aed7d32e"
        ),
        "inference/infra/checkpoint/magi2_checkpointing.py": (
            "99dfb47caa284e5398b6431b60431f5fc9b181f7c903f8d9da20220b191701f5"
        ),
        "inference/infra/checkpoint/load_checkpoint.py": (
            "c1f71a674846d751f41efd49c0c5ff51ed04e87fcbe83f7919cd0ec5745fe256"
        ),
    }
)

# Pinned (size_bytes, lfs_sha256) for every weight shard and bundled binary artifact in
# sand-ai/MAGI-2-preview @ 2dea51b64db47ee5b4402d36fd90829a0c58913b.
PUBLISHED_PREVIEW_SHARDS: Mapping[str, tuple[int, str]] = MappingProxyType(
    {
        "preview/model-00001-of-00056.safetensors": (
            5359484600,
            "339acf244148eb11a3cb55bc053edb6e4d15495b44f67502b3ad653e060c257e",
        ),
        "preview/model-00002-of-00056.safetensors": (
            5201648072,
            "68577690617710788858fcd1d3fb90f50d2116ded5d8118d7b1b4a7e0a2b0160",
        ),
        "preview/model-00003-of-00056.safetensors": (
            4026532080,
            "cc79829899b59d716abf9eb645ffd3731bb4b5710063f8376084ff12e7f6f6e5",
        ),
        "preview/model-00004-of-00056.safetensors": (
            4029702712,
            "585244c44e841ee8b1c65f085a579c1196b74cf1239665e9809e7a26a2111dca",
        ),
        "preview/model-00005-of-00056.safetensors": (
            4029702712,
            "d72d669c933548cd660c08a10519d24e885cb345f080070c33dcddd217ad2d43",
        ),
        "preview/model-00006-of-00056.safetensors": (
            4026532080,
            "bf1ffcf1a123f95741bdcaca3442d862b2368b8a257f4c10310be25e203ececc",
        ),
        "preview/model-00007-of-00056.safetensors": (
            4029702712,
            "5b815f43e22b1d92ff050dc2d6da7317336ca1be2f03ce615a6aa013827b9515",
        ),
        "preview/model-00008-of-00056.safetensors": (
            4029702712,
            "4e5314f6ba444c55361c452eb6b6deff8644acb337d0a14ef83597beb61c2b83",
        ),
        "preview/model-00009-of-00056.safetensors": (
            4026532080,
            "429942abc4ce8364bbbafa4a7c5d9831b69bbcd0b691964a38dc2ebebb455074",
        ),
        "preview/model-00010-of-00056.safetensors": (
            4029702712,
            "b1d3aad5ead4ff747316fe1fd7ca062e9a25a330378e8a694d590b21082044ee",
        ),
        "preview/model-00011-of-00056.safetensors": (
            4029702712,
            "ac49fc96a7c8545eb105c36ca849e46094ba86fa4b4800bbb37b94fe47dbfbb2",
        ),
        "preview/model-00012-of-00056.safetensors": (
            4026532080,
            "bf0b296ec07f6080e485ca368c854cfa22bb08313fc979c022456799e2a896d9",
        ),
        "preview/model-00013-of-00056.safetensors": (
            4029702712,
            "a3b3b9a9d53e3ef8178aaa1e53d19cff549bac2079d172997aacb4285a3be1b2",
        ),
        "preview/model-00014-of-00056.safetensors": (
            4029702712,
            "a35bcb8503010242ebbfda47f4812de53e494027b24adbadd07c568eee244923",
        ),
        "preview/model-00015-of-00056.safetensors": (
            4026532080,
            "dae3f212f200a91d1907dd4081e73780cbdb0c02de50fc771ba619069416178a",
        ),
        "preview/model-00016-of-00056.safetensors": (
            4029702712,
            "f5356a7ce01f2d028086c0ca99f44569e0e75ce247a969d979a32366e5a19ae5",
        ),
        "preview/model-00017-of-00056.safetensors": (
            4029702712,
            "0bd278773a179d5f251f1f566c184395f86e84bdece4c0ea2c9ed57a9fa58842",
        ),
        "preview/model-00018-of-00056.safetensors": (
            4026532072,
            "a77ed734b797cf04a36436e8010c4c53add4c6cd753dc5acd3c6d6b9824600ea",
        ),
        "preview/model-00019-of-00056.safetensors": (
            4029702712,
            "8373253320f555f5cabf83a6a43476f7a36f1ce1b2d08738354af03cd2adf15e",
        ),
        "preview/model-00020-of-00056.safetensors": (
            4029702712,
            "5a8c9abbf2d4babf05f170779dd19112901230623d5b8b97a95e107b87e1cccb",
        ),
        "preview/model-00021-of-00056.safetensors": (
            4026532080,
            "ff258c00fa7bcb70af7a18824ee1dff2d7aa241ca4cf406c8671a25fb7cd181d",
        ),
        "preview/model-00022-of-00056.safetensors": (
            4029702712,
            "b0650b8c4a94a75c20c51477eda8546539d4c38be4acef74b52fed166e84d02c",
        ),
        "preview/model-00023-of-00056.safetensors": (
            4029702712,
            "e280bea497bb9c4b04e7ff07234f92fb4f29285f3eb4853421e30a1610f19faa",
        ),
        "preview/model-00024-of-00056.safetensors": (
            4026532080,
            "21281cf8b2f2641da080992f4c3ad51903bf3dbbac7be93e2ccb742be3b384b7",
        ),
        "preview/model-00025-of-00056.safetensors": (
            4029702712,
            "78b6c971495adab69c31bb5315c5c7f34168512d72675d4cf11b5308641efe30",
        ),
        "preview/model-00026-of-00056.safetensors": (
            4029702712,
            "3ec2bfbe56c3a4d614d34cec09ef7e4dcbba0fdbe8ec8c7b87df85f553276699",
        ),
        "preview/model-00027-of-00056.safetensors": (
            4026532080,
            "04d71269ebea09fa5624c0c8ebda1f8b2dd638157cc030f0ead778f39f30b62d",
        ),
        "preview/model-00028-of-00056.safetensors": (
            4029702712,
            "430053d877fb024690308c710bf5664d9a7cf90b2aae389684266febc59ab08d",
        ),
        "preview/model-00029-of-00056.safetensors": (
            4029702712,
            "0b6323b5d90367711827be229a095ac7b0bb517b783e4adff6cf13aa278d2af9",
        ),
        "preview/model-00030-of-00056.safetensors": (
            4026532080,
            "5c9fae76e56683f19a329ccaa7da5f2676d5f009bae382717e1a978e42ae5335",
        ),
        "preview/model-00031-of-00056.safetensors": (
            4029702712,
            "05976a0f08d9b37a2acf0280d9f707150746d67c6326b7095de18a27b6149c38",
        ),
        "preview/model-00032-of-00056.safetensors": (
            4029702712,
            "68b6acbf8b757ef8cdb0c9e8604372f0d30d7d3701175bfc47b495f2dab6ff1b",
        ),
        "preview/model-00033-of-00056.safetensors": (
            4026532080,
            "2e829ec8f0d6f9cb8a53397e36a2405a5bdf3448d3b925a9b1ae4664d1c0ca23",
        ),
        "preview/model-00034-of-00056.safetensors": (
            4029702712,
            "8505ec3f138a7b33cd04c5bdb7eb7cfa1eccd7788a2b0dfad7bd09a42aea19b5",
        ),
        "preview/model-00035-of-00056.safetensors": (
            4029702704,
            "5cae18f5e06e014849943a9605ffacaa4a65a5f3717d36e3ecf5a75ef603b60a",
        ),
        "preview/model-00036-of-00056.safetensors": (
            4026532080,
            "c81e4e0bd4568a8289c9f3ae301de7778159ee32d6c185e5a52adcd0c247819f",
        ),
        "preview/model-00037-of-00056.safetensors": (
            4029702712,
            "3eb46877b55c61cbaca2aff106b7d24089962b9d0cf9223c27953d814509474e",
        ),
        "preview/model-00038-of-00056.safetensors": (
            4029702712,
            "bb3763556b9aa4420110d47fbabab8bf9faa65d2a68ed5b6d02eccfb7e5bad2e",
        ),
        "preview/model-00039-of-00056.safetensors": (
            4026532080,
            "1cd5b261db00dad9aa35e454154b3ddc84578e308a360e32610221ac00611070",
        ),
        "preview/model-00040-of-00056.safetensors": (
            4029702712,
            "64da7d5a05fe233bc12762e15df9f13b3581440c9d0cbb1ed6bdd02f747c1c0d",
        ),
        "preview/model-00041-of-00056.safetensors": (
            4029702712,
            "194bf33dc151472d25e2253aaf8f071e316a68c93dc0ccdda22cb1952ee9aef3",
        ),
        "preview/model-00042-of-00056.safetensors": (
            4026532080,
            "8f5db6248f114da516f37ee3b82d19b1ec9462ae367b0e441c174bbb8fc105a1",
        ),
        "preview/model-00043-of-00056.safetensors": (
            4029702712,
            "9f1664375413e27cfa05fc34dd3a8d3c80475d4db2861b3b6104d68db39dde16",
        ),
        "preview/model-00044-of-00056.safetensors": (
            4029702712,
            "1e2f9687c270ca8d4a209d101745d198a60e3299553bf4bf18daf5edcdbde9d7",
        ),
        "preview/model-00045-of-00056.safetensors": (
            4026532080,
            "8e6f21c58cf8dee9860cae0970b42f92255eb325140aef3de66ade812750d57c",
        ),
        "preview/model-00046-of-00056.safetensors": (
            4029702712,
            "7493bb4ff59f513fb9968f257d245191cba194fe51929220f117c89ce9fceeb2",
        ),
        "preview/model-00047-of-00056.safetensors": (
            4029702712,
            "ec5f474d08e8c0808b7277886437bbdc282ae7515eda57fc779a8ebc426db270",
        ),
        "preview/model-00048-of-00056.safetensors": (
            4026532072,
            "bc7fe5326940ae819c2cadd0f37fb4b9ccf9932279c0ac76e11ef2266d8989e5",
        ),
        "preview/model-00049-of-00056.safetensors": (
            4029702704,
            "556a51e3f7593d5023e9a6a17334759543452ef856fb451da2daa239a172908c",
        ),
        "preview/model-00050-of-00056.safetensors": (
            4029702704,
            "71cc2f0e7ee6e739aabf8574e3960706978588ca08b3d7f309796150e046b796",
        ),
        "preview/model-00051-of-00056.safetensors": (
            4026532072,
            "97f411db9555eab94a9b94abdc701bab9094dd1f9ac765999e8d40da01d21fbe",
        ),
        "preview/model-00052-of-00056.safetensors": (
            4029702704,
            "3e9ec6786d12822acedc90ba3be7037c262b7b757db05c2de0d75351e90eb4dc",
        ),
        "preview/model-00053-of-00056.safetensors": (
            4029702704,
            "3b29f7b8ef381b20512fdf8c05fca5492a2892d3aac287b288a322aa13c9c266",
        ),
        "preview/model-00054-of-00056.safetensors": (
            4026532072,
            "6db7e49f4695af18a99a5b365522c846cd4f3b7dd4593572f0a44abf794a29c1",
        ),
        "preview/model-00055-of-00056.safetensors": (
            4029702704,
            "e37d8a291979803d610b3cc234a6a92f436cd00e829d1484f63d3945f6aa5071",
        ),
        "preview/model-00056-of-00056.safetensors": (
            4029702704,
            "57f7a1974588b727bc7bd5cf8ea9bd4a248a808cb95b2431873a4e5c96b394b6",
        ),
    }
)

PUBLISHED_REFINER_SHARDS: Mapping[str, tuple[int, str]] = MappingProxyType(
    {
        "refiner/model-00001-of-00003.safetensors": (
            4781417856,
            "4ec521bb5b18d4332620016247c2d07e4a0757703195c79ebba190baa9986267",
        ),
        "refiner/model-00002-of-00003.safetensors": (
            4959397320,
            "bd7dae126267f58372730b3c155759674495847e857030890cd6540cf97e7154",
        ),
        "refiner/model-00003-of-00003.safetensors": (
            3743827824,
            "828f77b356397584993a4527ec9ca2dfd50821bb46b695c46b292d1c4abcc217",
        ),
    }
)

PUBLISHED_TEXT_ENCODER_ARTIFACTS: Mapping[str, tuple[int, str]] = MappingProxyType(
    {
        "text_encoder/model.safetensors-00001-of-00011.safetensors": (
            5263851872,
            "9019228d172c87d5603266c2d56672d119e838facffa164de803a1ebf0d716d2",
        ),
        "text_encoder/model.safetensors-00002-of-00011.safetensors": (
            5347741440,
            "890ef00c920b01c1c02755088c8d8ca5cdd6a1faa2a9a729eecd00857648b411",
        ),
        "text_encoder/model.safetensors-00003-of-00011.safetensors": (
            5347741504,
            "8aca03689ad0717fb91455809a6670eecca818bea8c0b6bd3a591a8807cc3223",
        ),
        "text_encoder/model.safetensors-00004-of-00011.safetensors": (
            5347741504,
            "20f539430c60fa611b3522b8408749a080b63f1fe034e551a6539ef864ca079a",
        ),
        "text_encoder/model.safetensors-00005-of-00011.safetensors": (
            5347741504,
            "57a0c074c654f05fc2d6b5112eeec387ac04986e928e42f502993e69aa03a49d",
        ),
        "text_encoder/model.safetensors-00006-of-00011.safetensors": (
            5347741504,
            "cfa4e6fbfc600854ef6c8e5465d0a1e43832a64b5e539f1e880333e3b1086703",
        ),
        "text_encoder/model.safetensors-00007-of-00011.safetensors": (
            5347741496,
            "d426963325b2319cb9e1442bc8b89b9a7748a8f7a907aa4041c11531cda6b014",
        ),
        "text_encoder/model.safetensors-00008-of-00011.safetensors": (
            5368714128,
            "fe60dbb9d25354c4eb2a9a59d9b1afd07741c8bebab5870f5eea6eadb4cf9a06",
        ),
        "text_encoder/model.safetensors-00009-of-00011.safetensors": (
            5347745520,
            "71a153d882242734a1fc7e000734727f00f6ec8ca70b044f5e44fcf97736ef8f",
        ),
        "text_encoder/model.safetensors-00010-of-00011.safetensors": (
            5347749200,
            "146745698b9f21940e2982beb1816a0eef3b80d77ab9cd884695b9a08c2697eb",
        ),
        "text_encoder/model.safetensors-00011-of-00011.safetensors": (
            2148512760,
            "d947ce7483c4109b55039f1359f4494d22390cf123568100abd89816802f097d",
        ),
        "text_encoder/tokenizer.json": (
            12807982,
            "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
        ),
    }
)

PUBLISHED_BUNDLED_BINARY_ARTIFACTS: Mapping[str, tuple[int, str]] = MappingProxyType(
    {
        "stable-audio-open-1.0/model.safetensors": (
            4853889016,
            "7b20458a071231aaf32613b6fbc7945f28f34dbba4f295bb49bad56f5f66b57e",
        ),
        "turbo_vae/checkpoint.ckpt": (
            1870398651,
            "90a676de37f35f3acaca69bffe1955c9d94cfe6acf767b340e1b10f7e06938f7",
        ),
        "vae/Wan2.2_VAE.pth": (
            2818839170,
            "20eb789667fa5e60e7516bf509512f6cb61f01b0aa0695eadaea930c13892b36",
        ),
    }
)

# ---------------------------------------------------------------------------
# Released MAGI-2 Preview architecture, weight index, and tensor-shape contract
# ---------------------------------------------------------------------------

PREVIEW_NUM_LAYERS = 40
PREVIEW_HIDDEN_SIZE = 3072
PREVIEW_HEAD_DIM = 128
PREVIEW_NUM_QUERY_GROUPS = 24
PREVIEW_VIDEO_IN_CHANNELS = 48
PREVIEW_AUDIO_IN_CHANNELS = 64
PREVIEW_TEXT_IN_CHANNELS = 5120
PREVIEW_PARAMS_DTYPE = "bfloat16"
PREVIEW_ACTIVATION_TYPE = "swiglu7"
PREVIEW_MM_LAYERS: tuple[int, ...] = (0, 1, 38, 39)
PREVIEW_MOE_LAYERS: tuple[int, ...] = tuple(range(2, 38))
PREVIEW_ATTN_GATING_ENABLE = True
PREVIEW_ATTN_SINKS_ENABLE = True
PREVIEW_ATTN_SINK_TOKEN_NUM = 1
PREVIEW_MHC_NUM_STREAMS = 4
PREVIEW_MOE_NUM_HEADS = 12
PREVIEW_MOE_NUM_EXPERTS = 256
PREVIEW_MOE_TOP_K = 6
PREVIEW_MOE_SCORE_FUNC = "sigmoid"
PREVIEW_MOE_ROUTE_NORM = True
PREVIEW_MOE_ROUTE_SCALE = 4.9
PREVIEW_MOE_EXPERT_INTERMEDIATE_SIZE = 1280
PREVIEW_MOE_SHARED_EXPERT_INTERMEDIATE_SIZE = 1280
PREVIEW_MOE_MODALITY_EXPERT_INTERMEDIATE_SIZE = 1280
PREVIEW_NUM_INFERENCE_STEPS = 100
PREVIEW_SHIFT = 7.0
PREVIEW_VIDEO_CFG_SCALE = 5.0
PREVIEW_AUDIO_CFG_SCALE = 7.0
PREVIEW_NUM_SHARDS = 56
PREVIEW_NUM_WEIGHT_KEYS = 1371
PREVIEW_TOTAL_SIZE_BYTES = 228107858176

# Exact canonical (safetensors_dtype, shape) for every key across all 56 Preview shards
# (verified against all 1,371 tensors in sand-ai/MAGI-2-preview @ 2dea51b64db47ee5).
PREVIEW_ROOT_TENSOR_SPECS: Mapping[str, tuple[str, tuple[int, ...]]] = MappingProxyType(
    {
        "post_adapter.final_linear_audio.weight": ("F32", (64, 12288)),
        "post_adapter.final_linear_video.weight": ("F32", (48, 12288)),
        "post_adapter.final_norm_audio.weight": ("F32", (12288,)),
        "post_adapter.final_norm_video.weight": ("F32", (12288,)),
        "pre_adapter.audio_embedder.bias": ("F32", (12288,)),
        "pre_adapter.audio_embedder.weight": ("F32", (12288, 64)),
        "pre_adapter.rope.bands": ("F32", (16,)),
        "pre_adapter.text_embedder.bias": ("F32", (12288,)),
        "pre_adapter.text_embedder.weight": ("F32", (12288, 5120)),
        "pre_adapter.video_embedder.bias": ("F32", (12288,)),
        "pre_adapter.video_embedder.weight": ("F32", (12288, 48)),
    }
)

PREVIEW_DENSE_LAYER_TENSOR_SPECS: Mapping[str, tuple[str, tuple[int, ...]]] = MappingProxyType(
    {
        "attention.k_norm.weight": ("F32", (384,)),
        "attention.linear_g.weight": ("BF16", (72, 3072)),
        "attention.linear_proj.weight": ("BF16", (9216, 3072)),
        "attention.linear_qkv.weight": ("BF16", (27648, 3072)),
        "attention.pre_norm.weight": ("F32", (9216,)),
        "attention.q_norm.weight": ("F32", (384,)),
        "attention.sinks": ("F32", (1, 24)),
        "mhc_alpha_post_attn": ("F32", (1,)),
        "mhc_alpha_post_mlp": ("F32", (1,)),
        "mhc_alpha_pre_attn": ("F32", (1,)),
        "mhc_alpha_pre_mlp": ("F32", (1,)),
        "mhc_alpha_res_attn": ("F32", (1,)),
        "mhc_alpha_res_mlp": ("F32", (1,)),
        "mhc_bias_post_attn": ("F32", (4,)),
        "mhc_bias_post_mlp": ("F32", (4,)),
        "mhc_bias_pre_attn": ("F32", (4,)),
        "mhc_bias_pre_mlp": ("F32", (4,)),
        "mhc_bias_res_attn": ("F32", (4, 4)),
        "mhc_bias_res_mlp": ("F32", (4, 4)),
        "mhc_norm.weight": ("F32", (36864,)),
        "mhc_phi_fused_attn": ("F32", (12288, 24)),
        "mhc_phi_fused_mlp": ("F32", (12288, 24)),
        "mlp.down_proj.weight": ("BF16", (9216, 8192)),
        "mlp.pre_norm.weight": ("F32", (9216,)),
        "mlp.up_gate_proj.weight": ("BF16", (49152, 3072)),
    }
)

PREVIEW_MOE_LAYER_TENSOR_SPECS: Mapping[str, tuple[str, tuple[int, ...]]] = MappingProxyType(
    {
        "attention.k_norm.weight": ("F32", (128,)),
        "attention.linear_g.weight": ("BF16", (24, 3072)),
        "attention.linear_proj.weight": ("BF16", (3072, 3072)),
        "attention.linear_qkv.weight": ("BF16", (9216, 3072)),
        "attention.pre_norm.weight": ("F32", (3072,)),
        "attention.q_norm.weight": ("F32", (128,)),
        "attention.sinks": ("F32", (1, 24)),
        "mhc_alpha_post_attn": ("F32", (1,)),
        "mhc_alpha_post_mlp": ("F32", (1,)),
        "mhc_alpha_pre_attn": ("F32", (1,)),
        "mhc_alpha_pre_mlp": ("F32", (1,)),
        "mhc_alpha_res_attn": ("F32", (1,)),
        "mhc_alpha_res_mlp": ("F32", (1,)),
        "mhc_bias_post_attn": ("F32", (4,)),
        "mhc_bias_post_mlp": ("F32", (4,)),
        "mhc_bias_pre_attn": ("F32", (4,)),
        "mhc_bias_pre_mlp": ("F32", (4,)),
        "mhc_bias_res_attn": ("F32", (4, 4)),
        "mhc_bias_res_mlp": ("F32", (4, 4)),
        "mhc_norm.weight": ("F32", (12288,)),
        "mhc_phi_fused_attn": ("F32", (12288, 24)),
        "mhc_phi_fused_mlp": ("F32", (12288, 24)),
        "mlp.merge_linear.weight": ("BF16", (3072, 3072)),
        "mlp.modality_specific_shared_expert_fc1.weight": ("BF16", (7680, 3072)),
        "mlp.modality_specific_shared_expert_fc2.weight": ("BF16", (9216, 1280)),
        "mlp.moe_mlp.W_down": ("BF16", (3072, 1280, 256)),
        "mlp.moe_mlp.W_gate": ("BF16", (3072, 256, 1280)),
        "mlp.moe_mlp.W_up": ("BF16", (3072, 256, 1280)),
        "mlp.moe_mlp.gate": ("F32", (3072, 256)),
        "mlp.moe_mlp.router.expert_bias": ("F32", (3072,)),
        "mlp.moe_mlp.router.expert_bias_ema": ("F32", (3072,)),
        "mlp.pre_norm.weight": ("F32", (9216,)),
        "mlp.shared_expert_fc1.weight": ("BF16", (2560, 3072)),
        "mlp.shared_expert_fc2.weight": ("BF16", (3072, 1280)),
        "mlp.split_linear.weight": ("BF16", (3072, 3072)),
    }
)

PREVIEW_NON_LAYER_KEYS: tuple[str, ...] = tuple(sorted(PREVIEW_ROOT_TENSOR_SPECS))
PREVIEW_DENSE_LAYER_SUFFIXES: tuple[str, ...] = tuple(sorted(PREVIEW_DENSE_LAYER_TENSOR_SPECS))
PREVIEW_MOE_LAYER_SUFFIXES: tuple[str, ...] = tuple(sorted(PREVIEW_MOE_LAYER_TENSOR_SPECS))

_SAFETENSORS_DTYPE_BYTES: Mapping[str, int] = MappingProxyType(
    {
        "BOOL": 1,
        "U8": 1,
        "I8": 1,
        "F8_E4M3": 1,
        "F8_E5M2": 1,
        "I16": 2,
        "U16": 2,
        "F16": 2,
        "BF16": 2,
        "I32": 4,
        "U32": 4,
        "F32": 4,
        "I64": 8,
        "U64": 8,
        "F64": 8,
    }
)

_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_LAYER_KEY_RE = re.compile(r"^block\.layers\.(\d+)\.(.+)$")
_SHARD_NAME_RE = re.compile(r"^model-(\d{5})-of-(\d{5})\.safetensors$")


@dataclass(frozen=True)
class ValidationIssue:
    """One actionable metadata validation error."""

    code: str
    field: str
    message: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "field": self.field, "message": self.message}


class CheckpointIdentityError(ValueError):
    """Raised when MAGI-2 Preview checkpoint identity or metadata validation fails."""

    def __init__(self, issues: Sequence[ValidationIssue]) -> None:
        self.issues = tuple(issues)
        summary = "; ".join(
            f"[{issue.code}] {issue.field}: {issue.message}" for issue in self.issues
        )
        super().__init__(
            f"MAGI-2 checkpoint identity validation failed ({len(self.issues)}): {summary}"
        )


@dataclass(frozen=True)
class PinnedArtifact:
    """Pinned upstream file entry with repository, component, optional byte size, and SHA-256."""

    path: str
    repo: str  # "code" | "weights"
    component: str
    sha256: str
    size_bytes: int | None = None
    is_weight_shard: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "repo": self.repo,
            "component": self.component,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "is_weight_shard": self.is_weight_shard,
        }


@dataclass(frozen=True)
class HashEntry:
    """Explicitly separates published reference hash from locally computed hash."""

    path: str
    published_sha256: str | None
    local_sha256: str | None
    status: str  # "verified" | "mismatch" | "published_only" | "local_only"
    repo: str | None = None
    component: str | None = None
    published_size_bytes: int | None = None
    local_size_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "repo": self.repo,
            "component": self.component,
            "published_sha256": self.published_sha256,
            "local_sha256": self.local_sha256,
            "published_size_bytes": self.published_size_bytes,
            "local_size_bytes": self.local_size_bytes,
            "status": self.status,
        }


@dataclass(frozen=True)
class ComponentLicenseRecord:
    """Per-component license attribution recorded for audit (non-blocking for bundled deps)."""

    component: str
    license_spdx: str | None
    source: str
    upstream_project: str
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "component": self.component,
            "license_spdx": self.license_spdx,
            "source": self.source,
            "upstream_project": self.upstream_project,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class ComponentCheckRecord:
    """Per-component validation status (``verified``, ``failed``, or ``not_checked``)."""

    component: str
    status: str  # "verified" | "failed" | "not_checked"
    expected_files: int
    present_files: int
    size_verified_files: int
    hash_verified_files: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "component": self.component,
            "status": self.status,
            "expected_files": self.expected_files,
            "present_files": self.present_files,
            "size_verified_files": self.size_verified_files,
            "hash_verified_files": self.hash_verified_files,
        }


@dataclass(frozen=True)
class LicenseCheckRecord:
    """Audit record for code, weights, and per-component license verification."""

    expected_spdx: str
    code_license_spdx: str | None
    weights_license_spdx: str | None
    checked_sources: tuple[str, ...]
    component_licenses: tuple[ComponentLicenseRecord, ...]
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "expected_spdx": self.expected_spdx,
            "code_license_spdx": self.code_license_spdx,
            "weights_license_spdx": self.weights_license_spdx,
            "checked_sources": list(self.checked_sources),
            "component_licenses": [rec.to_dict() for rec in self.component_licenses],
            "passed": self.passed,
            "detail": self.detail,
        }


def _component_for_path(rel_path: str) -> str:
    if rel_path.startswith("inference/"):
        return "code"
    if rel_path == "configs/magi2_preview.json" or rel_path.startswith("preview/"):
        return "preview"
    if rel_path == "configs/magi2_refiner.json" or rel_path.startswith("refiner/"):
        return "refiner"
    if rel_path.startswith("text_encoder/"):
        return "text_encoder"
    if rel_path.startswith("vae/"):
        return "vae"
    if rel_path.startswith("turbo_vae/"):
        return "turbo_vae"
    if rel_path.startswith("stable-audio-open-1.0/"):
        return "stable_audio"
    return "weights"


def _repo_for_path(rel_path: str) -> str:
    if rel_path.startswith(("inference/", "configs/")):
        return "code"
    return "weights"


def default_component_licenses(
    *,
    code_license_spdx: str | None = EXPECTED_LICENSE_SPDX,
    weights_license_spdx: str | None = EXPECTED_LICENSE_SPDX,
) -> tuple[ComponentLicenseRecord, ...]:
    """Build per-component license records including bundled third-party components."""
    return (
        ComponentLicenseRecord(
            component="code",
            license_spdx=code_license_spdx,
            source="code:LICENSE",
            upstream_project=SANDAI_CODE_REPO,
            notes="SandAI MAGI-2 Preview inference code",
        ),
        ComponentLicenseRecord(
            component="preview",
            license_spdx=weights_license_spdx,
            source="weights:README.md",
            upstream_project=SANDAI_WEIGHTS_REPO,
            notes="MAGI-2 Preview DiT weights",
        ),
        ComponentLicenseRecord(
            component="refiner",
            license_spdx=weights_license_spdx,
            source="weights:README.md",
            upstream_project=SANDAI_WEIGHTS_REPO,
            notes="MAGI-2 Refiner weights",
        ),
        ComponentLicenseRecord(
            component="text_encoder",
            license_spdx=weights_license_spdx or "Apache-2.0",
            source="weights:README.md (bundled Qwen3-VL text encoder)",
            upstream_project="Qwen/Qwen3-VL",
            notes="Bundled under sand-ai/MAGI-2-preview/text_encoder/",
        ),
        ComponentLicenseRecord(
            component="vae",
            license_spdx=weights_license_spdx or "Apache-2.0",
            source="weights:README.md (bundled Wan2.2 VAE)",
            upstream_project="Wan-AI/Wan2.2",
            notes="Bundled at vae/Wan2.2_VAE.pth",
        ),
        ComponentLicenseRecord(
            component="turbo_vae",
            license_spdx=weights_license_spdx or "Apache-2.0",
            source="weights:README.md (bundled TurboV3-Wan22 VAE)",
            upstream_project=SANDAI_WEIGHTS_REPO,
            notes="Bundled at turbo_vae/checkpoint.ckpt",
        ),
        ComponentLicenseRecord(
            component="stable_audio",
            license_spdx="stable-audio-community",
            source="upstream:stabilityai/stable-audio-open-1.0",
            upstream_project="stabilityai/stable-audio-open-1.0",
            notes=(
                "Bundled inside sand-ai/MAGI-2-preview/stable-audio-open-1.0/; "
                "upstream release uses the Stable Audio Community License "
                "(recorded for audit, non-blocking)."
            ),
        ),
    )


@dataclass(frozen=True)
class CheckpointIdentitySpec:
    """Pinned expected identity contract for MAGI-2 Preview."""

    model_id: str = MODEL_ID
    code_repo: str = SANDAI_CODE_REPO
    code_revision: str = SANDAI_CODE_REVISION
    weights_repo: str = SANDAI_WEIGHTS_REPO
    weights_revision: str = SANDAI_WEIGHTS_REVISION
    expected_license_spdx: str = EXPECTED_LICENSE_SPDX
    published_config_hashes: Mapping[str, str] = PUBLISHED_CONFIG_HASHES
    published_index_hashes: Mapping[str, str] = PUBLISHED_INDEX_HASHES
    published_code_component_hashes: Mapping[str, str] = PUBLISHED_CODE_COMPONENT_HASHES
    published_preview_shards: Mapping[str, tuple[int, str]] = PUBLISHED_PREVIEW_SHARDS
    published_refiner_shards: Mapping[str, tuple[int, str]] = PUBLISHED_REFINER_SHARDS
    published_text_encoder_artifacts: Mapping[str, tuple[int, str]] = (
        PUBLISHED_TEXT_ENCODER_ARTIFACTS
    )
    published_bundled_binary_artifacts: Mapping[str, tuple[int, str]] = (
        PUBLISHED_BUNDLED_BINARY_ARTIFACTS
    )
    num_layers: int = PREVIEW_NUM_LAYERS
    hidden_size: int = PREVIEW_HIDDEN_SIZE
    head_dim: int = PREVIEW_HEAD_DIM
    num_query_groups: int = PREVIEW_NUM_QUERY_GROUPS
    video_in_channels: int = PREVIEW_VIDEO_IN_CHANNELS
    audio_in_channels: int = PREVIEW_AUDIO_IN_CHANNELS
    text_in_channels: int = PREVIEW_TEXT_IN_CHANNELS
    params_dtype: str = PREVIEW_PARAMS_DTYPE
    activation_type: str = PREVIEW_ACTIVATION_TYPE
    mm_layers: tuple[int, ...] = PREVIEW_MM_LAYERS
    moe_layers: tuple[int, ...] = PREVIEW_MOE_LAYERS
    attn_gating_enable: bool = PREVIEW_ATTN_GATING_ENABLE
    attn_sinks_enable: bool = PREVIEW_ATTN_SINKS_ENABLE
    attn_sink_token_num: int = PREVIEW_ATTN_SINK_TOKEN_NUM
    mhc_num_streams: int = PREVIEW_MHC_NUM_STREAMS
    moe_num_heads: int = PREVIEW_MOE_NUM_HEADS
    moe_num_experts: int = PREVIEW_MOE_NUM_EXPERTS
    moe_top_k: int = PREVIEW_MOE_TOP_K
    moe_score_func: str = PREVIEW_MOE_SCORE_FUNC
    moe_route_norm: bool = PREVIEW_MOE_ROUTE_NORM
    moe_route_scale: float = PREVIEW_MOE_ROUTE_SCALE
    moe_expert_intermediate_size: int = PREVIEW_MOE_EXPERT_INTERMEDIATE_SIZE
    moe_shared_expert_intermediate_size: int = PREVIEW_MOE_SHARED_EXPERT_INTERMEDIATE_SIZE
    moe_modality_expert_intermediate_size: int = PREVIEW_MOE_MODALITY_EXPERT_INTERMEDIATE_SIZE
    num_inference_steps: int = PREVIEW_NUM_INFERENCE_STEPS
    shift: float = PREVIEW_SHIFT
    video_cfg_scale: float = PREVIEW_VIDEO_CFG_SCALE
    audio_cfg_scale: float = PREVIEW_AUDIO_CFG_SCALE
    expected_num_shards: int = PREVIEW_NUM_SHARDS
    expected_total_size_bytes: int | None = PREVIEW_TOTAL_SIZE_BYTES
    check_tensor_specs: bool = True

    def all_pinned_artifacts(self) -> tuple[PinnedArtifact, ...]:
        """Return every pinned code, config, index, shard, and bundled component artifact."""
        items: list[PinnedArtifact] = []
        for path, sha in self.published_code_component_hashes.items():
            items.append(
                PinnedArtifact(
                    path=path, repo="code", component="code", sha256=sha, is_weight_shard=False
                )
            )
        for path, sha in self.published_config_hashes.items():
            items.append(
                PinnedArtifact(
                    path=path,
                    repo=_repo_for_path(path),
                    component=_component_for_path(path),
                    sha256=sha,
                    is_weight_shard=False,
                )
            )
        for path, sha in self.published_index_hashes.items():
            items.append(
                PinnedArtifact(
                    path=path,
                    repo="weights",
                    component=_component_for_path(path),
                    sha256=sha,
                    is_weight_shard=False,
                )
            )
        for mapping in (
            self.published_preview_shards,
            self.published_refiner_shards,
            self.published_text_encoder_artifacts,
            self.published_bundled_binary_artifacts,
        ):
            for path, (size_bytes, sha) in mapping.items():
                items.append(
                    PinnedArtifact(
                        path=path,
                        repo="weights",
                        component=_component_for_path(path),
                        sha256=sha,
                        size_bytes=size_bytes,
                        is_weight_shard=True,
                    )
                )
        return tuple(sorted(items, key=lambda item: item.path))

    def all_published_hashes(self) -> dict[str, str]:
        return {art.path: art.sha256 for art in self.all_pinned_artifacts()}

    def expected_preview_keys(self) -> frozenset[str]:
        return expected_preview_weight_keys(
            num_layers=self.num_layers,
            mm_layers=self.mm_layers,
            moe_layers=self.moe_layers,
        )

    def expected_preview_tensor_spec(self, key: str) -> tuple[str, tuple[int, ...]] | None:
        if key in PREVIEW_ROOT_TENSOR_SPECS:
            return PREVIEW_ROOT_TENSOR_SPECS[key]
        m = _LAYER_KEY_RE.match(key)
        if not m:
            return None
        layer_idx = int(m.group(1))
        suffix = m.group(2)
        if layer_idx in self.mm_layers:
            return PREVIEW_DENSE_LAYER_TENSOR_SPECS.get(suffix)
        if layer_idx in self.moe_layers:
            return PREVIEW_MOE_LAYER_TENSOR_SPECS.get(suffix)
        return None


@dataclass(frozen=True)
class CheckpointIdentityReport:
    """Result of metadata-only checkpoint identity validation."""

    valid: bool
    model_id: str
    pinned_code_revision: str
    observed_code_revision: str
    pinned_weights_revision: str
    observed_weights_revision: str
    published_hashes: Mapping[str, str]
    locally_verified_hashes: Mapping[str, str]
    hash_entries: tuple[HashEntry, ...]
    license_check: LicenseCheckRecord
    component_checks: tuple[ComponentCheckRecord, ...]
    indexed_shards: int
    verified_shards: int
    checked_weight_keys: int
    issues: tuple[ValidationIssue, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "valid": self.valid,
            "model_id": self.model_id,
            "pinned_code_revision": self.pinned_code_revision,
            "observed_code_revision": self.observed_code_revision,
            "pinned_weights_revision": self.pinned_weights_revision,
            "observed_weights_revision": self.observed_weights_revision,
            "published_hashes": dict(self.published_hashes),
            "locally_verified_hashes": dict(self.locally_verified_hashes),
            "hash_entries": [entry.to_dict() for entry in self.hash_entries],
            "license_check": self.license_check.to_dict(),
            "component_checks": [comp.to_dict() for comp in self.component_checks],
            "indexed_shards": self.indexed_shards,
            "verified_shards": self.verified_shards,
            "checked_weight_keys": self.checked_weight_keys,
            "issues": [issue.to_dict() for issue in self.issues],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2)


def expected_preview_weight_keys(
    *,
    num_layers: int = PREVIEW_NUM_LAYERS,
    mm_layers: Sequence[int] = PREVIEW_MM_LAYERS,
    moe_layers: Sequence[int] = PREVIEW_MOE_LAYERS,
) -> frozenset[str]:
    """Return the exact canonical Preview safetensors weight key set."""
    mm_set = set(mm_layers)
    moe_set = set(moe_layers)
    keys: set[str] = set(PREVIEW_NON_LAYER_KEYS)
    for layer_idx in range(num_layers):
        prefix = f"block.layers.{layer_idx}."
        if layer_idx in mm_set:
            for suffix in PREVIEW_DENSE_LAYER_SUFFIXES:
                keys.add(prefix + suffix)
        elif layer_idx in moe_set:
            for suffix in PREVIEW_MOE_LAYER_SUFFIXES:
                keys.add(prefix + suffix)
    return frozenset(keys)


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Stream-hash a local file without loading its entire contents into memory."""
    file_path = Path(path)
    if hasattr(hashlib, "file_digest"):
        with file_path.open("rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _read_safetensors_header_with_sizes(path: str | Path) -> tuple[dict[str, Any], int, int]:
    """Return ``(header_dict, header_len, file_size)`` reading only the header bytes."""
    file_path = Path(path)
    file_size = file_path.stat().st_size
    if file_size < 8:
        raise ValueError(f"safetensors shard {file_path.name!r} is truncated ({file_size} bytes)")
    with file_path.open("rb") as fh:
        (header_len,) = struct.unpack("<Q", fh.read(8))
        if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(
                f"safetensors shard {file_path.name!r} has invalid header length {header_len}"
            )
        if 8 + header_len > file_size:
            raise ValueError(
                f"safetensors shard {file_path.name!r} header length {header_len} exceeds "
                f"file size {file_size}"
            )
        header_bytes = fh.read(header_len)
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"safetensors shard {file_path.name!r} has malformed JSON header: {exc}"
        ) from exc
    if not isinstance(header, dict):
        raise ValueError(f"safetensors shard {file_path.name!r} header must be a JSON object")
    return header, int(header_len), int(file_size)


def read_safetensors_header(path: str | Path) -> dict[str, Any]:
    """Read only the JSON metadata header of a ``.safetensors`` shard (zero tensor reads)."""
    header, _, _ = _read_safetensors_header_with_sizes(path)
    return header


def _validate_safetensors_layout(
    *,
    shard_label: str,
    header: Mapping[str, Any],
    header_len: int,
    file_size: int,
    expected_keys: set[str],
    spec: CheckpointIdentitySpec,
    issues: list[ValidationIssue],
) -> None:
    """Validate safetensors offsets against EOF, reject extra keys, and verify dtype/shape."""
    header_keys = {k for k in header if k != "__metadata__"}
    missing_in_shard = sorted(expected_keys - header_keys)
    if missing_in_shard:
        preview = ", ".join(missing_in_shard[:5])
        issues.append(
            ValidationIssue(
                code="missing_weight_key",
                field=shard_label,
                message=(f"shard header missing {len(missing_in_shard)} indexed key(s): {preview}"),
            )
        )
    extra_in_shard = sorted(header_keys - expected_keys)
    if extra_in_shard:
        preview = ", ".join(extra_in_shard[:5])
        suffix = f" (+{len(extra_in_shard) - 5} more)" if len(extra_in_shard) > 5 else ""
        issues.append(
            ValidationIssue(
                code="unexpected_weight_key",
                field=shard_label,
                message=(
                    f"shard header contains {len(extra_in_shard)} unindexed key(s): "
                    f"{preview}{suffix}"
                ),
            )
        )

    data_size = file_size - (8 + header_len)
    spans: list[tuple[int, int, str]] = []
    dtype_mismatches: list[str] = []
    shape_mismatches: list[str] = []
    for key in sorted(header_keys):
        entry = header[key]
        if not isinstance(entry, Mapping):
            issues.append(
                ValidationIssue(
                    code="invalid_shard_header",
                    field=f"{shard_label}[{key!r}]",
                    message="tensor header entry must be a JSON object",
                )
            )
            continue
        dtype = entry.get("dtype")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if (
            not isinstance(dtype, str)
            or dtype not in _SAFETENSORS_DTYPE_BYTES
            or not isinstance(shape, list)
            or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(o, int) and not isinstance(o, bool) for o in offsets)
        ):
            issues.append(
                ValidationIssue(
                    code="invalid_shard_header",
                    field=f"{shard_label}[{key!r}]",
                    message=(
                        f"malformed tensor header metadata (dtype={dtype!r}, "
                        f"shape={shape!r}, data_offsets={offsets!r})"
                    ),
                )
            )
            continue

        begin, end = int(offsets[0]), int(offsets[1])
        expected_nbytes = math.prod(shape) * _SAFETENSORS_DTYPE_BYTES[dtype]
        if begin < 0 or end < begin or end > data_size or (end - begin) != expected_nbytes:
            issues.append(
                ValidationIssue(
                    code="invalid_shard_offsets",
                    field=f"{shard_label}[{key!r}]",
                    message=(
                        f"invalid data_offsets {[begin, end]} for expected {expected_nbytes} "
                        f"bytes within data payload of {data_size} bytes"
                    ),
                )
            )
        else:
            spans.append((begin, end, key))

        if spec.check_tensor_specs and key in expected_keys:
            expected_spec = spec.expected_preview_tensor_spec(key)
            if expected_spec is not None:
                exp_dtype, exp_shape = expected_spec
                if dtype != exp_dtype:
                    dtype_mismatches.append(f"{key} (got {dtype}, expected {exp_dtype})")
                if tuple(shape) != exp_shape:
                    shape_mismatches.append(f"{key} (got {tuple(shape)}, expected {exp_shape})")

    if dtype_mismatches:
        preview = "; ".join(dtype_mismatches[:5])
        suffix = f" (+{len(dtype_mismatches) - 5} more)" if len(dtype_mismatches) > 5 else ""
        issues.append(
            ValidationIssue(
                code="incompatible_tensor_dtype",
                field=shard_label,
                message=f"{len(dtype_mismatches)} tensor dtype mismatch(es): {preview}{suffix}",
            )
        )
    if shape_mismatches:
        preview = "; ".join(shape_mismatches[:5])
        suffix = f" (+{len(shape_mismatches) - 5} more)" if len(shape_mismatches) > 5 else ""
        issues.append(
            ValidationIssue(
                code="incompatible_tensor_shape",
                field=shard_label,
                message=f"{len(shape_mismatches)} tensor shape mismatch(es): {preview}{suffix}",
            )
        )

    if spans:
        spans.sort(key=lambda item: (item[0], item[1]))
        prev_end = 0
        for begin, end, key in spans:
            if begin < prev_end:
                issues.append(
                    ValidationIssue(
                        code="invalid_shard_offsets",
                        field=f"{shard_label}[{key!r}]",
                        message=(
                            f"overlapping data_offsets [{begin}, {end}) "
                            f"after prior offset {prev_end}"
                        ),
                    )
                )
                break
            prev_end = max(prev_end, end)
        max_end = max(end for _, end, _ in spans)
        if 8 + header_len + max_end != file_size:
            issues.append(
                ValidationIssue(
                    code="invalid_shard_offsets",
                    field=shard_label,
                    message=(
                        f"header tensor offsets end at {8 + header_len + max_end} bytes, "
                        f"but shard file size is {file_size} bytes"
                    ),
                )
            )
    elif data_size != 0:
        issues.append(
            ValidationIssue(
                code="invalid_shard_offsets",
                field=shard_label,
                message=f"empty shard header has {data_size} trailing payload bytes",
            )
        )


def detect_license_spdx_from_text(text: str) -> str | None:
    """Detect canonical SPDX identifier from a LICENSE file or HF README frontmatter."""
    stripped = text.lstrip()
    if stripped.startswith("---"):
        parts = stripped.split("---", 2)
        if len(parts) >= 3:
            match = re.search(r"^\s*license\s*:\s*([A-Za-z0-9._+-]+)\s*$", parts[1], re.MULTILINE)
            if match:
                raw = match.group(1).strip()
                if raw.lower() == "apache-2.0":
                    return "Apache-2.0"
                return raw

    head = text[:2048]
    if re.search(r"Apache License\s+Version 2\.0", head, re.IGNORECASE):
        return "Apache-2.0"
    if re.search(r"MIT License", head, re.IGNORECASE):
        return "MIT"
    if re.search(r"GNU GENERAL PUBLIC LICENSE", head, re.IGNORECASE):
        return "GPL"
    return None


def _is_safe_relative_shard_name(name: str) -> bool:
    if (
        not isinstance(name, str)
        or not name
        or "/" in name
        or "\\" in name
        or any(ord(ch) < 32 for ch in name)
    ):
        return False
    p = Path(name)
    return not p.is_absolute() and p.name == name and name not in {".", ".."}


def _validate_revisions(
    *,
    code_revision: str,
    weights_revision: str,
    spec: CheckpointIdentitySpec,
    issues: list[ValidationIssue],
) -> None:
    if not isinstance(code_revision, str) or not _HEX40_RE.match(code_revision):
        issues.append(
            ValidationIssue(
                code="invalid_code_revision",
                field="code_revision",
                message=(
                    f"expected 40-char lowercase git SHA {spec.code_revision!r}, "
                    f"got {code_revision!r}"
                ),
            )
        )
    elif code_revision != spec.code_revision:
        issues.append(
            ValidationIssue(
                code="code_revision_mismatch",
                field="code_revision",
                message=(
                    f"SandAI code revision mismatch: expected {spec.code_revision}, "
                    f"got {code_revision}"
                ),
            )
        )

    if not isinstance(weights_revision, str) or not _HEX40_RE.match(weights_revision):
        issues.append(
            ValidationIssue(
                code="invalid_weights_revision",
                field="weights_revision",
                message=(
                    f"expected 40-char lowercase HF revision {spec.weights_revision!r}, "
                    f"got {weights_revision!r}"
                ),
            )
        )
    elif weights_revision != spec.weights_revision:
        issues.append(
            ValidationIssue(
                code="weights_revision_mismatch",
                field="weights_revision",
                message=(
                    f"SandAI weights revision mismatch: expected {spec.weights_revision}, "
                    f"got {weights_revision}"
                ),
            )
        )


def _validate_preview_config(
    config: Mapping[str, Any],
    spec: CheckpointIdentitySpec,
    issues: list[ValidationIssue],
) -> None:
    if not isinstance(config, Mapping):
        issues.append(
            ValidationIssue(
                code="invalid_config_json",
                field="config",
                message=f"preview config must be a JSON object, got {type(config).__name__}",
            )
        )
        return
    arch = config.get("arch_config")
    if not isinstance(arch, Mapping):
        issues.append(
            ValidationIssue(
                code="missing_arch_config",
                field="config.arch_config",
                message="configs/magi2_preview.json missing required 'arch_config' object",
            )
        )
        return

    scalar_checks = (
        ("num_layers", spec.num_layers),
        ("hidden_size", spec.hidden_size),
        ("head_dim", spec.head_dim),
        ("num_query_groups", spec.num_query_groups),
        ("video_in_channels", spec.video_in_channels),
        ("audio_in_channels", spec.audio_in_channels),
        ("text_in_channels", spec.text_in_channels),
        ("params_dtype", spec.params_dtype),
        ("activation_type", spec.activation_type),
    )
    for key, expected in scalar_checks:
        actual = arch.get(key)
        if actual != expected:
            issues.append(
                ValidationIssue(
                    code="incompatible_layer_metadata",
                    field=f"config.arch_config.{key}",
                    message=f"expected {expected!r}, got {actual!r}",
                )
            )

    mm_layers = arch.get("mm_layers")
    if not isinstance(mm_layers, list) or tuple(mm_layers) != spec.mm_layers:
        issues.append(
            ValidationIssue(
                code="incompatible_layer_metadata",
                field="config.arch_config.mm_layers",
                message=f"expected {list(spec.mm_layers)}, got {mm_layers!r}",
            )
        )

    attn_gating = arch.get("attn_gating")
    if (
        not isinstance(attn_gating, Mapping)
        or attn_gating.get("enable") is not spec.attn_gating_enable
    ):
        issues.append(
            ValidationIssue(
                code="incompatible_layer_metadata",
                field="config.arch_config.attn_gating",
                message=(
                    f"expected attn_gating.enable={spec.attn_gating_enable}, "
                    f"got {attn_gating!r}"
                ),
            )
        )

    attn_sinks = arch.get("attn_sinks")
    if (
        not isinstance(attn_sinks, Mapping)
        or attn_sinks.get("enable") is not spec.attn_sinks_enable
        or attn_sinks.get("sink_token_num") != spec.attn_sink_token_num
    ):
        issues.append(
            ValidationIssue(
                code="incompatible_layer_metadata",
                field="config.arch_config.attn_sinks",
                message=(
                    f"expected attn_sinks enable={spec.attn_sinks_enable} with "
                    f"sink_token_num={spec.attn_sink_token_num}, got {attn_sinks!r}"
                ),
            )
        )

    mhc = arch.get("mhc_config")
    if (
        not isinstance(mhc, Mapping)
        or mhc.get("enable") is not True
        or mhc.get("num_stream") != spec.mhc_num_streams
    ):
        issues.append(
            ValidationIssue(
                code="incompatible_layer_metadata",
                field="config.arch_config.mhc_config",
                message=(
                    f"expected enabled mHC with num_stream={spec.mhc_num_streams}, got {mhc!r}"
                ),
            )
        )

    moe = arch.get("moe_config")
    if not isinstance(moe, Mapping):
        issues.append(
            ValidationIssue(
                code="incompatible_expert_metadata",
                field="config.arch_config.moe_config",
                message="missing required 'moe_config' object",
            )
        )
    else:
        moe_checks = (
            ("num_heads", spec.moe_num_heads),
            ("num_experts", spec.moe_num_experts),
            ("top_k", spec.moe_top_k),
            ("score_func", spec.moe_score_func),
            ("route_norm", spec.moe_route_norm),
            ("expert_intermediate_size", spec.moe_expert_intermediate_size),
            ("shared_expert_intermediate_size", spec.moe_shared_expert_intermediate_size),
            (
                "modality_specific_expert_intermediate_size",
                spec.moe_modality_expert_intermediate_size,
            ),
        )
        for key, expected in moe_checks:
            actual = moe.get(key)
            if actual != expected:
                issues.append(
                    ValidationIssue(
                        code="incompatible_expert_metadata",
                        field=f"config.arch_config.moe_config.{key}",
                        message=f"expected {expected!r}, got {actual!r}",
                    )
                )
        route_scale = moe.get("route_scale")
        if (
            not isinstance(route_scale, (int, float))
            or isinstance(route_scale, bool)
            or abs(float(route_scale) - spec.moe_route_scale) > 1e-6
        ):
            issues.append(
                ValidationIssue(
                    code="incompatible_expert_metadata",
                    field="config.arch_config.moe_config.route_scale",
                    message=f"expected {spec.moe_route_scale}, got {route_scale!r}",
                )
            )
        moe_layers = moe.get("moe_layers")
        if not isinstance(moe_layers, list) or tuple(moe_layers) != spec.moe_layers:
            expected_desc = (
                f"{len(spec.moe_layers)} MoE layers ({spec.moe_layers[0]}..{spec.moe_layers[-1]})"
                if spec.moe_layers
                else "0 MoE layers"
            )
            issues.append(
                ValidationIssue(
                    code="incompatible_expert_metadata",
                    field="config.arch_config.moe_config.moe_layers",
                    message=f"expected {expected_desc}, got {moe_layers!r}",
                )
            )
        elif isinstance(mm_layers, list):
            overlap = sorted(set(mm_layers) & set(moe_layers))
            covered = set(mm_layers) | set(moe_layers)
            if overlap or covered != set(range(spec.num_layers)):
                missing = sorted(set(range(spec.num_layers)) - covered)
                issues.append(
                    ValidationIssue(
                        code="incompatible_layer_metadata",
                        field="config.arch_config.layers",
                        message=(
                            f"mm_layers and moe_layers must partition 0..{spec.num_layers - 1} "
                            f"(overlap={overlap}, missing={missing})"
                        ),
                    )
                )

    eval_cfg = config.get("evaluation_config")
    if not isinstance(eval_cfg, Mapping):
        issues.append(
            ValidationIssue(
                code="missing_evaluation_config",
                field="config.evaluation_config",
                message="configs/magi2_preview.json missing required 'evaluation_config' object",
            )
        )
        return

    if eval_cfg.get("num_inference_steps") != spec.num_inference_steps:
        issues.append(
            ValidationIssue(
                code="incompatible_scheduler_metadata",
                field="config.evaluation_config.num_inference_steps",
                message=(
                    f"expected {spec.num_inference_steps}, "
                    f"got {eval_cfg.get('num_inference_steps')!r}"
                ),
            )
        )
    for field_name, expected_val in (
        ("shift", spec.shift),
        ("video_txt_guidance_scale", spec.video_cfg_scale),
        ("audio_txt_guidance_scale", spec.audio_cfg_scale),
    ):
        actual_val = eval_cfg.get(field_name)
        if (
            not isinstance(actual_val, (int, float))
            or isinstance(actual_val, bool)
            or abs(float(actual_val) - expected_val) > 1e-6
        ):
            issues.append(
                ValidationIssue(
                    code="incompatible_scheduler_metadata",
                    field=f"config.evaluation_config.{field_name}",
                    message=f"expected {expected_val}, got {actual_val!r}",
                )
            )
    data_proxy = eval_cfg.get("data_proxy_config")
    if not isinstance(data_proxy, Mapping):
        issues.append(
            ValidationIssue(
                code="incompatible_layer_metadata",
                field="config.evaluation_config.data_proxy_config",
                message="missing required 'data_proxy_config' object",
            )
        )
    elif data_proxy.get("add_time_token") is not False:
        issues.append(
            ValidationIssue(
                code="incompatible_layer_metadata",
                field="config.evaluation_config.data_proxy_config.add_time_token",
                message=(
                    "released Preview requires add_time_token=False "
                    f"(got {data_proxy.get('add_time_token')!r})"
                ),
            )
        )


def _validate_weight_index(
    index_data: Mapping[str, Any],
    *,
    spec: CheckpointIdentitySpec,
    available_shards: Sequence[str] | None,
    preview_dir: Path | None,
    inspect_shard_headers: bool,
    issues: list[ValidationIssue],
) -> tuple[int, int, int]:
    """Return ``(indexed_shards, verified_shards, checked_keys)``."""
    if not isinstance(index_data, Mapping):
        issues.append(
            ValidationIssue(
                code="invalid_weight_index",
                field="index",
                message=(
                    "preview weight index must be a JSON object, "
                    f"got {type(index_data).__name__}"
                ),
            )
        )
        return 0, 0, 0
    weight_map = index_data.get("weight_map")
    if not isinstance(weight_map, Mapping) or not weight_map:
        issues.append(
            ValidationIssue(
                code="invalid_weight_index",
                field="index.weight_map",
                message="preview/model.safetensors.index.json missing non-empty 'weight_map'",
            )
        )
        return 0, 0, 0

    if spec.expected_total_size_bytes is not None:
        metadata = index_data.get("metadata")
        total_size = metadata.get("total_size") if isinstance(metadata, Mapping) else None
        if total_size != spec.expected_total_size_bytes:
            issues.append(
                ValidationIssue(
                    code="incompatible_index_metadata",
                    field="index.metadata.total_size",
                    message=(
                        f"expected total_size={spec.expected_total_size_bytes}, got {total_size!r}"
                    ),
                )
            )

    expected_keys = spec.expected_preview_keys()
    actual_keys = set(weight_map.keys())
    missing_keys = sorted(expected_keys - actual_keys)
    unexpected_keys = sorted(actual_keys - expected_keys)
    if missing_keys:
        preview = ", ".join(missing_keys[:5])
        suffix = f" (+{len(missing_keys) - 5} more)" if len(missing_keys) > 5 else ""
        issues.append(
            ValidationIssue(
                code="missing_weight_key",
                field="index.weight_map",
                message=f"missing {len(missing_keys)} required weight key(s): {preview}{suffix}",
            )
        )
    if unexpected_keys:
        preview = ", ".join(unexpected_keys[:5])
        suffix = f" (+{len(unexpected_keys) - 5} more)" if len(unexpected_keys) > 5 else ""
        issues.append(
            ValidationIssue(
                code="unexpected_weight_key",
                field="index.weight_map",
                message=f"found {len(unexpected_keys)} unexpected weight key(s): {preview}{suffix}",
            )
        )

    for key in actual_keys:
        m = _LAYER_KEY_RE.match(key)
        if m:
            layer_idx = int(m.group(1))
            if layer_idx >= spec.num_layers:
                issues.append(
                    ValidationIssue(
                        code="incompatible_layer_metadata",
                        field=f"index.weight_map[{key!r}]",
                        message=(
                            f"layer index {layer_idx} >= expected num_layers ({spec.num_layers})"
                        ),
                    )
                )

    shard_to_keys: dict[str, set[str]] = {}
    for key, shard in weight_map.items():
        shard_match = (
            _SHARD_NAME_RE.match(shard)
            if isinstance(shard, str) and _is_safe_relative_shard_name(shard)
            else None
        )
        if shard_match is None:
            issues.append(
                ValidationIssue(
                    code="invalid_shard_name",
                    field=f"index.weight_map[{key!r}]",
                    message=f"unsafe or non-canonical shard filename {shard!r}",
                )
            )
            continue
        shard_idx = int(shard_match.group(1))
        shard_total = int(shard_match.group(2))
        if shard_total != spec.expected_num_shards or not (1 <= shard_idx <= shard_total):
            issues.append(
                ValidationIssue(
                    code="invalid_shard_name",
                    field=f"index.weight_map[{key!r}]",
                    message=(
                        f"shard filename {shard!r} does not match expected "
                        f"1..{spec.expected_num_shards:05d}-of-{spec.expected_num_shards:05d}"
                    ),
                )
            )
            continue
        shard_to_keys.setdefault(shard, set()).add(key)

    referenced_shards = sorted(shard_to_keys)
    if len(referenced_shards) != spec.expected_num_shards:
        issues.append(
            ValidationIssue(
                code="incompatible_shard_count",
                field="index.weight_map",
                message=(
                    f"expected {spec.expected_num_shards} shard(s), "
                    f"found {len(referenced_shards)} referenced in weight_map"
                ),
            )
        )

    verified_shards = 0
    if available_shards is not None:
        avail_set = set(available_shards)
        missing_shards = sorted(set(referenced_shards) - avail_set)
        verified_shards = len(set(referenced_shards) & avail_set)
        if missing_shards:
            preview = ", ".join(missing_shards[:5])
            suffix = f" (+{len(missing_shards) - 5} more)" if len(missing_shards) > 5 else ""
            issues.append(
                ValidationIssue(
                    code="missing_shard",
                    field="weights.shards",
                    message=f"missing {len(missing_shards)} shard file(s): {preview}{suffix}",
                )
            )

    if preview_dir is not None:
        verified_shards = 0
        for shard in referenced_shards:
            shard_path = preview_dir / shard
            rel_key = f"preview/{shard}"
            if not shard_path.is_file():
                issues.append(
                    ValidationIssue(
                        code="missing_shard",
                        field=rel_key,
                        message=f"referenced shard file not found at {shard_path}",
                    )
                )
                continue
            file_size = shard_path.stat().st_size
            pinned_entry = spec.published_preview_shards.get(rel_key)
            if pinned_entry is not None and file_size != pinned_entry[0]:
                issues.append(
                    ValidationIssue(
                        code="file_size_mismatch",
                        field=rel_key,
                        message=(
                            f"shard file size {file_size} bytes does not match pinned "
                            f"size {pinned_entry[0]} bytes"
                        ),
                    )
                )
            if inspect_shard_headers:
                try:
                    header, header_len, actual_size = _read_safetensors_header_with_sizes(
                        shard_path
                    )
                except ValueError as exc:
                    issues.append(
                        ValidationIssue(
                            code="invalid_shard_header",
                            field=rel_key,
                            message=str(exc),
                        )
                    )
                    continue
                _validate_safetensors_layout(
                    shard_label=rel_key,
                    header=header,
                    header_len=header_len,
                    file_size=actual_size,
                    expected_keys=shard_to_keys[shard],
                    spec=spec,
                    issues=issues,
                )
            verified_shards += 1

    return len(referenced_shards), verified_shards, len(actual_keys)


def _evaluate_hashes(
    *,
    artifacts: Sequence[PinnedArtifact],
    local_hashes: Mapping[str, str],
    local_sizes: Mapping[str, int],
    issues: list[ValidationIssue],
) -> tuple[HashEntry, ...]:
    by_path = {art.path: art for art in artifacts}
    entries: list[HashEntry] = []
    all_paths = sorted(set(by_path) | set(local_hashes))
    for path in all_paths:
        art = by_path.get(path)
        pub = art.sha256 if art is not None else None
        pub_size = art.size_bytes if art is not None else None
        loc = local_hashes.get(path)
        loc_size = local_sizes.get(path)
        repo = art.repo if art is not None else None
        comp = art.component if art is not None else None

        if loc is not None and not _HEX64_RE.match(loc):
            issues.append(
                ValidationIssue(
                    code="invalid_local_hash",
                    field=f"hashes[{path!r}]",
                    message=f"local sha256 must be 64-char lowercase hex, got {loc!r}",
                )
            )
            entries.append(
                HashEntry(
                    path=path,
                    repo=repo,
                    component=comp,
                    published_sha256=pub,
                    local_sha256=loc,
                    published_size_bytes=pub_size,
                    local_size_bytes=loc_size,
                    status="mismatch",
                )
            )
            continue
        if pub is not None and loc is not None:
            if pub == loc:
                entries.append(
                    HashEntry(
                        path=path,
                        repo=repo,
                        component=comp,
                        published_sha256=pub,
                        local_sha256=loc,
                        published_size_bytes=pub_size,
                        local_size_bytes=loc_size,
                        status="verified",
                    )
                )
            else:
                issues.append(
                    ValidationIssue(
                        code="hash_mismatch",
                        field=f"hashes[{path!r}]",
                        message=f"local sha256 {loc} does not match published sha256 {pub}",
                    )
                )
                entries.append(
                    HashEntry(
                        path=path,
                        repo=repo,
                        component=comp,
                        published_sha256=pub,
                        local_sha256=loc,
                        published_size_bytes=pub_size,
                        local_size_bytes=loc_size,
                        status="mismatch",
                    )
                )
        elif pub is not None:
            entries.append(
                HashEntry(
                    path=path,
                    repo=repo,
                    component=comp,
                    published_sha256=pub,
                    local_sha256=None,
                    published_size_bytes=pub_size,
                    local_size_bytes=loc_size,
                    status="published_only",
                )
            )
        else:
            entries.append(
                HashEntry(
                    path=path,
                    repo=repo,
                    component=comp,
                    published_sha256=None,
                    local_sha256=loc,
                    published_size_bytes=None,
                    local_size_bytes=loc_size,
                    status="local_only",
                )
            )
    return tuple(entries)


def _evaluate_license(
    *,
    code_license_spdx: str | None,
    weights_license_spdx: str | None,
    checked_sources: Sequence[str],
    spec: CheckpointIdentitySpec,
    require_license: bool,
    issues: list[ValidationIssue],
) -> LicenseCheckRecord:
    expected = spec.expected_license_spdx
    reasons: list[str] = []
    sources_set = set(checked_sources)
    if require_license:
        if code_license_spdx is None:
            if "code:LICENSE" in sources_set:
                reasons.append("unrecognized license text in code:LICENSE")
            else:
                reasons.append("missing code license source (code:LICENSE)")
        if weights_license_spdx is None:
            if "weights:README.md" in sources_set:
                reasons.append("unrecognized or missing license frontmatter in weights:README.md")
            else:
                reasons.append("missing weights license source (weights:README.md)")
    if code_license_spdx is not None and code_license_spdx != expected:
        reasons.append(f"code license {code_license_spdx!r} != expected {expected!r}")
    if weights_license_spdx is not None and weights_license_spdx != expected:
        reasons.append(f"weights license {weights_license_spdx!r} != expected {expected!r}")

    passed = not reasons
    if not passed:
        issues.append(
            ValidationIssue(
                code="license_mismatch",
                field="license_check",
                message="; ".join(reasons),
            )
        )
    component_licenses = default_component_licenses(
        code_license_spdx=code_license_spdx,
        weights_license_spdx=weights_license_spdx,
    )
    if passed and code_license_spdx is not None and weights_license_spdx is not None:
        detail = (
            f"code/weights verified {expected}; bundled stable_audio recorded as "
            "stable-audio-community (non-blocking)"
        )
    elif reasons:
        detail = "; ".join(reasons)
    else:
        detail = "license check skipped (not required)"
    return LicenseCheckRecord(
        expected_spdx=expected,
        code_license_spdx=code_license_spdx,
        weights_license_spdx=weights_license_spdx,
        checked_sources=tuple(checked_sources),
        component_licenses=component_licenses,
        passed=passed,
        detail=detail,
    )


def validate_checkpoint_metadata(
    *,
    code_revision: str,
    weights_revision: str,
    preview_config: Mapping[str, Any],
    preview_index: Mapping[str, Any],
    available_shards: Sequence[str] | None = None,
    locally_verified_hashes: Mapping[str, str] | None = None,
    locally_verified_sizes: Mapping[str, int] | None = None,
    code_license_spdx: str | None = None,
    weights_license_spdx: str | None = None,
    license_sources: Sequence[str] = (),
    component_checks: Sequence[ComponentCheckRecord] = (),
    preview_dir: str | Path | None = None,
    inspect_shard_headers: bool = False,
    require_license: bool = True,
    spec: CheckpointIdentitySpec | None = None,
    raise_on_error: bool = True,
) -> CheckpointIdentityReport:
    """Validate MAGI-2 Preview revisions, config, index, shards, hashes, and licenses.

    Strictly metadata-only: never loads multi-GB weight tensors. Published reference
    hashes from ``spec`` are kept strictly separate from ``locally_verified_hashes``.
    """
    active_spec = spec if spec is not None else CheckpointIdentitySpec()
    issues: list[ValidationIssue] = []

    _validate_revisions(
        code_revision=code_revision,
        weights_revision=weights_revision,
        spec=active_spec,
        issues=issues,
    )
    _validate_preview_config(preview_config, active_spec, issues)
    indexed_shards, verified_shards, checked_keys = _validate_weight_index(
        preview_index,
        spec=active_spec,
        available_shards=available_shards,
        preview_dir=Path(preview_dir) if preview_dir is not None else None,
        inspect_shard_headers=inspect_shard_headers,
        issues=issues,
    )

    artifacts = active_spec.all_pinned_artifacts()
    published_map = active_spec.all_published_hashes()
    local_map = dict(locally_verified_hashes) if locally_verified_hashes is not None else {}
    local_size_map = dict(locally_verified_sizes) if locally_verified_sizes is not None else {}
    hash_entries = _evaluate_hashes(
        artifacts=artifacts,
        local_hashes=local_map,
        local_sizes=local_size_map,
        issues=issues,
    )
    license_record = _evaluate_license(
        code_license_spdx=code_license_spdx,
        weights_license_spdx=weights_license_spdx,
        checked_sources=license_sources,
        spec=active_spec,
        require_license=require_license,
        issues=issues,
    )

    if component_checks:
        comp_records = tuple(component_checks)
    else:
        comp_records = tuple(
            ComponentCheckRecord(
                component=comp,
                status="not_checked",
                expected_files=sum(1 for a in artifacts if a.component == comp),
                present_files=0,
                size_verified_files=0,
                hash_verified_files=sum(
                    1 for a in artifacts if a.component == comp and a.path in local_map
                ),
            )
            for comp in ALL_COMPONENTS
        )

    report = CheckpointIdentityReport(
        valid=(len(issues) == 0),
        model_id=active_spec.model_id,
        pinned_code_revision=active_spec.code_revision,
        observed_code_revision=code_revision,
        pinned_weights_revision=active_spec.weights_revision,
        observed_weights_revision=weights_revision,
        published_hashes=MappingProxyType(published_map),
        locally_verified_hashes=MappingProxyType(local_map),
        hash_entries=hash_entries,
        license_check=license_record,
        component_checks=comp_records,
        indexed_shards=indexed_shards,
        verified_shards=verified_shards,
        checked_weight_keys=checked_keys,
        issues=tuple(issues),
    )
    if raise_on_error and not report.valid:
        raise CheckpointIdentityError(report.issues)
    return report


def validate_local_checkpoint(
    *,
    code_dir: str | Path,
    weights_dir: str | Path,
    code_revision: str,
    weights_revision: str,
    components: Sequence[str] | None = None,
    inspect_shard_headers: bool = True,
    hash_weights: bool = False,
    spec: CheckpointIdentitySpec | None = None,
    raise_on_error: bool = True,
) -> CheckpointIdentityReport:
    """Validate a local SandAI checkout + HuggingFace weights directory (metadata-only).

    Checks all bundled components by default (or the explicit subset in ``components``,
    recording omitted components as ``not_checked``). Always verifies byte sizes of
    pinned shards/components and (when ``inspect_shard_headers=True``) safetensors
    header offsets, key sets, dtypes, and shapes. Full SHA-256 hashing of multi-GB
    weight shards is opt-in via ``hash_weights=True``; when ``False``, weight shard
    hashes are reported as ``published_only``.
    """
    active_spec = spec if spec is not None else CheckpointIdentitySpec()
    code_root = Path(code_dir)
    weights_root = Path(weights_dir)

    if components is None:
        selected_components = set(ALL_COMPONENTS)
    else:
        unknown = sorted(set(components) - set(ALL_COMPONENTS))
        if unknown:
            raise ValueError(
                f"unknown component(s): {unknown}; expected subset of {ALL_COMPONENTS}"
            )
        selected_components = set(components)

    config_path = code_root / "configs/magi2_preview.json"
    index_path = weights_root / "preview/model.safetensors.index.json"
    issues: list[ValidationIssue] = []

    preview_config: Any = {}
    if not config_path.is_file():
        issues.append(
            ValidationIssue(
                code="missing_config_file",
                field="configs/magi2_preview.json",
                message=f"config file not found at {config_path}",
            )
        )
    else:
        try:
            parsed_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
            issues.append(
                ValidationIssue(
                    code="invalid_config_json",
                    field="configs/magi2_preview.json",
                    message=f"failed to read/parse JSON: {exc}",
                )
            )
        else:
            if not isinstance(parsed_cfg, Mapping):
                issues.append(
                    ValidationIssue(
                        code="invalid_config_json",
                        field="configs/magi2_preview.json",
                        message=f"expected JSON object, got {type(parsed_cfg).__name__}",
                    )
                )
            else:
                preview_config = parsed_cfg

    preview_index: Any = {}
    if not index_path.is_file():
        issues.append(
            ValidationIssue(
                code="missing_index_file",
                field="preview/model.safetensors.index.json",
                message=f"safetensors index not found at {index_path}",
            )
        )
    else:
        try:
            parsed_idx = json.loads(index_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
            issues.append(
                ValidationIssue(
                    code="invalid_index_json",
                    field="preview/model.safetensors.index.json",
                    message=f"failed to read/parse JSON: {exc}",
                )
            )
        else:
            if not isinstance(parsed_idx, Mapping):
                issues.append(
                    ValidationIssue(
                        code="invalid_index_json",
                        field="preview/model.safetensors.index.json",
                        message=f"expected JSON object, got {type(parsed_idx).__name__}",
                    )
                )
            else:
                preview_index = parsed_idx

    artifacts = active_spec.all_pinned_artifacts()
    local_hashes: dict[str, str] = {}
    local_sizes: dict[str, int] = {}
    already_reported_missing = {i.field for i in issues}
    comp_stats: dict[str, dict[str, int]] = {
        comp: {
            "expected": 0,
            "present": 0,
            "size_ok": 0,
            "hash_ok": 0,
            "failed": 0,
        }
        for comp in ALL_COMPONENTS
    }

    for art in artifacts:
        stats = comp_stats[art.component]
        stats["expected"] += 1
        if art.component not in selected_components:
            continue
        file_path = (code_root / art.path) if art.repo == "code" else (weights_root / art.path)
        if not file_path.is_file():
            stats["failed"] += 1
            # Preview shards are also reported by _validate_weight_index; avoid duplicate issues.
            if art.path not in already_reported_missing and not (
                art.component == "preview" and art.is_weight_shard
            ):
                issues.append(
                    ValidationIssue(
                        code="missing_published_artifact",
                        field=art.path,
                        message=f"pinned {art.component} artifact not found at {file_path}",
                    )
                )
            continue

        stats["present"] += 1
        actual_size = file_path.stat().st_size
        local_sizes[art.path] = actual_size
        if art.size_bytes is not None:
            if actual_size == art.size_bytes:
                stats["size_ok"] += 1
            else:
                stats["failed"] += 1
                if not (art.component == "preview" and art.is_weight_shard):
                    issues.append(
                        ValidationIssue(
                            code="file_size_mismatch",
                            field=art.path,
                            message=(
                                f"{art.component} artifact size {actual_size} bytes does not "
                                f"match pinned size {art.size_bytes} bytes"
                            ),
                        )
                    )

        # Always hash small metadata/code files; only hash multi-GB weight shards if opted in.
        if (not art.is_weight_shard) or hash_weights:
            digest = sha256_file(file_path)
            local_hashes[art.path] = digest
            if digest == art.sha256:
                stats["hash_ok"] += 1
            else:
                stats["failed"] += 1

    comp_records = tuple(
        ComponentCheckRecord(
            component=comp,
            status=(
                "not_checked"
                if comp not in selected_components
                else ("failed" if comp_stats[comp]["failed"] > 0 else "verified")
            ),
            expected_files=comp_stats[comp]["expected"],
            present_files=comp_stats[comp]["present"],
            size_verified_files=comp_stats[comp]["size_ok"],
            hash_verified_files=comp_stats[comp]["hash_ok"],
        )
        for comp in ALL_COMPONENTS
    )

    code_license_spdx: str | None = None
    weights_license_spdx: str | None = None
    license_sources: list[str] = []
    license_file = code_root / "LICENSE"
    if license_file.is_file():
        license_sources.append("code:LICENSE")
        code_license_spdx = detect_license_spdx_from_text(
            license_file.read_text(encoding="utf-8", errors="replace")
        )
    readme_file = weights_root / "README.md"
    if readme_file.is_file():
        license_sources.append("weights:README.md")
        weights_license_spdx = detect_license_spdx_from_text(
            readme_file.read_text(encoding="utf-8", errors="replace")
        )

    sub = validate_checkpoint_metadata(
        code_revision=code_revision,
        weights_revision=weights_revision,
        preview_config=preview_config,
        preview_index=preview_index,
        locally_verified_hashes=local_hashes,
        locally_verified_sizes=local_sizes,
        code_license_spdx=code_license_spdx,
        weights_license_spdx=weights_license_spdx,
        license_sources=license_sources,
        component_checks=comp_records,
        preview_dir=weights_root / "preview" if "preview" in selected_components else None,
        inspect_shard_headers=inspect_shard_headers,
        spec=active_spec,
        raise_on_error=False,
    )

    # Mark preview component failed if shard header/index checks produced issues.
    preview_failed = any(
        i.field.startswith("preview/") or i.field.startswith("index") for i in sub.issues
    )
    final_comp_records = tuple(
        (
            ComponentCheckRecord(
                component=rec.component,
                status="failed",
                expected_files=rec.expected_files,
                present_files=rec.present_files,
                size_verified_files=rec.size_verified_files,
                hash_verified_files=rec.hash_verified_files,
            )
            if (rec.component == "preview" and preview_failed and rec.status != "not_checked")
            else rec
        )
        for rec in sub.component_checks
    )

    combined = tuple(issues) + sub.issues
    report = CheckpointIdentityReport(
        valid=(len(combined) == 0),
        model_id=sub.model_id,
        pinned_code_revision=sub.pinned_code_revision,
        observed_code_revision=sub.observed_code_revision,
        pinned_weights_revision=sub.pinned_weights_revision,
        observed_weights_revision=sub.observed_weights_revision,
        published_hashes=sub.published_hashes,
        locally_verified_hashes=sub.locally_verified_hashes,
        hash_entries=sub.hash_entries,
        license_check=sub.license_check,
        component_checks=final_comp_records,
        indexed_shards=sub.indexed_shards,
        verified_shards=sub.verified_shards,
        checked_weight_keys=sub.checked_weight_keys,
        issues=combined,
    )
    if raise_on_error and not report.valid:
        raise CheckpointIdentityError(combined)
    return report


# ---------------------------------------------------------------------------
# MAGI-2 (482B) pinned identity, ownership map, digest tool & fixtures
# (RFC #1654 row 01 — checkpoint_identity)
# ---------------------------------------------------------------------------

MAGI2_482B_MODEL_ID = "magi2-482b"
MAGI2_482B_CODE_REPO = "https://github.com/SandAI-org/MAGI-2"
MAGI2_482B_CODE_REVISION = "bb7cae9e853e"
MAGI2_482B_WEIGHTS_REPO = "sand-ai/MAGI-2"
MAGI2_482B_WEIGHTS_REVISION = "43a3c128df8df62625dde2742306ce401c3cef34"
MAGI2_482B_EXPECTED_LICENSE_ID = "MAGI Model Community License Agreement v1.0"
MAGI2_482B_COPYRIGHT_LINE = "Copyright © 2026 SANDAI PTE. LIMITED."

MAGI2_482B_NUM_LAYERS = 40
MAGI2_482B_MM_LAYERS: tuple[int, ...] = (0, 1, 38, 39)
MAGI2_482B_MOE_LAYERS: tuple[int, ...] = tuple(range(2, 38))
MAGI2_482B_NUM_SHARDS = 41
MAGI2_482B_NUM_WEIGHT_KEYS = 856
# Payload bytes reported by model.safetensors.index.json metadata.total_size (excludes headers).
MAGI2_482B_TOTAL_SIZE_BYTES = 965086119424
# Total on-disk bytes across all 41 safetensors shard files (payload + headers).
MAGI2_482B_TOTAL_SHARD_FILE_BYTES = 965086216176

# Locally computed SHA-256 and exact byte sizes of the small metadata files
# fetched from sand-ai/MAGI-2 @ 43a3c128df8df62625dde2742306ce401c3cef34.
MAGI2_482B_PUBLISHED_METADATA_FILES: Mapping[str, tuple[int, str]] = MappingProxyType(
    {
        "LICENSE": (25277, "c00b2ca0614dfd10165748d87413e9c9fabf2675a17f5ffdb4651f6beb459616"),
        "NOTICE": (10186, "5393a1cec9500eb22ad139e1afaa8aa385286247438d76f1f43a0f87bf9d02c4"),
        "README.md": (4473, "ff34837c33d83b1c290584f2a222475ed5dfb8b32eafa1eaecb23d2c9ae23381"),
        "model.safetensors.index.json": (
            70790,
            "9a10c0bb5fc9893bfae40dce971632261c4e367a4c229ae6131db92abe13db7c",
        ),
    }
)

# Published (size_bytes, lfs_sha256) from HF API at revision 43a3c128.
# Multi-GB shards remain published_only until hashed locally.
MAGI2_482B_PUBLISHED_EXTRA_ARTIFACTS: Mapping[str, tuple[int, str]] = MappingProxyType(
    {
        "audio_latent_stats.safetensors": (
            672,
            "5a8b278f115f7dc8e4ef2a3a6b3e49037e380383d6c8f2d9e715eaa44098ff2d",
        ),
    }
)

MAGI2_482B_PUBLISHED_SHARDS: Mapping[str, tuple[int, str]] = MappingProxyType(
    {
        "model-00001-of-00041.safetensors": (
            525632368,
            "71c00972272b8f7b0265216e2f48e9947ca7a6f970ef94448f4fdb435c3a8286",
        ),
        "model-00002-of-00041.safetensors": (
            2510443448,
            "56e4450beb8f4b3e6557d8bd791945977d178065ef368b8be893febd6e49dd44",
        ),
        "model-00003-of-00041.safetensors": (
            2510443448,
            "ab03c6a54ce9eb0d812ff8899c60be8b12219daeeb2d82be00bcb0ce30c785d2",
        ),
        "model-00004-of-00041.safetensors": (
            26514411376,
            "04f2eaf18f97c4c8f2812b36354095e8fa98287ef6e96fdb206c07747e128709",
        ),
        "model-00005-of-00041.safetensors": (
            26514411376,
            "0a5f044267f808db5f14473050cf8f856d6c700cde36bbb0c3dbce2277149175",
        ),
        "model-00006-of-00041.safetensors": (
            26514411376,
            "7b43ba237ab4187a99dc86a5dabda735d11e0256388bf51088522c457b97934f",
        ),
        "model-00007-of-00041.safetensors": (
            26514411376,
            "9c04e9a0fdd57656f9d47529aa05c134e7896b55665a8ba36f4b346ddbc8aaa0",
        ),
        "model-00008-of-00041.safetensors": (
            26514411376,
            "d09839330c5fbab6847e19f74fa948dda2ad8596eff7c05b9a45af7b070f15bd",
        ),
        "model-00009-of-00041.safetensors": (
            26514411376,
            "34082e2f55554952edeff8e8549715be8bad502c456a405e8758140207fe4806",
        ),
        "model-00010-of-00041.safetensors": (
            26514411376,
            "0c29b43ab3ab784b322f96bcbaf8fb04be6a9dd92ba2a768dc7554af227c7d54",
        ),
        "model-00011-of-00041.safetensors": (
            26514411376,
            "cde35e53667d7efe4b6a958328beb6bb0661e234c53d873dd586b2be5c49144c",
        ),
        "model-00012-of-00041.safetensors": (
            26514411392,
            "629654ccef9d9107b43268e277e52f08415903d72db8f0dc929d4ae930655976",
        ),
        "model-00013-of-00041.safetensors": (
            26514411392,
            "1f4832f902685b11b845109c0856e438cd230f6b5264cb5fc7dde656310ab586",
        ),
        "model-00014-of-00041.safetensors": (
            26514411392,
            "2c2241b0468e85f2427a5bc2aabf23c8b6daac3118a5c1d3affd316f57f7ef67",
        ),
        "model-00015-of-00041.safetensors": (
            26514411392,
            "48c00ba3a4b4f77e1145813ca1573461d38539c56207093c58855d2c11b17690",
        ),
        "model-00016-of-00041.safetensors": (
            26514411392,
            "a808564fad90e83eec7d7103c4c16b468904c374f34df1576039a8296f549468",
        ),
        "model-00017-of-00041.safetensors": (
            26514411392,
            "98a5b20caf857903a7b1fd20e7bd28b30b0d33af8de3ab45140cf65616173f96",
        ),
        "model-00018-of-00041.safetensors": (
            26514411392,
            "6e4947d31e61bbfa9882243f03f69cde78bc75e33825b932a58f7d3b4d6add3a",
        ),
        "model-00019-of-00041.safetensors": (
            26514411392,
            "898e45d1a66284954d54ea61f69affadc95fe4d4e3ffb8aa71c88fa1befefa1b",
        ),
        "model-00020-of-00041.safetensors": (
            26514411392,
            "5771d09ee9f698542cc10bba91be0e9ab9e39e5147306fefa46784e44f857335",
        ),
        "model-00021-of-00041.safetensors": (
            26514411392,
            "b1d898892957d5fb2d41a98f66772f713afb34f7ef156d2392b9e1ff41a8cfa5",
        ),
        "model-00022-of-00041.safetensors": (
            26514411392,
            "99b7c099ba880f398b4f243425eefda00ba463722efa4ef76f02ac7abc57a260",
        ),
        "model-00023-of-00041.safetensors": (
            26514411392,
            "8b07f43d1b7b166004baec297066a7e811a709875f5944e7d9a941b29c6688d9",
        ),
        "model-00024-of-00041.safetensors": (
            26514411392,
            "a70085eda57673121a92edbb3bffde413a82aa2c628e309850311921ceaaaffb",
        ),
        "model-00025-of-00041.safetensors": (
            26514411392,
            "361aa59887556ffdb649e99ace15b57c09adc1bdf6d3a6e216b8128315c77c3a",
        ),
        "model-00026-of-00041.safetensors": (
            26514411392,
            "48ddd05b2fbf096b0bcc176ff95aab3728f09771e0e4941da8bc6eb69760f6b1",
        ),
        "model-00027-of-00041.safetensors": (
            26514411392,
            "527b4d12a632be01990194ca8c03e46b76474add159a93a4f768801b97c9407b",
        ),
        "model-00028-of-00041.safetensors": (
            26514411392,
            "767f682965e4067b2e8a515217c3b3a870a75ee35a751be4d2cb0e9eb9ded5f8",
        ),
        "model-00029-of-00041.safetensors": (
            26514411392,
            "d8d5dcd568d4411206dceb541becf106a4885d682e7aa12f4e8ab6ed9401fedc",
        ),
        "model-00030-of-00041.safetensors": (
            26514411392,
            "60364fcc30597132093d448cf7fc2429caf947e9f40af8563eda747f8a21407d",
        ),
        "model-00031-of-00041.safetensors": (
            26514411392,
            "3d44cdebac3e6212b205c613af28e5cf5805d5a3b6c92b87442304d3b91f6bd0",
        ),
        "model-00032-of-00041.safetensors": (
            26514411392,
            "b6bc2bc09909508e150d5e2d0735e384179c2be4db2a5afc257deef56372b1c0",
        ),
        "model-00033-of-00041.safetensors": (
            26514411392,
            "2d557bf8135deb47c95eac2e9a8e6b0565f1ddf586d7967ce5cf7b4c443aaf67",
        ),
        "model-00034-of-00041.safetensors": (
            26514411392,
            "a4342e8a80fdea9d70f7b2550d28e2231d54bed73d2e5b48d55c273c3b736b56",
        ),
        "model-00035-of-00041.safetensors": (
            26514411392,
            "91db5ad66821ee42644fb62b30c740194f564a9ab0b66386fe9cac142d2acbfe",
        ),
        "model-00036-of-00041.safetensors": (
            26514411392,
            "277cbe7d3608cb8fefd94181d2d9adf8a2c19a18b509a6b0ecb3571b4ed5bfdd",
        ),
        "model-00037-of-00041.safetensors": (
            26514411392,
            "96c2db6077dc33bec1ad78114843ccc357b7068d2b198e2b26d91d96eb6f3ee6",
        ),
        "model-00038-of-00041.safetensors": (
            26514411392,
            "39fd36d720abdf9a02aea2331736c9727eb9833d94ca9bf129d67dc76b21d17a",
        ),
        "model-00039-of-00041.safetensors": (
            26514411392,
            "582f63f0738be07971efbc7338d9945cdf0e8e0da9896dd60f567d00278e6422",
        ),
        "model-00040-of-00041.safetensors": (
            2510443464,
            "96dd022fc6e11f237ce0857c3b911c34f3fa194a71132631689aa30ae4aea076",
        ),
        "model-00041-of-00041.safetensors": (
            2510443464,
            "8c7d0943572c5342144c823095bfa9393d6b8f3f92b4a91c512c17cce64a1d31",
        ),
    }
)

# Canonical dtype and shape for all 856 tensors, verified via HTTP Range requests
# against the safetensors JSON headers at revision 43a3c128.
MAGI2_482B_ROOT_TENSOR_SPECS: Mapping[str, tuple[str, tuple[int, ...]]] = MappingProxyType(
    {
        "post_adapter.final_linear_audio.weight": ("F32", (64, 24576)),
        "post_adapter.final_linear_video.weight": ("F32", (48, 24576)),
        "pre_adapter.audio_embedder.bias": ("F32", (24576,)),
        "pre_adapter.audio_embedder.weight": ("F32", (24576, 64)),
        "pre_adapter.text_embedder.bias": ("F32", (24576,)),
        "pre_adapter.text_embedder.weight": ("F32", (24576, 5120)),
        "pre_adapter.video_embedder.bias": ("F32", (24576,)),
        "pre_adapter.video_embedder.weight": ("F32", (24576, 48)),
    }
)

MAGI2_482B_DENSE_LAYER_TENSOR_SPECS: Mapping[str, tuple[str, tuple[int, ...]]] = MappingProxyType(
    {
        "attention.k_norm.weight": ("F32", (384,)),
        "attention.linear_g.weight": ("F32", (192, 6144)),
        "attention.linear_proj.weight": ("BF16", (18432, 8192)),
        "attention.linear_qkv.weight": ("BF16", (30720, 6144)),
        "attention.pre_norm.weight": ("F32", (18432,)),
        "attention.q_norm.weight": ("F32", (384,)),
        "attention.sinks": ("F32", (64,)),
        "mhc_attn.bias": ("F32", (24,)),
        "mhc_attn.proj.weight": ("F32", (72, 24576)),
        "mhc_mlp.bias": ("F32", (24,)),
        "mhc_mlp.proj.weight": ("F32", (72, 24576)),
        "mlp.down_proj.weight": ("BF16", (18432, 16384)),
        "mlp.gate_up_proj.weight": ("BF16", (98304, 6144)),
        "mlp.pre_norm.weight": ("F32", (18432,)),
    }
)

MAGI2_482B_MOE_LAYER_TENSOR_SPECS: Mapping[str, tuple[str, tuple[int, ...]]] = MappingProxyType(
    {
        "attention.k_norm.weight": ("F32", (128,)),
        "attention.linear_g.weight": ("F32", (64, 6144)),
        "attention.linear_proj.weight": ("BF16", (6144, 8192)),
        "attention.linear_qkv.weight": ("BF16", (10240, 6144)),
        "attention.pre_norm.weight": ("F32", (6144,)),
        "attention.q_norm.weight": ("F32", (128,)),
        "attention.sinks": ("F32", (64,)),
        "mhc_attn.bias": ("F32", (24,)),
        "mhc_attn.proj.weight": ("F32", (24, 24576)),
        "mhc_mlp.bias": ("F32", (24,)),
        "mhc_mlp.proj.weight": ("F32", (24, 24576)),
        "mlp.merge_linear.weight": ("BF16", (6144, 8192)),
        "mlp.modality_down_proj.weight": ("BF16", (18432, 2048)),
        "mlp.modality_gate_up_proj.weight": ("BF16", (12288, 6144)),
        "mlp.moe_mlp.W_down": ("BF16", (4096, 512, 2048)),
        "mlp.moe_mlp.W_gate_up": ("BF16", (4096, 4096, 512)),
        "mlp.moe_mlp.router.expert_bias": ("F32", (4096,)),
        "mlp.moe_mlp.router.weight": ("F32", (4096, 512)),
        "mlp.pre_norm.weight": ("F32", (18432,)),
        "mlp.shared_down_proj.weight": ("BF16", (6144, 2048)),
        "mlp.shared_gate_up_proj.weight": ("BF16", (4096, 6144)),
        "mlp.split_linear.weight": ("BF16", (8192, 6144)),
    }
)

# Exact 1-to-1 owner row mapping from RFC #1654 §4.
# Root tensors map by full key; layer tensors map by suffix after `block.layers.{i}.`.
MAGI2_482B_ROOT_OWNER_ROWS: Mapping[str, int] = MappingProxyType(
    {key: 7 for key in MAGI2_482B_ROOT_TENSOR_SPECS}
)
MAGI2_482B_LAYER_SUFFIX_OWNER_ROWS: Mapping[str, int] = MappingProxyType(
    {
        "attention.pre_norm.weight": 8,
        "attention.q_norm.weight": 8,
        "attention.k_norm.weight": 8,
        "mlp.pre_norm.weight": 8,
        "attention.linear_qkv.weight": 9,
        "attention.linear_proj.weight": 9,
        "mlp.gate_up_proj.weight": 9,
        "mlp.down_proj.weight": 9,
        "mlp.split_linear.weight": 9,
        "mlp.merge_linear.weight": 9,
        "mlp.shared_gate_up_proj.weight": 9,
        "mlp.shared_down_proj.weight": 9,
        "mlp.modality_gate_up_proj.weight": 9,
        "mlp.modality_down_proj.weight": 9,
        "mhc_attn.bias": 11,
        "mhc_attn.proj.weight": 11,
        "mhc_mlp.bias": 11,
        "mhc_mlp.proj.weight": 11,
        "attention.sinks": 12,
        "attention.linear_g.weight": 13,
        "mlp.moe_mlp.router.weight": 14,
        "mlp.moe_mlp.router.expert_bias": 14,
        "mlp.moe_mlp.W_gate_up": 15,
        "mlp.moe_mlp.W_down": 15,
    }
)


# Maps safetensors header dtype tokens to the torch dtype names used by evidence.tensor_digest().
_SAFETENSORS_TO_TORCH_DTYPE_NAME: Mapping[str, str] = MappingProxyType(
    {
        "BOOL": "bool",
        "U8": "uint8",
        "I8": "int8",
        "I16": "int16",
        "I32": "int32",
        "I64": "int64",
        "F16": "float16",
        "BF16": "bfloat16",
        "F32": "float32",
        "F64": "float64",
    }
)


@dataclass(frozen=True)
class CheckpointTensorDigest:
    """Deterministic SHA-256 digest matching ``evidence.tensor_digest`` per tensor."""

    overall_digest: str
    per_tensor_digests: Mapping[str, str]
    tensor_count: int
    total_bytes: int


def expected_magi2_482b_weight_keys() -> frozenset[str]:
    """Return the exact canonical 856-key MAGI-2 (482B) safetensors manifest."""
    keys: set[str] = set(MAGI2_482B_ROOT_TENSOR_SPECS)
    mm_set = set(MAGI2_482B_MM_LAYERS)
    for layer_idx in range(MAGI2_482B_NUM_LAYERS):
        specs = (
            MAGI2_482B_DENSE_LAYER_TENSOR_SPECS
            if layer_idx in mm_set
            else MAGI2_482B_MOE_LAYER_TENSOR_SPECS
        )
        prefix = f"block.layers.{layer_idx}."
        keys.update(prefix + suffix for suffix in specs)
    return frozenset(keys)


def expected_magi2_482b_tensor_spec(key: str) -> tuple[str, tuple[int, ...]] | None:
    """Return ``(dtype, shape)`` for a canonical 482B tensor key, or ``None``."""
    if key in MAGI2_482B_ROOT_TENSOR_SPECS:
        return MAGI2_482B_ROOT_TENSOR_SPECS[key]
    m = _LAYER_KEY_RE.match(key)
    if not m:
        return None
    layer_idx = int(m.group(1))
    suffix = m.group(2)
    if layer_idx in MAGI2_482B_MM_LAYERS:
        return MAGI2_482B_DENSE_LAYER_TENSOR_SPECS.get(suffix)
    if layer_idx in MAGI2_482B_MOE_LAYERS:
        return MAGI2_482B_MOE_LAYER_TENSOR_SPECS.get(suffix)
    return None


def magi2_482b_tensor_owner_row(key: str) -> int | None:
    """Return the single RFC #1654 owner row number for a 482B tensor key."""
    if expected_magi2_482b_tensor_spec(key) is None:
        return None
    if key in MAGI2_482B_ROOT_OWNER_ROWS:
        return MAGI2_482B_ROOT_OWNER_ROWS[key]
    m = _LAYER_KEY_RE.match(key)
    if not m:
        return None
    return MAGI2_482B_LAYER_SUFFIX_OWNER_ROWS.get(m.group(2))


def validate_magi2_482b_tensor_ownership(
    keys: Sequence[str] | frozenset[str] | None = None,
    *,
    active_rows: Sequence[int] | frozenset[int] | None = None,
) -> tuple[dict[str, int], tuple[str, ...]]:
    """Map every key to exactly one active RFC #1654 owner row.

    Returns ``(owner_map, unowned_keys)`` where ``unowned_keys`` is sorted.
    When ``active_rows`` excludes a row (for example, omitting row ``11``), all of
    that row's tensors are returned in ``unowned_keys``.
    """
    target_keys = sorted(expected_magi2_482b_weight_keys() if keys is None else keys)
    allowed_rows = set(active_rows) if active_rows is not None else None
    owner_map: dict[str, int] = {}
    unowned: list[str] = []
    for key in target_keys:
        row = magi2_482b_tensor_owner_row(key)
        if row is None or (allowed_rows is not None and row not in allowed_rows):
            unowned.append(key)
        else:
            owner_map[key] = row
    return owner_map, tuple(unowned)


def detect_magi2_482b_license(text: str) -> bool:
    """Return True if text identifies the MAGI Model Community License Agreement."""
    normalized = " ".join(text.split()).lower()
    return "magi model community license agreement" in normalized


def compute_checkpoint_tensor_digest(
    checkpoint_dir: str | Path,
    *,
    keys: Sequence[str] | None = None,
    chunk_size: int = 1024 * 1024,
) -> CheckpointTensorDigest:
    """Stream-hash raw tensor bytes in checkpoint dtypes, one shard at a time.

    Reads ``model.safetensors.index.json`` when present, otherwise ``model.safetensors``.
    Computes a deterministic SHA-256 per tensor over its raw file bytes and combines
    them in sorted key order into ``overall_digest``.
    """
    root = Path(checkpoint_dir)
    index_path = root / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map: dict[str, str] = dict(index_data["weight_map"])
    else:
        single_path = root / "model.safetensors"
        header, _, _ = _read_safetensors_header_with_sizes(single_path)
        weight_map = {k: "model.safetensors" for k in header if k != "__metadata__"}

    selected = set(weight_map) if keys is None else set(keys)
    by_shard: dict[str, list[str]] = {}
    for key in sorted(selected):
        if key not in weight_map:
            raise KeyError(f"tensor key {key!r} not found in checkpoint index")
        shard_name = weight_map[key]
        if shard_name != "model.safetensors" and (
            not _is_safe_relative_shard_name(shard_name) or not _SHARD_NAME_RE.match(shard_name)
        ):
            raise ValueError(f"unsafe or invalid shard filename {shard_name!r} for key {key!r}")
        by_shard.setdefault(shard_name, []).append(key)

    per_tensor: dict[str, str] = {}
    total_bytes = 0
    for shard_name in sorted(by_shard):
        shard_path = root / shard_name
        header, header_len, file_size = _read_safetensors_header_with_sizes(shard_path)
        data_start = 8 + header_len
        with shard_path.open("rb") as fh:
            for key in sorted(by_shard[shard_name]):
                entry = header[key]
                st_dtype = entry["dtype"]
                if st_dtype not in _SAFETENSORS_TO_TORCH_DTYPE_NAME:
                    raise ValueError(
                        f"unsupported safetensors dtype {st_dtype!r} for {shard_name}[{key!r}]"
                    )
                dtype_name = _SAFETENSORS_TO_TORCH_DTYPE_NAME[st_dtype]
                shape = tuple(int(dim) for dim in entry["shape"])
                start_off, end_off = entry["data_offsets"]
                abs_start = data_start + start_off
                abs_end = data_start + end_off
                if start_off < 0 or end_off < start_off or abs_end > file_size:
                    raise ValueError(
                        f"invalid data_offsets [{start_off}, {end_off}] for {shard_name}[{key!r}]"
                    )
                expected_nbytes = math.prod(shape) * _SAFETENSORS_DTYPE_BYTES[st_dtype]
                if end_off - start_off != expected_nbytes:
                    raise ValueError(
                        f"byte span {end_off - start_off} does not match expected "
                        f"{expected_nbytes} bytes for {shard_name}[{key!r}] "
                        f"({st_dtype}{list(shape)})"
                    )
                fh.seek(abs_start)
                remaining = abs_end - abs_start
                total_bytes += remaining
                # Match rl_engine.models.magi2.evidence.tensor_digest() header exactly.
                hasher = hashlib.sha256(f"{dtype_name}|{shape}|contiguous|".encode("utf-8"))
                while remaining > 0:
                    chunk = fh.read(min(chunk_size, remaining))
                    if not chunk:
                        raise ValueError(f"unexpected EOF reading {shard_name}[{key!r}]")
                    hasher.update(chunk)
                    remaining -= len(chunk)
                per_tensor[key] = hasher.hexdigest()

    overall = hashlib.sha256()
    for key in sorted(per_tensor):
        overall.update(key.encode("utf-8"))
        overall.update(b"\0")
        overall.update(per_tensor[key].encode("ascii"))
        overall.update(b"\n")

    return CheckpointTensorDigest(
        overall_digest=overall.hexdigest(),
        per_tensor_digests=MappingProxyType(dict(sorted(per_tensor.items()))),
        tensor_count=len(per_tensor),
        total_bytes=total_bytes,
    )


def validate_magi2_482b_checkpoint(
    weights_dir: str | Path,
    *,
    weights_revision: str = MAGI2_482B_WEIGHTS_REVISION,
    active_rows: Sequence[int] | frozenset[int] | None = None,
    inspect_shard_headers: bool = True,
    hash_weights: bool = False,
) -> tuple[bool, tuple[ValidationIssue, ...]]:
    """Validate a local MAGI-2 (482B) checkpoint directory against RFC #1654 row 01.

    Rejects Preview checkpoints, missing shards, size mismatches, missing/wrong
    LICENSE or NOTICE files, unowned tensors, and tensor dtype/shape mismatches.
    With the default ``hash_weights=False``, shard weight payloads are not hashed,
    so a checkpoint with valid headers and zeroed weight bytes passes unless
    ``hash_weights=True`` is specified.
    """
    root = Path(weights_dir)
    issues: list[ValidationIssue] = []

    if weights_revision != MAGI2_482B_WEIGHTS_REVISION:
        issues.append(
            ValidationIssue(
                code="weights_revision_mismatch",
                field="weights_revision",
                message=f"expected {MAGI2_482B_WEIGHTS_REVISION!r}, got {weights_revision!r}",
            )
        )

    # Check LICENSE, NOTICE, README.md against pinned sizes/SHA-256 and required text.
    for meta_name in ("LICENSE", "NOTICE", "README.md"):
        meta_path = root / meta_name
        expected_size, expected_sha = MAGI2_482B_PUBLISHED_METADATA_FILES[meta_name]
        if not meta_path.is_file():
            issues.append(
                ValidationIssue(
                    f"missing_{meta_name.split('.')[0].lower()}",
                    meta_name,
                    f"{meta_name} not found at {meta_path}",
                )
            )
            continue
        raw_text = meta_path.read_text(encoding="utf-8", errors="replace")
        if meta_name == "LICENSE" and not detect_magi2_482b_license(raw_text):
            issues.append(
                ValidationIssue(
                    "license_mismatch",
                    "LICENSE",
                    "LICENSE does not identify the MAGI Model Community License Agreement",
                )
            )
        if meta_name == "NOTICE" and MAGI2_482B_COPYRIGHT_LINE not in raw_text:
            issues.append(
                ValidationIssue(
                    "notice_mismatch",
                    "NOTICE",
                    f"NOTICE is missing required copyright line {MAGI2_482B_COPYRIGHT_LINE!r}",
                )
            )
        actual_meta_size = meta_path.stat().st_size
        if actual_meta_size != expected_size:
            issues.append(
                ValidationIssue(
                    "file_size_mismatch",
                    meta_name,
                    f"size {actual_meta_size} bytes does not match pinned {expected_size} bytes",
                )
            )
        elif sha256_file(meta_path) != expected_sha:
            issues.append(
                ValidationIssue(
                    "sha256_mismatch",
                    meta_name,
                    f"SHA-256 mismatch for {meta_name!r}",
                )
            )

    # Check pinned extra artifacts (e.g. audio_latent_stats.safetensors).
    for extra_name, (expected_size, expected_sha) in sorted(
        MAGI2_482B_PUBLISHED_EXTRA_ARTIFACTS.items()
    ):
        extra_path = root / extra_name
        if not extra_path.is_file():
            issues.append(
                ValidationIssue(
                    "missing_extra_artifact",
                    extra_name,
                    f"expected extra artifact {extra_name!r} is missing",
                )
            )
            continue
        actual_size = extra_path.stat().st_size
        if actual_size != expected_size:
            issues.append(
                ValidationIssue(
                    "file_size_mismatch",
                    extra_name,
                    f"size {actual_size} bytes does not match pinned {expected_size} bytes",
                )
            )
        elif sha256_file(extra_path) != expected_sha:
            issues.append(
                ValidationIssue(
                    "sha256_mismatch",
                    extra_name,
                    f"SHA-256 mismatch for extra artifact {extra_name!r}",
                )
            )

    # Reject Preview checkpoints explicitly.
    if (root / "preview" / "model.safetensors.index.json").is_file():
        issues.append(
            ValidationIssue(
                "preview_checkpoint_rejected",
                "preview/",
                "MAGI-2 Preview checkpoint is not valid for the 482B contract",
            )
        )

    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        issues.append(
            ValidationIssue(
                "missing_index_file",
                "model.safetensors.index.json",
                f"index not found at {index_path}",
            )
        )
        return False, tuple(issues)

    exp_idx_size, exp_idx_sha = MAGI2_482B_PUBLISHED_METADATA_FILES["model.safetensors.index.json"]
    actual_idx_size = index_path.stat().st_size
    if actual_idx_size != exp_idx_size:
        issues.append(
            ValidationIssue(
                "file_size_mismatch",
                "model.safetensors.index.json",
                f"size {actual_idx_size} bytes does not match pinned {exp_idx_size} bytes",
            )
        )
    elif sha256_file(index_path) != exp_idx_sha:
        issues.append(
            ValidationIssue(
                "sha256_mismatch",
                "model.safetensors.index.json",
                "SHA-256 mismatch for 'model.safetensors.index.json'",
            )
        )

    try:
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError, OSError) as exc:
        issues.append(
            ValidationIssue(
                "invalid_index_file",
                "model.safetensors.index.json",
                f"failed to parse index JSON: {exc}",
            )
        )
        return False, tuple(issues)
    if not isinstance(index_data, Mapping):
        issues.append(
            ValidationIssue(
                "invalid_index_file",
                "model.safetensors.index.json",
                f"expected JSON object, got {type(index_data).__name__}",
            )
        )
        return False, tuple(issues)
    index_meta = index_data.get("metadata")
    total_size_meta = index_meta.get("total_size") if isinstance(index_meta, Mapping) else None
    if total_size_meta != MAGI2_482B_TOTAL_SIZE_BYTES:
        issues.append(
            ValidationIssue(
                "total_size_mismatch",
                "metadata.total_size",
                f"expected {MAGI2_482B_TOTAL_SIZE_BYTES}, got {total_size_meta!r}",
            )
        )

    raw_weight_map = index_data.get("weight_map")
    if not isinstance(raw_weight_map, Mapping):
        issues.append(
            ValidationIssue(
                "invalid_index_file",
                "weight_map",
                f"expected JSON object for weight_map, got {type(raw_weight_map).__name__}",
            )
        )
        return False, tuple(issues)
    weight_map: Mapping[str, str] = raw_weight_map
    expected_keys = expected_magi2_482b_weight_keys()
    actual_keys = frozenset(weight_map.keys())

    missing_keys = sorted(expected_keys - actual_keys)
    if missing_keys:
        issues.append(
            ValidationIssue(
                "missing_weight_key",
                "weight_map",
                f"missing {len(missing_keys)} expected 482B tensor(s): {missing_keys[:5]}",
            )
        )
    extra_keys = sorted(actual_keys - expected_keys)
    if extra_keys:
        issues.append(
            ValidationIssue(
                "unexpected_weight_key",
                "weight_map",
                f"found {len(extra_keys)} unexpected tensor(s): {extra_keys[:5]}",
            )
        )

    _, unowned = validate_magi2_482b_tensor_ownership(
        actual_keys & expected_keys, active_rows=active_rows
    )
    if unowned:
        issues.append(
            ValidationIssue(
                "unowned_tensor",
                "ownership",
                f"{len(unowned)} tensor(s) have no active owner row: {list(unowned[:5])}",
            )
        )

    keys_by_shard: dict[str, set[str]] = {}
    unsafe_shards: set[str] = set()
    for key, shard_name in weight_map.items():
        if (
            not isinstance(shard_name, str)
            or not _is_safe_relative_shard_name(shard_name)
            or not _SHARD_NAME_RE.match(shard_name)
        ):
            shard_token = shard_name if isinstance(shard_name, str) else repr(shard_name)
            if shard_token not in unsafe_shards:
                unsafe_shards.add(shard_token)
                issues.append(
                    ValidationIssue(
                        "invalid_shard_name",
                        shard_token,
                        f"unsafe or invalid shard filename {shard_name!r}",
                    )
                )
            continue
        keys_by_shard.setdefault(shard_name, set()).add(key)

    referenced_shards = set(keys_by_shard.keys())
    for shard_name, (expected_size, expected_sha) in sorted(MAGI2_482B_PUBLISHED_SHARDS.items()):
        shard_path = root / shard_name
        if shard_name not in referenced_shards or not shard_path.is_file():
            issues.append(
                ValidationIssue(
                    "missing_shard",
                    shard_name,
                    f"expected shard {shard_name!r} is missing",
                )
            )
            continue
        actual_size = shard_path.stat().st_size
        if actual_size != expected_size:
            issues.append(
                ValidationIssue(
                    "file_size_mismatch",
                    shard_name,
                    f"size {actual_size} bytes does not match pinned {expected_size} bytes",
                )
            )
        if (
            hash_weights
            and actual_size == expected_size
            and sha256_file(shard_path) != expected_sha
        ):
            issues.append(
                ValidationIssue(
                    "sha256_mismatch",
                    shard_name,
                    f"SHA-256 mismatch for shard {shard_name!r}",
                )
            )

    if inspect_shard_headers:
        for shard_name in sorted(referenced_shards):
            shard_path = root / shard_name
            if not shard_path.is_file():
                continue
            try:
                header, header_len, file_size = _read_safetensors_header_with_sizes(shard_path)
            except (ValueError, OSError) as exc:
                issues.append(
                    ValidationIssue(
                        "invalid_shard_header",
                        shard_name,
                        f"failed to read safetensors header: {exc}",
                    )
                )
                continue
            header_keys = {k for k in header if k != "__metadata__"}
            expected_shard_keys = keys_by_shard[shard_name]
            missing_in_header = sorted(expected_shard_keys - header_keys)
            if missing_in_header:
                issues.append(
                    ValidationIssue(
                        "missing_shard_tensor",
                        shard_name,
                        f"shard header missing {len(missing_in_header)} indexed tensor(s): "
                        f"{missing_in_header[:5]}",
                    )
                )
            extra_in_header = sorted(header_keys - expected_shard_keys)
            if extra_in_header:
                issues.append(
                    ValidationIssue(
                        "unexpected_shard_tensor",
                        shard_name,
                        f"shard header has {len(extra_in_header)} unindexed tensor(s): "
                        f"{extra_in_header[:5]}",
                    )
                )
            payload_size = file_size - (8 + header_len)
            spans: list[tuple[int, int, str]] = []
            for key in sorted(header_keys & expected_shard_keys):
                entry = header[key]
                expected_spec = expected_magi2_482b_tensor_spec(key)
                if expected_spec is None:
                    continue
                if not isinstance(entry, Mapping):
                    issues.append(
                        ValidationIssue(
                            "invalid_shard_header",
                            f"{shard_name}[{key!r}]",
                            f"expected mapping header entry, got {type(entry).__name__}",
                        )
                    )
                    continue
                exp_dtype, exp_shape = expected_spec
                raw_shape = entry.get("shape")
                if (
                    entry.get("dtype") != exp_dtype
                    or not isinstance(raw_shape, (list, tuple))
                    or (tuple(raw_shape) != exp_shape)
                ):
                    issues.append(
                        ValidationIssue(
                            "incompatible_tensor",
                            f"{shard_name}[{key!r}]",
                            f"got {entry.get('dtype')}{raw_shape}, "
                            f"expected {exp_dtype}{list(exp_shape)}",
                        )
                    )
                    continue
                offsets = entry.get("data_offsets")
                if (
                    not isinstance(offsets, (list, tuple))
                    or len(offsets) != 2
                    or not all(isinstance(v, int) and not isinstance(v, bool) for v in offsets)
                ):
                    issues.append(
                        ValidationIssue(
                            "invalid_shard_header",
                            f"{shard_name}[{key!r}]",
                            f"invalid data_offsets {offsets!r}",
                        )
                    )
                    continue
                start_off, end_off = offsets
                expected_nbytes = math.prod(exp_shape) * _SAFETENSORS_DTYPE_BYTES[exp_dtype]
                if (
                    start_off < 0
                    or end_off < start_off
                    or end_off > payload_size
                    or (end_off - start_off) != expected_nbytes
                ):
                    issues.append(
                        ValidationIssue(
                            "invalid_shard_header",
                            f"{shard_name}[{key!r}]",
                            f"invalid data_offsets [{start_off}, {end_off}] for "
                            f"payload_size={payload_size}, expected_nbytes={expected_nbytes}",
                        )
                    )
                    continue
                spans.append((start_off, end_off, key))
            prev_end = 0
            prev_key = ""
            for start_off, end_off, key in sorted(spans):
                if start_off < prev_end:
                    issues.append(
                        ValidationIssue(
                            "invalid_shard_header",
                            f"{shard_name}[{key!r}]",
                            f"data_offsets overlap with {prev_key!r}",
                        )
                    )
                prev_end = max(prev_end, end_off)
                prev_key = key

    return len(issues) == 0, tuple(issues)


__all__ = [
    "ALL_COMPONENTS",
    "CheckpointIdentityError",
    "CheckpointIdentityReport",
    "CheckpointIdentitySpec",
    "CheckpointTensorDigest",
    "ComponentCheckRecord",
    "ComponentLicenseRecord",
    "EXPECTED_LICENSE_SPDX",
    "HashEntry",
    "LicenseCheckRecord",
    "MAGI2_482B_CODE_REPO",
    "MAGI2_482B_CODE_REVISION",
    "MAGI2_482B_COPYRIGHT_LINE",
    "MAGI2_482B_DENSE_LAYER_TENSOR_SPECS",
    "MAGI2_482B_EXPECTED_LICENSE_ID",
    "MAGI2_482B_LAYER_SUFFIX_OWNER_ROWS",
    "MAGI2_482B_MM_LAYERS",
    "MAGI2_482B_MODEL_ID",
    "MAGI2_482B_MOE_LAYERS",
    "MAGI2_482B_MOE_LAYER_TENSOR_SPECS",
    "MAGI2_482B_NUM_LAYERS",
    "MAGI2_482B_NUM_SHARDS",
    "MAGI2_482B_NUM_WEIGHT_KEYS",
    "MAGI2_482B_PUBLISHED_EXTRA_ARTIFACTS",
    "MAGI2_482B_PUBLISHED_METADATA_FILES",
    "MAGI2_482B_PUBLISHED_SHARDS",
    "MAGI2_482B_ROOT_OWNER_ROWS",
    "MAGI2_482B_ROOT_TENSOR_SPECS",
    "MAGI2_482B_TOTAL_SHARD_FILE_BYTES",
    "MAGI2_482B_TOTAL_SIZE_BYTES",
    "MAGI2_482B_WEIGHTS_REPO",
    "MAGI2_482B_WEIGHTS_REVISION",
    "MODEL_ID",
    "PREVIEW_ATTN_GATING_ENABLE",
    "PREVIEW_ATTN_SINK_TOKEN_NUM",
    "PREVIEW_ATTN_SINKS_ENABLE",
    "PREVIEW_DENSE_LAYER_SUFFIXES",
    "PREVIEW_DENSE_LAYER_TENSOR_SPECS",
    "PREVIEW_MM_LAYERS",
    "PREVIEW_MOE_LAYERS",
    "PREVIEW_MOE_LAYER_SUFFIXES",
    "PREVIEW_MOE_LAYER_TENSOR_SPECS",
    "PREVIEW_MOE_MODALITY_EXPERT_INTERMEDIATE_SIZE",
    "PREVIEW_MOE_SHARED_EXPERT_INTERMEDIATE_SIZE",
    "PREVIEW_NON_LAYER_KEYS",
    "PREVIEW_NUM_LAYERS",
    "PREVIEW_NUM_SHARDS",
    "PREVIEW_NUM_WEIGHT_KEYS",
    "PREVIEW_ROOT_TENSOR_SPECS",
    "PREVIEW_TOTAL_SIZE_BYTES",
    "PUBLISHED_BUNDLED_BINARY_ARTIFACTS",
    "PUBLISHED_CODE_COMPONENT_HASHES",
    "PUBLISHED_CONFIG_HASHES",
    "PUBLISHED_INDEX_HASHES",
    "PUBLISHED_PREVIEW_SHARDS",
    "PUBLISHED_REFINER_SHARDS",
    "PUBLISHED_TEXT_ENCODER_ARTIFACTS",
    "PinnedArtifact",
    "SANDAI_CODE_REPO",
    "SANDAI_CODE_REVISION",
    "SANDAI_WEIGHTS_REPO",
    "SANDAI_WEIGHTS_REVISION",
    "ValidationIssue",
    "compute_checkpoint_tensor_digest",
    "default_component_licenses",
    "detect_license_spdx_from_text",
    "detect_magi2_482b_license",
    "expected_magi2_482b_tensor_spec",
    "expected_magi2_482b_weight_keys",
    "expected_preview_weight_keys",
    "magi2_482b_tensor_owner_row",
    "read_safetensors_header",
    "sha256_file",
    "validate_checkpoint_metadata",
    "validate_local_checkpoint",
    "validate_magi2_482b_checkpoint",
    "validate_magi2_482b_tensor_ownership",
]
