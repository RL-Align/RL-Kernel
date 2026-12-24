# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

from .helpers import REPO_ROOT
from .stub_hub import StubHub


def test_metadata_and_header_paths_work_without_torch():
    script = textwrap.dedent(
        f"""
        import importlib.abc
        import sys
        from pathlib import Path

        class BlockTorch(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "torch" or fullname.startswith("torch."):
                    raise ImportError("torch is blocked for metadata test")
                return None

        sys.meta_path.insert(0, BlockTorch())
        sys.path.insert(0, {str(REPO_ROOT)!r})

        from rl_engine.models.wan import checkpoint_identity as ci
        from rl_engine.models.wan import fixtures as fx
        from tools.weights import verify_wan_checkpoint as cli

        profile = ci.load_checkpoint_profile("wan2.1-t2v-1.3b")
        assert len(profile.transformer_tensors) == 825
        header_path = (
            Path({str(REPO_ROOT)!r})
            / "tests/data/wan/headers/wan2.1-t2v-1.3b"
            / "transformer__diffusion_pytorch_model-00001-of-00002.safetensors.header.bin"
        )
        pin = profile.files["transformer/diffusion_pytorch_model-00001-of-00002.safetensors"]
        header = ci.read_safetensors_header(
            header_path.read_bytes(),
            label="transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
            expected_file_size=pin.size_bytes,
        )
        assert len(header.tensors) == 734
        loaded = fx.load_phase_a_fixtures()
        assert loaded.identity_sha256
        geom = fx.derive_vae_geometry(
            {{
                "z_dim": 16,
                "dim_mult": [1, 2, 4, 4],
                "temperal_downsample": [False, True, True],
            }}
        )
        assert geom.latent_spatial_stride == 8
        assert geom.latent_temporal_stride == 4
        assert "torch" not in sys.modules
        rc = cli.main(["--profile", "wan2.1-t2v-1.3b", "--remote-metadata"])
        assert "torch" not in sys.modules
        assert rc == 0
        assert ci.__file__.endswith("checkpoint_identity.py")
        print("metadata-without-torch-ok")
        """
    )
    with StubHub() as hub:
        env = dict(os.environ)
        env["HF_ENDPOINT"] = hub.endpoint
        completed = subprocess.run(
            [sys.executable, "-I", "-c", script],
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
    assert completed.returncode == 0, (completed.stdout, completed.stderr)
    assert "metadata-without-torch-ok" in completed.stdout
