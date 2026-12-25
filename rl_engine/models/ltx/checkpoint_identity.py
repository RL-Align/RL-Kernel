# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 RL-Kernel Contributors

"""Pinned identity of the LTX-2.5 dev release (RFC #1208 row 01).

The distilled transformer has the same size. Its header differs only in the order of metadata keys.

``metadata`` holds the decoded values of a header, with a digest for the licence text.
``implied_config`` adds the extractor that the config selects and settings read from the tensors.
"""

import hashlib
import json
from pathlib import Path

RELEASE = json.loads(Path(__file__).with_name("checkpoint.json").read_bytes())
COMPONENTS = RELEASE["components"]


def verify_header(role: str, path: Path) -> None:
    """Check the size of a component and the SHA-256 of its first ``header_size`` bytes."""
    pin = COMPONENTS[role]
    if (size := path.stat().st_size) != pin["size"]:
        raise ValueError(f"{role}: {size} bytes, pinned {pin['size']}")
    with path.open("rb") as stream:
        sha256 = hashlib.sha256(stream.read(pin["header_size"])).hexdigest()
    if sha256 != pin["header_sha256"]:
        raise ValueError(f"{role}: prefix SHA-256 {sha256}, pinned {pin['header_sha256']}")


def verify_file(role: str, path: Path) -> None:
    """Check the whole file of a component. A wrong prefix fails before this hash is computed."""
    verify_header(role, path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    if (sha256 := digest.hexdigest()) != COMPONENTS[role]["sha256"]:
        raise ValueError(f"{role}: SHA-256 {sha256}, pinned {COMPONENTS[role]['sha256']}")
