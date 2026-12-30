"""Host checks for the lifecycle of the vision pack in the HIP plugins."""
from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("family,engine", [("deepseekv41", "DeepseekV41GpuEngine"), ("glm5next", "Glm5NextGpuEngine")])
def test_pack_digest_belongs_to_loaded_weights(family, engine):
    # GPU sessions share the loaded weights. A replaced checkpoint on disk must not rename them.
    source = (ROOT / "engine/ffi" / f"{family}_ffi.hip").read_text()
    body = source.split(f"class {engine} final", 1)[1].split("\n};", 1)[0]
    constructor = body.split(f"explicit {engine}(", 1)[1].split("\n  }", 1)[0]
    session = body.split("CreateSession(", 1)[1].split("\n  }", 1)[0]
    assert "CheckpointSha256(" not in session
    capture = re.search(r"(\w+)\s*=\s*CheckpointSha256\(", constructor)
    assert capture and capture[1] in session
