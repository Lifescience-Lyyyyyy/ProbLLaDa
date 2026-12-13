import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from scripts.download_model import verify_checkpoint
from probllada.assets import MODEL_INDEX


def test_verify_shard_rejects_payload_corruption(tmp_path):
    shard = tmp_path / "model-00001-of-00001.safetensors"
    save_file({"toy": torch.arange(4)}, shard)
    index = tmp_path / MODEL_INDEX
    index.write_text(json.dumps({"weight_map": {"toy": shard.name}}))
    files = {
        path.name: {"bytes": path.stat().st_size, "lfs_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in (shard, index)
    }
    verify_checkpoint(tmp_path, files)
    with shard.open("r+b") as stream:
        stream.seek(-1, 2)
        stream.write(b"\xff")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_checkpoint(tmp_path, files)
