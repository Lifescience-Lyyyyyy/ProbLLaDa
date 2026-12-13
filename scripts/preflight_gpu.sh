#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
python - <<'PY'
import os
import subprocess
import torch
from probllada.assets import LOGS, write_json

if not torch.cuda.is_available():
    raise SystemExit("GPU preflight requires AutoDL normal GPU mode and a CUDA PyTorch build.")
device = torch.cuda.get_device_properties(0)
expected = os.environ.get("PROBLLADA_EXPECT_GPU") or "A100"
if expected not in device.name or device.total_memory < 38 * 1024**3 or not torch.cuda.is_bf16_supported():
    raise SystemExit(f"Expected {expected} with BF16 and at least 38 GiB, got {device.name}.")
torch.cuda.reset_peak_memory_stats()
for dtype in (torch.float32, torch.bfloat16):
    x = torch.ones((2, 2), dtype=dtype, device="cuda")
    torch.testing.assert_close(x @ x, torch.full_like(x, 2))
q = torch.ones((1, 1, 4, 8), dtype=torch.bfloat16, device="cuda")
torch.testing.assert_close(torch.nn.functional.scaled_dot_product_attention(q, q, q), q)
write_json(LOGS / "environment_gpu.json", {
    "name": device.name, "total_bytes": device.total_memory, "torch": torch.__version__,
    "compiled_cuda": torch.version.cuda, "bf16": True, "sdpa": True, "matmul": ["fp32", "bf16"],
    "driver": subprocess.check_output(
        ["nvidia-smi", "--format=csv,noheader", "--query-gpu=driver_version"], text=True
    ).splitlines()[0],
    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
})
print(f"CUDA/BF16/SDPA preflight passed on {device.name}.")
PY
