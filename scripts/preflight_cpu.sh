#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$PROBLLADA_ROOT"
python scripts/preflight_cpu.py "$@"
if [[ "${1:-}" == --require-ready ]]; then
    # The environment probe must exit before pytest imports a second copy of PyTorch.
    bash scripts/run_cpu_tests.sh
    python - <<'PY'
import json
from probllada.assets import LOGS, write_json

path = LOGS / "phase_status.json"
phase = json.loads(path.read_text())
phase["CPU_SETUP_READY"] = True
write_json(path, phase)
print("CPU_SETUP_READY", flush=True)
PY
fi
