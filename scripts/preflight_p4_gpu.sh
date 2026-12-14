#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$PROBLLADA_ROOT"
[[ "${PROBLLADA_P4_GPU:-0}" == 1 ]] || { echo "Set PROBLLADA_P4_GPU=1 after manually enabling the approved GPU." >&2; exit 2; }
export PROBLLADA_EXPECT_GPU="${PROBLLADA_EXPECT_GPU:-RTX PRO 6000 Blackwell}"
bash scripts/preflight_gpu.sh
python - <<'PY'
from probllada.assets import MODEL_DIR, MODEL_FILES
missing = [name for name in MODEL_FILES if not (MODEL_DIR / name).is_file()]
if missing:
    raise SystemExit(f"Cached model incomplete: {missing}")
from probllada.p2fix.data import partitions
partitions()
print("Pinned local model files and development datasets are present.")
PY
