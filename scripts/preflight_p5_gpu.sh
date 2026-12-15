#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
[[ "${PROBLLADA_P5_GPU:-0}" == 1 ]] || { echo "Set PROBLLADA_P5_GPU=1 after manually enabling the approved GPU." >&2; exit 2; }
export PROBLLADA_EXPECT_GPU="${PROBLLADA_EXPECT_GPU:-RTX PRO 6000 Blackwell}"
cd "$PROBLLADA_ROOT"
bash scripts/preflight_gpu.sh
python - <<'PY'
from probllada.assets import MODEL_DIR, MODEL_FILES, DATA
missing = [name for name in MODEL_FILES if not (MODEL_DIR/name).is_file()]
if missing:
    raise SystemExit(f"Cached checkpoint is incomplete: {missing}")
if not (DATA/"protocol/p5_split.json").is_file():
    raise SystemExit("Prepare and audit the frozen P5 split before GPU execution")
from probllada.p5.protocol import freeze_splits
freeze_splits()
print("Frozen checkpoint assets and historical partition provenance available.")
PY
