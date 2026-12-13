#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$PROBLLADA_RUNS"
cd "$PROBLLADA_ROOT"
exec flock -n "$PROBLLADA_RUNS/gpu.lock" python -u -m probllada.p2fix.runner "$@"
