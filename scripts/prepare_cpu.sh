#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$PROBLLADA_ROOT"

bash scripts/setup_cpu.sh
source scripts/env.sh
bash scripts/fetch_upstream.sh
bash scripts/preflight_cpu.sh
python scripts/download_model.py "$@"
python scripts/download_datasets.py "$@"
bash scripts/preflight_cpu.sh --require-ready
