#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
for file in "$PROBLLADA_LOGS/phase_status.json" "$PROBLLADA_RUNS"/gpu-*/status.json; do
    if [[ -f "$file" ]]; then
        printf '%s\n' "$file"
        cat "$file"
    fi
done
if [[ -f "$PROBLLADA_LOGS/model_download.log" ]]; then
    tail -8 "$PROBLLADA_LOGS/model_download.log"
fi
