#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
if [[ "$#" -lt 1 || "$#" -gt 2 ]]; then
    echo "Usage: bash scripts/collect_p2fix_results.sh RUN_DIRECTORY [OUTPUT.tar.gz]" >&2
    exit 2
fi
run="$(realpath -e -- "$1")"
destination="${2:-$PROBLLADA_DATA/backups/$(basename "$run")-results.tar.gz}"
if [[ ! -f "$run/results/p2fix/status.json" ]]; then
    echo "Missing P2-Fix/P3 status under $run" >&2
    exit 1
fi
mkdir -p "$(dirname -- "$destination")"
tar -czf "$destination" -C "$run" results/p2fix samples
printf '%s\n' "$destination"
