#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
[[ $# == 1 || $# == 2 ]] || { echo "Usage: bash scripts/collect_p4_results.sh RUN [ARCHIVE.tar.gz]" >&2; exit 2; }
run="$(realpath -e -- "$1")"
archive="${2:-$PROBLLADA_DATA/backups/$(basename -- "$run")-results.tar.gz}"
[[ -s "$run/results/p4/status.json" ]] || { echo "P4 status not found" >&2; exit 1; }
mkdir -p -- "$(dirname -- "$archive")"
tar -czf "$archive" -C "$run" config.json results/p4 samples failures
printf '%s\n' "$archive"
