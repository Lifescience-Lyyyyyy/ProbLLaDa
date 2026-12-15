#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
[[ $# == 1 || $# == 2 ]] || { echo "Usage: bash scripts/collect_p5_results.sh RUN [ARCHIVE.tar.gz]" >&2; exit 2; }
run="$(realpath -e -- "$1")"
out="${2:-$PROBLLADA_DATA/backups/$(basename -- "$run")-results.tar.gz}"
[[ -s "$run/results/p5/status.json" ]] || { echo "No P5 execution status" >&2; exit 1; }
[[ ! -e "$out" ]] || { echo "Archive exists: $out" >&2; exit 1; }
mkdir -p -- "$(dirname -- "$out")"
tmp="$(mktemp "${out}.XXXXXX")"
trap 'rm -f -- "$tmp"' EXIT
tar -czf "$tmp" -C "$run" config.json results/p5 samples failures
mv -- "$tmp" "$out"
printf '%s\n' "$out"
