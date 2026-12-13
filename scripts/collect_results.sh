#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
destination="${1:-$PROBLLADA_DATA/backups/probllada-summary-$(date -u +%Y%m%dT%H%M%SZ).tar.gz}"
files=()
for name in environment_cpu.json environment_gpu.json upstream_manifest.json phase_status.json \
    operator_jacobian_validation.csv operator_mc_validation.csv; do
    [[ ! -f "$PROBLLADA_LOGS/$name" ]] || files+=("$PROBLLADA_LOGS/$name")
done
for run in "$PROBLLADA_RUNS"/gpu-*; do
    for name in status.json compute_budget.json gsm8k_summary.json baseline_profile.csv \
        forward_equivalence.json candidate_initialization.csv propagation_layer_metrics.csv \
        masked_recovery_metrics.csv numerical_stability.json; do
        [[ ! -f "$run/$name" ]] || files+=("$run/$name")
    done
done
for run in "$PROBLLADA_RUNS"/p2fix-* "$PROBLLADA_RUNS"/p3-*; do
    if [[ -f "$run/results/p2fix/status.json" ]]; then
        files+=("$run/results/p2fix" "$run/samples")
    fi
done
if (( ${#files[@]} == 0 )); then
    echo "No completed manifests or summaries to collect." >&2
    exit 1
fi
mkdir -p "$(dirname -- "$destination")"
tar -czf "$destination" -C / "${files[@]#/}"
printf '%s\n' "$destination"
