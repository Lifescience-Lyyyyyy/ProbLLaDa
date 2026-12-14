#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$PROBLLADA_ROOT"
python -m pytest -q tests/test_p4_protocol.py
python -m pytest -q tests/test_p4_covariance.py
python -m pytest -q tests/test_p4_pipeline.py
