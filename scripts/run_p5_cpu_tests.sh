#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd "$PROBLLADA_ROOT"
python -m pytest -q tests/test_p5_extraction.py
python -m pytest -q tests/test_p5_math.py
python -m pytest -q tests/test_p5_pipeline.py
python -m pytest -q tests/test_p5_patch.py
