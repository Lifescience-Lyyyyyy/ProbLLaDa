#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"

if [[ ! -d "$PROBLLADA_DATA" ]]; then
    echo "Create or mount PROBLLADA_DATA first: $PROBLLADA_DATA" >&2
    exit 1
fi
if [[ "$PROBLLADA_DATA" == /root/autodl-tmp ]] &&
    [[ "$(findmnt -n -o TARGET -T "$PROBLLADA_DATA")" == / ]]; then
    echo "The AutoDL data directory resolves to the system disk." >&2
    exit 1
fi
df -h "$PROBLLADA_DATA"
free -h
mkdir -p "$PROBLLADA_UPSTREAM" "$PROBLLADA_MODELS" "$PROBLLADA_DATASETS" \
    "$PROBLLADA_RUNS" "$PROBLLADA_LOGS" "$PROBLLADA_DATA/backups" \
    "$HF_HUB_CACHE" "$HF_DATASETS_CACHE" "$HF_XET_CACHE" "$PIP_CACHE_DIR"
if [[ ! -x "$PROBLLADA_ENV/bin/python" ]]; then
    interpreter="${PROBLLADA_PYTHON:-$(command -v python || command -v python3)}"
    "$interpreter" --version
    if [[ "${PROBLLADA_REUSE_IMAGE_TORCH:-1}" == 1 ]] &&
        "$interpreter" -c 'import torch; assert torch.version.cuda and tuple(map(int, torch.__version__.split("+")[0].split(".")[:2])) >= (2, 5)'; then
        "$interpreter" -m venv --system-site-packages "$PROBLLADA_ENV"
    else
        "$interpreter" -m venv "$PROBLLADA_ENV"
    fi
fi
source "$PROBLLADA_ENV/bin/activate"
python -c 'import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 12), sys.version'
if ! python -c 'import torch; assert hasattr(torch, "func")' 2>/dev/null || [[ -n "${PROBLLADA_TORCH_INDEX:-}" ]]; then
    python -m pip install --only-binary=:all: "torch==${PROBLLADA_TORCH_VERSION:-2.6.0}" \
        --index-url "${PROBLLADA_TORCH_INDEX:-https://download.pytorch.org/whl/cpu}"
fi
python -m pip install --only-binary=:all: -r "$PROBLLADA_ROOT/requirements/constraints.txt"
python -m pip freeze > "$PROBLLADA_LOGS/pip-freeze.txt"
python -c 'import torch; print("PyTorch", torch.__version__, "compiled CUDA", torch.version.cuda)'
