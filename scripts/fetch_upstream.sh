#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
mkdir -p "$PROBLLADA_UPSTREAM" "$PROBLLADA_LOGS"

fetch() {
    local directory="$PROBLLADA_UPSTREAM/$1" url="$2" revision="$3"
    if [[ ! -d "$directory/.git" ]]; then
        git init -q "$directory"
        git -C "$directory" remote add origin "$url"
    fi
    [[ "$(git -C "$directory" remote get-url origin)" == "$url" ]]
    [[ -z "$(git -C "$directory" status --porcelain)" ]] || {
        echo "Local changes in upstream checkout: $directory" >&2
        return 1
    }
    if ! git -C "$directory" cat-file -e "$revision^{commit}" 2>/dev/null; then
        git -C "$directory" fetch --depth 1 origin "$revision"
    fi
    git -C "$directory" checkout --quiet --detach "$revision"
    [[ "$(git -C "$directory" rev-parse HEAD)" == "$revision" ]]
}

fetch llada https://github.com/ML-GSAI/LLaDA.git 9182493720ed723ef8031210d85959364e51cbe0
fetch probformer https://github.com/Hleephilip/ProbFormer_public.git c7ae328c1da2655a23564cbbf0e4e80c3591294d
python - <<'PY'
from probllada.assets import DATASET_SPECS, LOGS, MODEL_REPO, MODEL_REVISION, UPSTREAM, write_json
import subprocess

manifest = {}
for name in ("llada", "probformer"):
    directory = UPSTREAM / name
    manifest[name] = {
        "url": subprocess.check_output(["git", "-C", directory, "remote", "get-url", "origin"], text=True).strip(),
        "revision": subprocess.check_output(["git", "-C", directory, "rev-parse", "HEAD"], text=True).strip(),
    }
manifest["model"] = {"repo": MODEL_REPO, "revision": MODEL_REVISION}
manifest["datasets"] = {
    name: {"repo": repo, "revision": revision, "split": split, "file": file}
    for name, (repo, revision, split, file) in DATASET_SPECS.items()
}
write_json(LOGS / "upstream_manifest.json", manifest)
PY
