"""Verify the no-GPU setup without loading the 8B checkpoint."""

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from probllada.assets import DATA, DATASETS, DATASET_SPECS, LOGS, MODEL_DIR, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-ready", action="store_true")
    args = parser.parse_args()
    results = {
        "platform": platform.platform(), "python": sys.version, "interpreter": sys.executable,
        "cpu_count": os.cpu_count(), "data": str(DATA.resolve()),
        "disk_free_bytes": shutil.disk_usage(DATA).free, "torch": torch.__version__,
        "compiled_cuda": torch.version.cuda, "cuda_devices_visible": torch.cuda.is_available(),
        "versions": {name: importlib.metadata.version(name)
                     for name in ("transformers", "accelerate", "huggingface-hub", "pyarrow", "pytest")},
    }
    for linux_path in ("/proc/meminfo", "/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/memory.max"):
        if Path(linux_path).is_file():
            results[linux_path] = Path(linux_path).read_text().splitlines()[0]
    results["data_mount"] = subprocess.check_output(
        ["findmnt", "-n", "-o", "TARGET,SOURCE,FSTYPE", "-T", str(DATA)], text=True
    ).strip()
    git = ["git", "-C", os.environ["PROBLLADA_ROOT"]]
    commit = subprocess.run([*git, "rev-parse", "--verify", "HEAD"], text=True, capture_output=True)
    results["git_commit"] = commit.stdout.strip() if commit.returncode == 0 else None
    write_json(LOGS / "environment_cpu.json", results)
    status_file = LOGS / "phase_status.json"
    status = json.loads(status_file.read_text()) if status_file.exists() else {
        "CPU_SETUP_READY": False, "GPU_RUNTIME_READY": False, "PROBLLADA_V0_READY": False,
    }
    if not status_file.exists():
        write_json(status_file, status)
    if not args.require_ready:
        print("CPU environment verified. Full readiness requires weights, datasets and passing tests.")
        return

    model = json.loads((MODEL_DIR / "model_manifest.json").read_text())
    if not model["checkpoint_verified"] or not all(
        (MODEL_DIR / name).is_file() and (MODEL_DIR / name).stat().st_size == info["bytes"]
        for name, info in model["files"].items()
    ):
        raise RuntimeError("Checkpoint verification is incomplete")
    for name, (repo, revision, split, file) in DATASET_SPECS.items():
        directory = DATASETS / name / revision
        manifest = json.loads((directory / "dataset_manifest.json").read_text())
        if (manifest["dataset"], manifest["revision"], manifest["split"], manifest["parquet"]) != (
            repo, revision, split, file
        ) or (directory / file).stat().st_size != manifest["bytes"]:
            raise RuntimeError(f"Dataset verification is incomplete: {name}")
    for filename in ("upstream_manifest.json", "pip-freeze.txt"):
        if not (LOGS / filename).is_file():
            raise FileNotFoundError(LOGS / filename)
    subprocess.run(["bash", "scripts/run_cpu_tests.sh"], check=True)
    status["CPU_SETUP_READY"] = True
    write_json(status_file, status)
    print("CPU_SETUP_READY", flush=True)


if __name__ == "__main__":
    main()
