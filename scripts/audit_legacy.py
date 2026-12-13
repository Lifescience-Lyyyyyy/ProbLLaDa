"""Recover the original run's measurements without rerunning or editing it."""

import argparse
import csv
import io
import json
import statistics
import tarfile
from datetime import datetime
from pathlib import Path

from probllada.assets import RUNS, write_json

LEGACY_RUN = "gpu-smoke-20261213T164240253349Z"
LEGACY_COMMIT = "586088a566df64b0faeb6562fb777239b1396f46"


def recover(read, names):
    config, status = (json.loads(read(name)) for name in ("config.json", "status.json"))
    if config["commit"] != LEGACY_COMMIT or not status["started_at"].startswith("2026-12-13T16:42:40"):
        raise ValueError("Source does not identify the pinned V0 run")
    matched, recovery, generation = {}, {}, {}
    for filename in sorted(names):
        item = json.loads(read(filename))
        result, job = item["result"], item["job"]
        key = Path(filename).stem
        if job["kind"] == "matched":
            matched[key] = result
        elif job["kind"] == "recovery":
            recovery[key] = {
                "dataset": job["dataset"], "row_id": job["row_id"], "ratio": job["ratio"], **result,
            }
        elif job["kind"] in ("generation", "profile"):
            generation[key] = {field: result[field] for field in (
                "latency_s", "forward_count", "forward_seconds", "peak_allocated_bytes", "peak_reserved_bytes"
            )}
    if (len(names), len(matched), len(recovery)) != (131, 8, 96):
        raise ValueError("Incomplete legacy source, expected 131 samples, 8 matched and 96 recovery")
    got = [(key, sample["result"]["correct"]) for key in names
           if (sample := json.loads(read(key)))["job"]["kind"] == "gsm8k"]
    methods = next(iter(recovery.values()))["metrics"].keys()
    macro = {}
    for method in methods:
        rows = [sample["metrics"][method] for sample in recovery.values()]
        macro[method] = {
            k: statistics.mean(row[k] for row in rows if row.get(k) is not None) for k in ("auroc", "auprc")
        }
        macro[method]["valid_auroc"] = sum(row.get("auroc") is not None for row in rows)
    elapsed = (datetime.fromisoformat(status["updated_at"]) - datetime.fromisoformat(status["started_at"]))
    return {
        "run": LEGACY_RUN, "source_commit": config["commit"], "environment": json.loads(read("environment_gpu.json")),
        "status": status, "wall_seconds_timestamp": elapsed.total_seconds(),
        "wall_seconds_counter": status["elapsed_hours"] * 3600,
        "runtime_definition": "GPU-forward slices use explicit CUDA synchronization in the V0 wrapper; latency includes the generation loop.",
        "gsm8k_dev": {"correct": sum(correct for _, correct in got), "total": len(got)},
        "macro": macro, "matched": matched, "recovery": recovery, "generation_costs": generation,
        "baseline_profile": list(csv.DictReader(io.StringIO(read("baseline_profile.csv")))),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RUNS / LEGACY_RUN)
    parser.add_argument("--output", type=Path, default=Path("results/p2fix/legacy_audit.json"))
    args = parser.parse_args()
    if args.source.is_dir():
        report = recover(lambda name: (args.source / name).read_text(encoding="utf-8"),
                         [str(path.relative_to(args.source)) for path in args.source.glob("samples/*.json")])
    else:
        with tarfile.open(args.source, "r:gz") as archive:
            names = [name for name in archive.getnames() if name.startswith("samples/") and name.endswith(".json")]
            report = recover(lambda name: archive.extractfile(name).read().decode("utf-8"), names)
    write_json(args.output, report)
    print(f"Recovered {len(report['matched'])} matched and {len(report['recovery'])} recovery samples to {args.output}")


if __name__ == "__main__":
    main()
