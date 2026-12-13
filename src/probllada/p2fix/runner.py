"""Run and resume pinned P2-Fix diagnoses under a cumulative GPU wall-time budget."""

import argparse
import csv
import json
import signal
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from safetensors.torch import save_file

from probllada.assets import DATASET_SPECS, LOGS, MODEL_REVISION, RUNS, write_json
from probllada.llada import load_checkpoint
from . import recovery

SCHEMA = pa.schema([
    ("sample_id", pa.int64()), ("dataset", pa.string()), ("split", pa.string()), ("task", pa.string()),
    ("mask_ratio", pa.float64()), ("position", pa.int64()), ("reference_token_id", pa.int64()),
    ("predicted_token_id", pa.int64()), ("is_error", pa.bool_()), ("confidence", pa.float64()),
    ("entropy", pa.float64()), ("margin", pa.float64()), ("initialization_method", pa.string()),
    ("propagation_method", pa.string()), ("boundary_layer", pa.int64()), ("candidate_count", pa.int64()),
    ("readout_method", pa.string()), ("uncertainty_score", pa.float64()), ("seed", pa.int64()),
    ("partition", pa.string()), ("cluster", pa.string()), ("state_id", pa.string()),
    ("token_kind", pa.string()), ("missing_reason", pa.string()), ("probe_group", pa.int64()),
])


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_rows(path, rows):
    rows = list(rows)
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
            writer.writeheader()
            writer.writerows(rows)


def jsonl(path, entries):
    with path.open("w", encoding="utf-8") as stream:
        for row in entries:
            print(json.dumps(row, allow_nan=False), file=stream)


def export(run, out, finished):
    diagnostics, timings, generation = {}, [], []
    with pq.ParquetWriter(out / "token_metrics.parquet", SCHEMA, compression="zstd") as stream:
        for key, sample in finished.items():
            table = run / "tokens" / f"{key}.parquet"
            if table.exists():
                stream.write_table(pq.read_table(table, schema=SCHEMA))
            for name, rows in sample.get("diagnostics", {}).items():
                diagnostics.setdefault(name, []).extend({"state_id": key, **row} for row in rows)
            if "generation" in sample:
                generation.extend({"state_id": key, **row} for row in sample["generation"])
            timings.extend({"state_id": key, **row} for row in sample.get("runtime", []))
    for name, rows in diagnostics.items():
        write_rows(out / f"{name}.csv", rows)
    write_rows(out / "runtime_profile.csv", timings)
    if generation:
        jsonl(out / "generation_results.jsonl", generation)
    failures = [read(path) for path in sorted((run / "failures").glob("*.json"))]
    manifest = [{"key": key, **sample["job"], "state": "completed",
                 "missing_probes": len(sample.get("missing", []))} for key, sample in finished.items()]
    manifest.extend({"key": item["key"], "state": "failed", "reason": item["reason"]} for item in failures)
    jsonl(out / "manifest.jsonl", manifest)
    failures.extend({"key": key, "scope": "optional_or_degenerate_probe", **event}
                    for key, sample in finished.items() for event in sample.get("missing", []))
    jsonl(out / "failures.jsonl", failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("smoke", "core", "extended"), default="smoke")
    parser.add_argument("--max-hours", type=float, help="cumulative GPU hours across P2-Fix/P3 runs on this data disk")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stage", choices=("reference", "all", "confirmation"), default="all")
    parser.add_argument("--suite", choices=("p2fix", "p3"), default="p2fix")
    parser.add_argument("--only-job", help="run one named state or question from the configured plan")
    parser.add_argument("--selection", type=Path, help="frozen P2-Fix method selection for P3")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Use an authorized CUDA GPU")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], text=True).strip():
        parser.error("Commit experiment code and settings before running")
    config_path = (Path("configs/p3_generation.yaml") if args.suite == "p3"
                   else Path(f"configs/p2fix_{args.profile}.yaml"))
    profile = read(config_path)
    if args.suite == "p3":
        profile = profile[args.profile]
    limit = args.max_hours if args.max_hours is not None else profile["max_hours"]
    if not 0 < limit <= 6:
        parser.error("Cumulative budget must be in (0, 6] hours")
    run = args.resume or RUNS / f"{args.suite}-{args.profile}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    device = torch.cuda.get_device_properties(0)
    batch = 8 if device.total_memory >= 80 * 1024**3 else 2
    setting = {"commit": commit, "model": MODEL_REVISION, "datasets": DATASET_SPECS,
               "gpu": device.name, "profile": args.profile, "parameters": profile, "stage": args.stage,
               "suite": args.suite, "candidate_batch": batch, "only_job": args.only_job,
               "selection": read(args.selection) if args.selection else None}
    setting = json.loads(json.dumps(setting))
    out = run / "results" / "p2fix"
    status_path = out / "status.json"
    if args.resume and read(run / "config.json") != setting:
        parser.error("Resume requires the same commit, GPU model, profile, stage and selection")
    for directory in (out, *(run / name for name in ("samples", "tokens", "hidden", "failures"))):
        directory.mkdir(parents=True, exist_ok=True)
    write_json(run / "config.json", setting)
    (out / "config_snapshot.yaml").write_text(json.dumps(setting, indent=2) + "\n", encoding="utf-8")
    siblings = [path for prefix in ("p2fix", "p3")
                for path in RUNS.glob(f"{prefix}-*/results/p2fix/status.json")]
    prior = sum(read(path)["elapsed_seconds"] for path in siblings if path != status_path)
    start = time.monotonic()
    previous = read(status_path)["elapsed_seconds"] if status_path.exists() else 0
    if prior + previous >= limit * 3600:
        parser.error("Cumulative GPU budget already exhausted")
    stopped = False
    finished = {path.stem: read(path) for path in sorted((run / "samples").glob("*.json"))}
    failures = {path.stem for path in (run / "failures").glob("*.json")}
    if args.suite == "p3":
        from . import generation as suite
        plan = list(suite.jobs(profile, setting["selection"]))
    else:
        suite = recovery
        plan = list(suite.jobs(profile))
        if args.stage == "confirmation":
            if not setting["selection"] or not setting["selection"].get("best_cheap_analytical"):
                parser.error("Analytical confirmation requires a frozen exploration selection")
            plan = [job for job in plan if job["partition"] == "confirmation"]
    deep = None
    if args.suite == "p2fix" and args.stage != "reference":
        from . import propagation as deep
    if args.only_job:
        plan = [job for job in plan if job["key"] == args.only_job]
        if not plan:
            parser.error("Named job is not in the configured plan")

    def stop(*_):
        nonlocal stopped
        stopped = True

    def update(state, key=None):
        elapsed = previous + time.monotonic() - start
        write_json(status_path, {"state": state, "run": run.name, "completed": len(finished),
                                 "failed": len(failures), "total": len(plan), "active_job": key,
                                 "elapsed_seconds": elapsed, "updated_at": datetime.now(timezone.utc).isoformat()})

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    update("running")
    with (out / "failures.jsonl").open("a", encoding="utf-8"):
        pass
    try:
        subprocess.run(["bash", "scripts/preflight_gpu.sh"], check=True)
        write_json(out / "environment.json", read(LOGS / "environment_gpu.json"))
        legacy = list(RUNS.glob("gpu-smoke-20261213T164240253349Z"))
        if legacy:
            subprocess.run(["python", "scripts/audit_legacy.py", "--source", str(legacy[0]),
                            "--output", str(out / "legacy_audit.json")], check=True)
        model, tokenizer = load_checkpoint()
        with torch.inference_mode():
            sample = tokenizer("Compute 2 + 2.", return_tensors="pt").input_ids.to(model.device)
            model(sample, use_cache=False)
        torch.cuda.synchronize()
        print(f"Run {run.name} on {device.name}, {len(plan)} jobs, batch {batch}", flush=True)
        for job in plan:
            key = job["key"]
            if key in finished or key in failures:
                continue
            if stopped or prior + previous + time.monotonic() - start >= limit * 3600:
                break
            update("running", key)
            torch.cuda.reset_peak_memory_stats()
            try:
                if suite is recovery:
                    selection = setting["selection"]["best_cheap_analytical"] if args.stage == "confirmation" else None
                    result, rows, tensors = suite.recover(model, tokenizer, job, profile, batch,
                                                         deep=deep, selected_method=selection)
                else:
                    result, rows, tensors = suite.evaluate(model, tokenizer, job, profile)
            except Exception as exc:
                write_json(run / "failures" / f"{key}.json", {
                    "key": key, "reason": type(exc).__name__, "traceback": traceback.format_exc(),
                })
                failures.add(key)
                print(f"Failed {key}: {type(exc).__name__}: {exc}", flush=True)
                if isinstance(exc, torch.OutOfMemoryError):
                    torch.cuda.empty_cache()
                if "deterministic equivalence" in str(exc):
                    raise
                continue
            io_start = time.perf_counter()
            if rows:
                pq.write_table(pa.Table.from_pylist(rows, schema=SCHEMA),
                               run / "tokens" / f"{key}.parquet", compression="zstd")
            if tensors:
                save_file(tensors, run / "hidden" / f"{key}.safetensors")
            result["io_seconds_before_sample_json"] = time.perf_counter() - io_start
            write_json(run / "samples" / f"{key}.json", result)
            finished[key] = result
            print(f"{len(finished) + len(failures)}/{len(plan)} {key}", flush=True)
        state = ("interrupted" if len(finished) + len(failures) < len(plan)
                 else "completed_with_failures" if failures else "completed")
        export(run, out, finished)
        write_json(out / "budget.json", {"limit_hours": limit, "scope": "cumulative GPU run wall time",
                                         "previous_runs_seconds": prior, "run_seconds": previous + time.monotonic() - start})
        update(state)
    except (Exception, KeyboardInterrupt):
        export(run, out, finished)
        update("failed")
        raise


if __name__ == "__main__":
    main()
