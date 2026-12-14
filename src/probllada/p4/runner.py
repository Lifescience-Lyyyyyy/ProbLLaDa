"""P4 stage planner, pinned GPU execution, and lightweight preparation."""

import argparse
import json
import os
import platform
import subprocess
import time
import traceback
from pathlib import Path

import torch

from probllada.assets import DATA, DATASET_SPECS, MODEL_DIR, MODEL_FILES, MODEL_REVISION, RUNS, write_json
from probllada.p2fix.data import arithmetic_questions

from .evaluation import development
from .generation import Schedule
from .probes import ProbeConfig
from .scheduler import Cache, Run, digest, lock, read

ROOT = Path(__file__).resolve().parents[3]
PROFILE_CAPS = {"smoke": .5, "core": 4., "extended": 8., "pilot": 4., "confirmation": 8.,
                "diversification": 8.}


def profile(name):
    generation = name in {"pilot", "confirmation", "diversification"}
    defaults = read(ROOT / "configs/p4_generation.yaml")
    config = defaults["shared"]
    selected = (defaults[name] if generation else read(ROOT / f"configs/p4_{name}.yaml"))
    result = {**config, **selected, "proposals": {**config["proposals"], **selected.get("proposals", {})}}
    for params in result["proposals"].values():
        ProbeConfig(**params)
    if not set(result.get("probe_names", [])) <= result["proposals"].keys():
        raise ValueError("Probe screening names must reference declared proposals")
    return result


def plan_jobs(config, tables, folds, audit=None):
    jobs = []
    for stage, count in config["stages"].items():
        stage = int(stage)
        partition = "confirmation" if stage == 6 else "exploration"
        for ordinal, sample in enumerate(folds[partition][:count]):
            row = tables["gsm8k"][sample]
            common = {"sample_id": sample, "cluster": f"gsm8k:{sample}", "partition": partition,
                      "dataset": "gsm8k", "split": "train", "stage": stage, "row": row}
            if stage in (0, 3, 5, 6, 7):
                for length, steps, block in config["schedules"]:
                    Schedule(1, length, steps, block).counts()
                    jobs.append({"key": f"s{stage}-generate-{sample}-{length}-{steps}-{block}",
                                 "task": "generation", "length": length, "steps": steps, "block": block, **common})
            else:
                task = "text" if stage == 1 or stage == 2 and ordinal % 2 == 0 else "solution"
                jobs.append({"key": f"s{stage}-{task}-{sample}", "task": task, "ratio": .5, **common})
        if stage in (1, 2):
            for sample, row in enumerate(arithmetic_questions(config.get("arithmetic", 0), config["seed"])):
                jobs.append({"key": f"s{stage}-arithmetic-{sample}", "task": "arithmetic", "ratio": .5,
                             "split": "synthetic", "dataset": "controlled", "stage": stage, "sample_id": sample,
                             "cluster": f"controlled:{sample}", "partition": partition, "row": row})
        if stage == 1 and audit:
            for sample in audit["legacy_wiki_recovery"][:config.get("legacy_wiki_audit", 0)]:
                article = audit["legacy_wiki_article_ids"][str(sample)]
                jobs.append({"key": f"s1-wikitext-legacy-{sample}", "task": "text", "ratio": .5,
                             "split": "validation", "dataset": "wikitext103", "stage": 1, "sample_id": sample,
                             "cluster": f"wikitext103:{article}", "partition": "legacy",
                             "row": tables["wikitext103"][sample]})
    return jobs


def _git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()


def cpu_prepare():
    torch.set_num_threads(1)
    tables, folds, dataset_audit = development()
    planned = {}
    for name in PROFILE_CAPS:
        config = profile(name)
        planned[name] = len(plan_jobs(config, tables, folds, dataset_audit))
    available = [name for name in MODEL_FILES if (MODEL_DIR / name).is_file()]
    facts = {"state": "CPU_PREPARED", "machine": platform.machine(), "platform": platform.platform(),
             "python": platform.python_version(), "torch": str(torch.__version__),
             "cpu_threads": torch.get_num_threads(), "cuda_available": torch.cuda.is_available(),
             "model_revision": MODEL_REVISION, "local_asset_files_present": len(available),
             "model_loaded": False, "git_commit": _git("rev-parse", "HEAD"),
             "model_file_count": len(MODEL_FILES), "planned_gpu_jobs": planned, "dataset_audit": dataset_audit}
    if facts["cuda_available"]:
        raise RuntimeError("P4 CPU preparation expected a CPU-only visible environment")
    write_json(DATA / "protocol/p4_cpu_environment.json", facts)
    print(f"P4 CPU preparation validated pinned splits and {len(planned)} profiles on {platform.node()}.")
    print(f"Local asset file presence {len(available)}/{len(MODEL_FILES)}. Model load was not called.")
    return facts


def gate(root, name, selection, folds):
    if name == "smoke":
        return
    passed = []
    for path in root.glob("p4-*/results/p4/status.json"):
        status = read(path)
        config = read(path.parents[2] / "config.json")
        complete = status["state"] == "completed"
        if config["profile"] == "core" and status["state"] == "completed_with_failures":
            rows = (path.parent / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
            completed_stages = {row["stage"] for line in rows if (row := json.loads(line))["status"] == "completed"}
            complete = {1, 2, 3} <= completed_stages
        if (complete and config["commit"] == _git("rev-parse", "HEAD")
            and config["model"] == MODEL_REVISION and config["gate_backend"] == "native_matched"
            and config["only_stage"] is None):
            passed.append(config["profile"])
    if "smoke" not in passed:
        raise ValueError("The pinned revision must pass P4 GPU smoke first")
    if name in {"pilot", "confirmation", "diversification", "extended"} and "core" not in passed:
        raise ValueError("Complete the P4 core stages before this profile")
    if name == "confirmation":
        if "pilot" not in passed or not selection or selection.get("source_partition") != "exploration":
            raise ValueError("Confirmation requires a finished pilot and a frozen exploration selection")
        if selection.get("confirmation_ids_sha256") != digest(folds["confirmation"]):
            raise ValueError("Confirmation IDs differ from the frozen partition")
        if not 1 <= len(selection.get("policies", [])) <= 3:
            raise ValueError("Freeze one to three pilot methods for confirmation")
        if selection.get("commit") != _git("rev-parse", "HEAD"):
            raise ValueError("Frozen selection revision differs from the current revision")


def execute(args):
    scope = args.profile
    config = profile(scope)
    tables, folds, dataset_audit = development()
    frozen = read(args.selection) if args.selection else None
    jobs = plan_jobs(config, tables, folds, dataset_audit)
    if args.plan:
        print(f"{scope}: {len(jobs)} planned jobs, {PROFILE_CAPS[scope]} cumulative hours, ref {MODEL_REVISION}")
        for stage in sorted(set(job["stage"] for job in jobs)):
            print(f"Stage {stage}: {sum(job['stage'] == stage for job in jobs)}")
        return
    if os.environ.get("PROBLLADA_P4_GPU") != "1" or not torch.cuda.is_available():
        raise RuntimeError("P4 GPU execution requires authorized GPU mode and PROBLLADA_P4_GPU=1")
    if _git("status", "--porcelain"):
        raise RuntimeError("Commit P4 source and profiles before starting a GPU run")
    device = torch.cuda.get_device_properties(0)
    required = os.environ.get("PROBLLADA_EXPECT_GPU", "RTX PRO 6000 Blackwell")
    if required not in device.name or device.total_memory < 38 * 1024**3 or not torch.cuda.is_bf16_supported():
        raise RuntimeError(f"Expected configured BF16 GPU, found {device.name}")
    config["batch"] = min(config["batch"], 4 if device.total_memory >= 80 * 1024**3 else 2)
    if args.only_stage is not None:
        jobs = [job for job in jobs if job["stage"] == args.only_stage]
        if not jobs:
            raise ValueError("Stage is absent from the selected profile")
        if scope == "smoke":
            raise ValueError("GPU smoke requires both official and derivative gates")
    max_hours = args.max_hours if args.max_hours is not None else PROFILE_CAPS[scope]
    if max_hours > PROFILE_CAPS[scope]:
        raise ValueError(f"{scope} is limited to {PROFILE_CAPS[scope]} cumulative hours")
    root = RUNS / "p4"
    namespace = {"commit": _git("rev-parse", "HEAD"), "profile": scope, "model": MODEL_REVISION,
                 "datasets": DATASET_SPECS, "backend": "native+math_sdpa_diagnostics",
                 "precision": "bfloat16", "gpu": device.name, "params": config,
                 "only_stage": args.only_stage, "frozen": frozen, "gate_backend": "native_matched",
                 "split_hash": digest(dataset_audit)}
    from .diagnostics import decisions_at_boundary, probe_recovery
    from .experiments import EquivalenceError, evaluate
    from .output import export
    from probllada.llada import load_checkpoint

    with lock(root):
        gate(root, scope, frozen, folds)
        if scope == "confirmation":
            config["policies"] = frozen["policies"]
        run = Run(root, namespace, max_hours, args.resume, args.retry_failed)
        if run.deadline <= time.monotonic():
            run.update("budget_exhausted", total=len(jobs))
            return
        if not any(run.pending(jobs)):
            export(run.path, jobs)
            run.update(run.terminal_state(jobs), total=len(jobs))
            return
        write_json(run.results / "environment.json", {
            "torch": str(torch.__version__), "cuda": torch.version.cuda, "gpu": device.name,
            "device_memory": device.total_memory, **namespace,
        })
        write_json(run.results / "protocol_audit.json", dataset_audit)
        cache = Cache(root / "cache", {"config_hash": run.identity, **namespace})
        with run.signals():
            run.inflight_start = run.elapsed()
            run.update("running", job="load_and_warmup", reserve=min(180, run.deadline - time.monotonic()),
                       total=len(jobs))
            try:
                model, tokenizer = load_checkpoint()
                with torch.no_grad():
                    warmup = tokenizer("Compute 2 + 2.", return_tensors="pt").input_ids.to(model.device)
                    model(warmup, use_cache=False)
                    torch.cuda.synchronize()
            except Exception:
                write_json(run.path / "failures/_setup.json", {"key": "_setup", "traceback": traceback.format_exc()})
                run.hard_failure = True
                run.inflight_start = None
                run.update("failed", total=len(jobs))
                export(run.path, jobs)
                raise
            finally:
                run.inflight_start = None
            for job in run.pending(jobs):
                key = job["key"]
                timeout = min(run.deadline, time.monotonic() + config["job_timeout_seconds"])
                run.inflight_start = run.elapsed()
                run.update("running", job=key, reserve=max(0., timeout - time.monotonic()), total=len(jobs))
                try:
                    torch.cuda.reset_peak_memory_stats()
                    with torch.no_grad():
                        worker = (evaluate if job["task"] == "generation" else decisions_at_boundary
                                  if job["stage"] == 4 else probe_recovery)
                        records = worker(job, model, tokenizer, config, deadline=timeout, cache=cache)
                    write_json(run.path / "samples" / f"{key}.json", {
                        "job": {k: v for k, v in job.items() if k != "row"}, "tables": records})
                except Exception as exc:
                    write_json(run.path / "failures" / f"{key}.json", {
                        "key": key, "reason": type(exc).__name__, "traceback": traceback.format_exc()})
                    if isinstance(exc, torch.OutOfMemoryError):
                        torch.cuda.empty_cache()
                    if isinstance(exc, EquivalenceError) or str(exc).startswith(("Derivative gate", "Deterministic equivalence")):
                        run.hard_failure = True
                        break
                finally:
                    run.inflight_start = None
                    run.update("running", total=len(jobs))
                print(f"{run.path.name} {key}", flush=True)
        export(run.path, jobs)
        run.update(run.terminal_state(jobs), total=len(jobs))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILE_CAPS, default="smoke")
    parser.add_argument("--max-hours", type=float)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--only-stage", type=int)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--prepare-cpu", action="store_true")
    args = parser.parse_args()
    if args.prepare_cpu:
        cpu_prepare()
    else:
        execute(args)


if __name__ == "__main__":
    main()
