"""Write actual P4 artifacts and summarize paired scientific endpoints."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from probllada.assets import write_json
from probllada.p2fix.statistics import row_key, summarize

from .evaluation import compare_scores, paired, utility_summary
from .scheduler import digest, read

TABLES = {
    "visible_replacement": "method visible_tokens visible_replacement_rate hamming",
    "probe_distributions": "method family strength candidate_count scored_targets",
    "future_completion_metrics": "method position candidate_count missing_reason",
    "future_readouts": "method position readout uncertainty_score is_error confidence",
    "future_trajectory_metrics": "trajectory position step progress prediction current_confidence",
    "commitment_value": "method strategy step position candidate_count",
    "counterfactual_results": "step target replacement utility baseline_correct method_correct",
    "analytical_covariance_metrics": "method lexical_trace completion_trace relative_l2",
    "fixed_count_covariance": "method n k pair_indicator_covariance count_variance",
    "matched_mc_fidelity": "method distribution center boundary k relative_l2",
    "mean_shift_diagnostics": "method distribution center input_shift_norm output_shift_norm",
    "tangent_results": "method distribution center boundary jvp_count relative_l2",
    "vjp_results": "method distribution center boundary vjp_count relative_l2",
    "residual_covariance": "method boundary cross_norm empirical_cross_norm",
    "decision_projection": "method projection relative_l2 mean_empirical_flip mean_predicted_flip",
    "negative_controls": "control beta position score is_error",
    "exponent_sweep": "control beta position score is_error",
    "generation_results": "strategy correct answer length steps forward_rows wall_seconds",
    "remasking_results": "strategy baseline_correct method_correct deployment_forward_rows",
    "diversification_results": "method candidate_count pass_at_1 pass_at_4 pass_at_8 wall_seconds",
    "compute_matched_results": "method baseline same_steps same_forward_rows same_candidate_rows",
    "runtime_profile": "method strategy wall_seconds full_forwards forward_rows jvp_count vjp_count",
}
JSONL = {"generation_results", "counterfactual_results"}
PARQUET = {"future_readouts", "future_trajectory_metrics"}
COMMON = ["state_id", "partition", "cluster", "dataset", "sample_id", "stage", "task", "split"]


def json_lines(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)


def csv_table(path, rows, fields=()):
    fields = list(dict.fromkeys([*fields, *(key for row in rows for key in row)]))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v
                          for k, v in row.items()} for row in rows)


def export(run, jobs):
    root = run / "results/p4"
    all_tables = defaultdict(list)
    manifest = []
    for job in jobs:
        state_id = job["key"]
        metadata = {"state_id": state_id, **{name: job[name] for name in COMMON[1:]}}
        sample = run / "samples" / f"{state_id}.json"
        failure = run / "failures" / f"{state_id}.json"
        status = "completed" if sample.is_file() else "failed" if failure.is_file() else "pending"
        manifest.append({**metadata, "status": status,
                         **({"reason": read(failure).get("reason")} if status == "failed" else {})})
        if status != "completed":
            continue
        for name, rows in read(sample)["tables"].items():
            all_tables[name].extend({**metadata, **row} for row in rows)
    for name, expected in TABLES.items():
        rows = all_tables[name]
        fields = list(dict.fromkeys(COMMON + expected.split() + [key for r in rows for key in r]))
        if name in JSONL:
            json_lines(root / f"{name}.jsonl", rows)
        elif name in PARQUET:
            table = pa.table({key: [row.get(key) for row in rows] for key in fields})
            pq.write_table(table, root / f"{name}.parquet", compression="zstd")
        else:
            csv_table(root / f"{name}.csv", rows, fields)
    json_lines(root / "manifest.jsonl", manifest)
    json_lines(root / "failures.jsonl", (read(path) for path in sorted((run / "failures").glob("*.json"))))
    write_json(root / "schema.json", {
        "common": COMMON, "tables": {name: fields.split() for name, fields in TABLES.items()},
        "empty_outputs": "schema only, no measured outcomes",
    })


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def generation_stats(rows, seed, resamples):
    groups = defaultdict(list)
    anchors = {(r["partition"], r["state_id"]): r for r in rows if r["strategy"] == "confidence"}
    for r in rows:
        groups[r["partition"], r["length"], r["steps"], r["strategy"]].append(r)
    results, comparisons = [], []
    for (fold, length, steps, method), data in groups.items():
        if data[0].get("candidate") is not None:
            continue
        group = {"partition": fold, "length": length, "steps": steps, "strategy": method}
        baseline = [anchors.get((fold, r["state_id"])) for r in data]
        records = [{"cluster": row["cluster"], "method_correct": row["correct"],
                    "baseline_correct": ref["correct"] if ref else None}
                   for row, ref in zip(data, baseline, strict=True)]
        results.append({
            **group, "questions": len(data), "accuracy": statistics.mean(r["correct"] for r in data),
            "exact_match": statistics.mean(r["exact_match"] for r in data),
            "official_exact_match": statistics.mean(r["official_exact_match"] for r in data),
            "legacy_accuracy": statistics.mean(r["legacy_correct"] for r in data),
            "parse_failure_rate": statistics.mean(r["parse_failure"] for r in data),
            "extractor_disagreement_rate": statistics.mean(r["extractors_disagree"] for r in data),
            "truncation_rate": statistics.mean(r["truncated"] for r in data),
            "mean_actual_length": statistics.mean(r["actual_length"] for r in data),
            "median_wall_seconds": statistics.median(r["wall_seconds"] for r in data),
            "median_forward_rows": statistics.median(r["forward_rows"] for r in data),
            **paired(records, seed=seed, resamples=resamples),
        })
        for comparator in {x["strategy"] for r in data for x in rows
                           if x["state_id"] == r["state_id"] and x["strategy"] != method and
                           (x["strategy"].startswith("confidence") or x["strategy"] == "margin")}:
            refs = {(r["partition"], r["state_id"]): r for r in rows if r["strategy"] == comparator}
            comparisons.append({
                **group, "baseline": comparator, **paired([
                    {"cluster": r["cluster"], "method_correct": r["correct"],
                     "baseline_correct": (ref := refs.get((fold, r["state_id"]))) and ref["correct"]}
                    for r in data], seed=seed, resamples=resamples),
            })
    return results, comparisons


def summarize_run(root, seed=42, resamples=2000):
    if not (root / "manifest.jsonl").exists():
        raise ValueError("No recorded P4 execution manifest")
    generation = read_jsonl(root / "generation_results.jsonl")
    if generation:
        rows, comparisons = generation_stats(generation, seed, resamples)
        csv_table(root / "generation_summary.csv", rows, ["partition", "strategy", "accuracy"])
        csv_table(root / "paired_comparisons.csv", comparisons, ["partition", "strategy", "baseline"])
        if (root / "remasking_results.csv").exists():
            remask = defaultdict(list)
            for row in csv_rows(root / "remasking_results.csv"):
                remask[row["partition"], row["strategy"]].append({
                    **row, "baseline_correct": row["baseline_correct"] == "True",
                    "method_correct": row["method_correct"] == "True", "extra_seconds": float(row["extra_seconds"]),
                })
            csv_table(root / "remasking_summary.csv", [
                {"partition": fold, "strategy": method, **utility_summary(rows, seed, resamples)}
                for (fold, method), rows in remask.items()], ["partition", "strategy", "pairs"])
    source = read_jsonl(root / "counterfactual_results.jsonl")
    buckets = defaultdict(list)
    for row in source:
        if row.get("utility") is not None:
            buckets[row["partition"]].append(row)
    utility = []
    for fold, rows in buckets.items():
        utility.append({"partition": fold, "readout": "net_intervention",
                        **utility_summary(rows, seed, resamples), "skipped": sum(
                            item.get("utility") is None and item["partition"] == fold for item in source)})
        predictors = {"target_confidence", "target_margin"} | {
            field for row in rows for field in row if field.endswith(("_risk", "_value", "_mi", "_flip"))}
        for name in sorted(predictors):
            for endpoint in ("beneficial", "harmful"):
                values = [{"is_error": row["utility"] == (1 if endpoint == "beneficial" else -1),
                           "uncertainty_score": (-row[name] if name in {"target_confidence", "target_margin"} else row[name])
                           if row.get(name) is not None else None,
                           "state_id": row["state_id"], "cluster": row["cluster"], "position": row["target"]}
                          for row in rows]
                utility.append({"partition": fold, "readout": name, "endpoint": endpoint,
                                **summarize(values),
                                **utility_summary([row for row in rows if row.get(name) is not None], seed, resamples)})
    csv_table(root / "counterfactual_summary.csv", utility, ["partition", "readout", "pairs"])
    intervals = []
    file = root / "future_readouts.parquet"
    if file.exists():
        groups = defaultdict(list)
        for batch in pq.ParquetFile(file).iter_batches():
            for row in batch.to_pylist():
                if row["readout"] == "future_consensus_token":
                    continue
                groups[row["partition"], row["method"], row["readout"]].append(row)
        for (fold, method, score), rows in groups.items():
            for subset in ("all", "confidence_ge_0.95"):
                use = rows if subset == "all" else [r for r in rows if r["confidence"] >= .95]
                if use:
                    refs = {row_key(r): 1 - r["confidence"] for r in use}
                    intervals.append({"partition": fold, "method": method, "readout": score, "subset": subset,
                                      **compare_scores(use, refs, seed=seed, resamples=resamples)})
    csv_table(root / "bootstrap_ci.csv", intervals, ["partition", "method", "readout", "subset"])
    print(f"Summarized {len(generation)} actual generations, {len(source)} interventions and {len(intervals)} score groups")


def freeze(root, destination, *, limit=3):
    status = read(root / "status.json")
    environment = read(root / "environment.json")
    audit = read(root / "protocol_audit.json")
    if status["state"] != "completed" or environment["profile"] != "pilot" or not 1 <= limit <= 3:
        raise ValueError("Freeze only a completed exploration pilot with up to three methods")
    results = csv_rows(root / "generation_summary.csv")
    comparisons = csv_rows(root / "paired_comparisons.csv")
    methods = {policy["name"]: policy for policy in environment["params"]["policies"]}
    ranked = []
    for row in results:
        if row["partition"] != "exploration" or row["strategy"] not in methods or row["length"] != "128":
            continue
        same = [item for item in comparisons if item["strategy"] == row["strategy"] and item["length"] == "128"
                and item["baseline"] in {"confidence", "margin", "confidence_64_steps"}
                and item["pairs"] == row["questions"] and item.get("paired_difference")]
        if not same:
            continue
        strongest = min(float(item["paired_difference"]) for item in same)
        if strongest > 0:
            ranked.append((strongest, float(row["accuracy"]), row["strategy"]))
    chosen = [methods[name] for _, _, name in sorted(ranked, reverse=True)[:limit]]
    write_json(destination, {"commit": environment["commit"], "source_partition": "exploration",
                             "source_run": status["run_id"], "policies": chosen,
                             "confirm": bool(chosen), "confirmation_ids_sha256":
                             digest(audit["partitions"]["confirmation"])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--freeze", type=Path)
    args = parser.parse_args()
    summarize_run(args.root, args.seed, args.bootstrap)
    if args.freeze:
        freeze(args.root, args.freeze)


if __name__ == "__main__":
    main()
