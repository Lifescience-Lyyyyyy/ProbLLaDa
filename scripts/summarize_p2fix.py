"""Summarize P2-Fix/P3 outputs and freeze exploration-only choices."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from probllada.assets import write_json
from probllada.p2fix.runner import write_rows
from probllada.p2fix.statistics import bootstrap, fuse, identity, row_key, summarize

METHOD_COLUMNS = ("initialization", "propagation", "boundary", "k", "readout")
PLOT_READOUTS = {"hidden_std", "hidden_rms", "hidden_relative", "flip", "variation_ratio",
                 "probe_mi", "predictive_entropy", "margin_variance", "margin_flip",
                 "margin_standardized", "restricted_flip_top2", "anchor_probability_loss"}
P3_READOUTS = PLOT_READOUTS - {"hidden_std", "hidden_rms", "hidden_relative", "variation_ratio"}


def median_or_none(values):
    return statistics.median(values) if values else None


def latency_index(root):
    timings = defaultdict(list)
    path = root / "runtime_profile.csv"
    if not path.exists():
        return timings
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            timings[row["state_id"], row["method"]].append(row)
    return timings


def cuda_cost(rows, method, timings):
    init, prop, boundary, _, readout = method
    if init == "anchor":
        label = "anchor"
    elif prop in {"boundary", "full_mc", "none"}:
        label = init
    elif init == "original_v0":
        label = "v0_rerun"
    elif init == "original" and prop.startswith("diagonal_"):
        label = f"sweep_{prop.removeprefix('diagonal_').removesuffix('_shift')}_{boundary}"
    elif "_top" in init:
        name, _, top = init.rpartition("_top")
        label = f"{name}_{top}"
    elif prop in {"math_sdpa_jvp", "central_fd"}:
        label = f"{init}_43_rademacher"
    else:
        label = init.split(":", 1)[0]
    states = {row["state_id"] for row in rows}
    confirmed_label = f"confirmation_{init}_{prop.removeprefix('diagonal_')}"
    entries = [entry for state in states for entry in (
        timings.get((state, label)) or timings.get((state, confirmed_label), [])
    )]
    return {
        "measured_regions": len(entries),
        "median_cuda_seconds": median_or_none([float(r["cuda_event_seconds"]) for r in entries]),
        "p90_cuda_seconds": float(np.quantile([float(r["cuda_event_seconds"]) for r in entries], 0.9))
        if entries else None,
        "median_wall_seconds": median_or_none([float(r["wall_seconds"]) for r in entries]),
        "peak_allocated_bytes": max((int(r["peak_allocated_bytes"]) for r in entries), default=None),
        "peak_reserved_bytes": max((int(r["peak_reserved_bytes"]) for r in entries), default=None),
        "median_full_forwards": median_or_none([int(r["full_forwards"]) for r in entries]),
        "median_forward_rows": median_or_none([int(r["forward_rows"]) for r in entries if r.get("forward_rows")]),
        "median_partial_layers": median_or_none([int(r["partial_layers"]) for r in entries]),
        "median_jvp": median_or_none([int(r["jvp_count"]) for r in entries]),
        "cost_scope": "shared region including all nested prefixes" if prop == "full_mc" else "algorithm region",
    }


def source_groups(root):
    columns = ("partition", "initialization_method", "propagation_method", "boundary_layer", "candidate_count",
               "readout_method", "state_id", "position", "cluster", "is_error", "confidence", "margin",
               "uncertainty_score", "dataset", "task", "token_kind", "missing_reason")
    groups = defaultdict(list)
    for batch in pq.ParquetFile(root / "token_metrics.parquet").iter_batches(columns=columns):
        for row in batch.to_pylist():
            groups[row["partition"], identity(row)].append(row)
    return groups


def all_stats(root, count):
    groups = source_groups(root)
    if not groups:
        return
    timings = latency_index(root)
    anchor = ("anchor", "none", -1, 0, "confidence")
    anchors = {part: {row_key(row): row["uncertainty_score"] for row in rows}
               for (part, method), rows in groups.items() if method == anchor}
    results, paired, conditioned, detailed = [], [], [], []
    confidence_bins = (0.0, 0.5, 0.7, 0.9, 0.95, 1.00000001)

    def compute(groups):
        for (part, method), rows in groups.items():
            keys = {"partition": part, **dict(zip(METHOD_COLUMNS, method, strict=True))}
            calibration = method == anchor or method[-1].startswith("logistic_")
            stats = {**keys, **summarize(rows, calibrated=calibration), **cuda_cost(rows, method, timings)}
            if stats["scored_tokens"] and part in anchors:
                interval = bootstrap(rows, anchors[part], count, seed=20261214)
                paired.append({**keys, **interval})
                stats.update({field: interval.get(field) for field in (
                    "delta_auroc", "delta_auroc_lo", "delta_auroc_hi", "auroc_lo", "auroc_hi",
                    "delta_auprc", "delta_auprc_lo", "delta_auprc_hi", "auprc_lo", "auprc_hi"
                )})
            results.append(stats)
            if method == anchor or method[-1] in PLOT_READOUTS or "risk" in method[-1] or "fusion" in method[-1]:
                for lower, upper in zip(confidence_bins[:-1], confidence_bins[1:], strict=True):
                    subset = [row for row in rows if lower <= row["confidence"] < upper]
                    conditioned.append({**keys, "confidence_min": lower, "confidence_max": min(1, upper),
                                        "eligible_tokens": len(subset), **summarize(subset, calibrated=calibration)})
                breakdown = defaultdict(list)
                for row in rows:
                    breakdown[row["dataset"], row["task"], row["token_kind"]].append(row)
                for (name, task, kind), items in breakdown.items():
                    detailed.append({**keys, "dataset": name, "task": task, "token_kind": kind,
                                     **summarize(items, calibrated=calibration)})

    compute(groups)
    exploration = [r for r in results if r["partition"] == "exploration" and r["auroc"] is not None]
    supported = [r for r in exploration if r["propagation"] == "full_mc" and r["k"] == 4
                 and r["initialization"] in ("original", "context") and r["readout"] in P3_READOUTS
                 and r["clusters"] >= 2 and r.get("delta_auroc") is not None]
    selection = {"status": "no_exploration_candidates", "source_run": root.parent.parent.name}
    if supported:
        # Screen on paired increment, with raw discrimination and support as tie-breakers.
        chosen = max(supported, key=lambda r: (r["delta_auroc"], r["auroc"], r["scored_tokens"]))
        method = tuple(chosen[field] for field in METHOD_COLUMNS)
        selected = [row for (part, kind), rows in groups.items() if kind == method for row in rows]
        generated, fits = fuse(selected, method)
        extra = defaultdict(list)
        for row in generated:
            extra[row["partition"], identity(row)].append(row)
        compute(extra)
        cheap = [r for r in exploration if r["propagation"] in ("diagonal_p0", "diagonal_p1", "diagonal_p2", "diagonal_p3")
                 and r["k"] <= 8 and r["readout"] == "standardized_margin_risk"
                 and isinstance(r.get("delta_auroc"), float)]
        best_cheap = max(cheap, key=lambda row: row["delta_auroc"], default=None)
        selection = {
            "source_run": root.parent.parent.name, "source_split": "exploration",
            "candidate_family": "P3-supported MC readouts at K=4",
            "commitment_method": {"initialization": chosen["initialization"], "readout": chosen["readout"]},
            "exploration_paired_auroc_increment": chosen["delta_auroc"],
            "exploration_ci": [chosen["delta_auroc_lo"], chosen["delta_auroc_hi"]],
            "best_cheap_analytical": {key: best_cheap[key] for key in METHOD_COLUMNS} if best_cheap else None,
            "fits": fits,
        }
        write_json(root / "selection.json", selection)
    write_rows(root / "mc_readout_results.csv", results)
    write_rows(root / "decision_risk_results.csv", (row for row in results if
               row["readout"] in ("confidence", "entropy", "negative_margin") or any(
                   word in row["readout"] for word in ("decision", "risk", "variance", "margin", "fusion"))))
    write_rows(root / "bootstrap_ci.csv", paired)
    write_rows(root / "confidence_conditioned.csv", conditioned)
    write_rows(root / "token_subgroups.csv", detailed)
    comparisons = []
    for part in ("legacy", "exploration", "confirmation"):
        for lhs, lhs_score, rhs, rhs_score in (
            ("context", "flip", "original", "flip"),
            ("context_self_matched", "hidden_std", "self", "hidden_std"),
            ("original", "flip", "original", "hidden_std"),
        ):
            k = 8 if "self" in rhs or "self" in lhs else 4
            left = (lhs, "full_mc", 32, k, lhs_score)
            right = (rhs, "full_mc", 32, k, rhs_score)
            left_rows, right_rows = groups.get((part, left), []), groups.get((part, right), [])
            ref = {row_key(row): row["uncertainty_score"] for row in right_rows
                   if row["uncertainty_score"] is not None}
            if left_rows and ref:
                comparisons.append({"partition": part, "lhs": str(left), "rhs": str(right),
                                    **bootstrap(left_rows, ref, count, 491)})
    for (part, method), left_rows in groups.items():
        if method[-1] != "standardized_margin_risk":
            continue
        for control in ("constant_variance_margin", "shuffled_variance_margin", "isotropic_variance_margin"):
            other = (*method[:-1], control)
            ref = {row_key(row): row["uncertainty_score"] for row in groups.get((part, other), [])
                   if row["uncertainty_score"] is not None}
            if ref:
                comparisons.append({"partition": part, "lhs": str(method), "rhs": str(other),
                                    **bootstrap(left_rows, ref, count, 491)})
    write_rows(root / "paired_comparisons.csv", comparisons)
    leaderboard = []
    for table, accept in {
        "initialization": lambda r: r["propagation"] == "full_mc" and r["k"] in (4, 8)
        and r["readout"] in ("flip", "hidden_std"),
        "error_detection_readout": lambda r: True,
    }.items():
        for part in ("legacy", "exploration", "confirmation"):
            eligible = [r for r in results if r["partition"] == part and r["auroc"] is not None and accept(r)]
            for rank, row in enumerate(sorted(eligible, key=lambda r: r["auroc"], reverse=True)[:15], 1):
                leaderboard.append({"table": table, "rank": rank, **row})
    sweep = root / "boundary_sweep.csv"
    if sweep.exists():
        with sweep.open(newline="", encoding="utf-8") as stream:
            values = list(csv.DictReader(stream))
        units = {row["state_id"]: row["cluster"] for rows in groups.values() for row in rows}
        outcomes = defaultdict(dict)
        for (part, m), rows in groups.items():
            if m[1].startswith("diagonal_") and m[-1] == "hidden_std":
                for row in rows:
                    outcomes[m[1].removeprefix("diagonal_"), m[2], row["state_id"]].setdefault("rows", []).append(row)
        joint = []
        for row in values:
            key = row["variant"], int(row["boundary"]), row["state_id"]
            matched = outcomes.get(key, {}).get("rows", [])
            if matched:
                metric = summarize(matched)
                joint.append({"partition": matched[0]["partition"], "cluster": matched[0]["cluster"], **row,
                              "error_detection_auroc": metric["auroc"], "scored_tokens": metric["scored_tokens"]})
        write_rows(root / "fidelity_utility.csv", joint)
        ranked_variants = defaultdict(list)
        for row in values:
            if row["relative_l2_defined"] == "True":
                ranked_variants[row["variant"], row["boundary"]].append(row)
        estimates = []
        for (name, depth), rows in ranked_variants.items():
            by_cluster = defaultdict(list)
            for row in rows:
                by_cluster[units[row["state_id"]]].append(float(row["relative_l2"]))
            x = [statistics.mean(v) for v in by_cluster.values()]
            uncertainty = interval_mean(x, count=count)
            wall = [float(row["wall_seconds"]) for row in rows if row.get("wall_seconds")]
            estimates.append({"variant": name, "boundary": depth, "states": len(rows),
                              "clusters": len(x), "relative_l2": statistics.mean(x),
                              "relative_l2_lo": uncertainty[0], "relative_l2_hi": uncertainty[1],
                              "median_wall_seconds": median_or_none(wall)})
        for rank, row in enumerate(sorted(estimates, key=lambda r: r["relative_l2"]), 1):
            leaderboard.append({"table": "variance_propagation", "rank": rank, **row})
    write_rows(root / "leaderboard.csv", leaderboard)
    print(json.dumps(selection, ensure_ascii=False))


def interval_mean(values, count=500):
    if len(values) < 2:
        return None, None
    resampled = np.random.default_rng(194).choice(values, (count, len(values)), replace=True).mean(axis=1)
    return tuple(map(float, np.quantile(resampled, (0.025, 0.975))))


def generation_stats(root, count):
    by_strategy, baseline = defaultdict(list), {}
    source = root / "generation_results.jsonl"
    with source.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["strategy"] == "official_confidence":
                baseline[row["state_id"]] = row["correct"]
            fold = "confirmation" if "-confirmation-" in row["state_id"] else "exploration"
            by_strategy[fold, row["strategy"]].append(row)
    summaries = []
    for (fold, strategy), rows in by_strategy.items():
        paired = [int(row["correct"]) - int(baseline[row["state_id"]]) for row in rows]
        outcomes = [row["correct"] for row in rows]
        lo, hi = interval_mean(paired, count)
        acc_lo, acc_hi = interval_mean(outcomes, count)
        summaries.append({"partition": fold, "strategy": strategy, "questions": len(rows),
                          "accuracy": statistics.mean(outcomes), "accuracy_lo": acc_lo, "accuracy_hi": acc_hi,
                          "paired_delta": statistics.mean(paired), "paired_lo": lo, "paired_hi": hi,
                          "incorrect_to_correct": paired.count(1), "correct_to_incorrect": paired.count(-1),
                          "median_latency_seconds": statistics.median(row["wall_seconds"] for row in rows),
                          "p90_latency_seconds": float(np.quantile([row["wall_seconds"] for row in rows], .9)),
                          "median_forward_calls": statistics.median(row["full_forwards"] for row in rows),
                          "median_forward_rows": statistics.median(row.get("forward_rows", row["full_forwards"])
                                                                    for row in rows),
                          "median_candidate_count": statistics.median(row["candidate_count"] for row in rows)})
    write_rows(root / "generation_summary.csv", summaries)
    write_rows(root / "leaderboard.csv", ({"table": "generation_strategy", "rank": rank, **row}
               for rank, row in enumerate(sorted(summaries, key=lambda r: (-r["accuracy"],
                                                                           r["median_latency_seconds"])), 1)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("results", type=Path)
    cli.add_argument("--bootstrap", type=int, default=500)
    args = cli.parse_args()
    if args.bootstrap < 2:
        cli.error("Use at least two resamples")
    if (args.results / "generation_results.jsonl").exists():
        generation_stats(args.results, args.bootstrap)
    else:
        all_stats(args.results, args.bootstrap)


if __name__ == "__main__":
    main()
