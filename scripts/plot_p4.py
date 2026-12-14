#!/usr/bin/env python3
"""Plot only recorded P4 results."""

import argparse
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq


SPECS = (
    ("original_future", "bootstrap_ci.csv", "method", "auroc", "readout",
     "Original and future probe discrimination", "bar"),
    ("future_stability", "future_trajectory_metrics.parquet", "progress", "prediction_changed", "trajectory",
     "Prediction changes before commitment", "line"),
    ("adaptation_value", "future_readouts.parquet", "", "uncertainty_score", "method",
     "Adaptation value on masked targets", "hist"),
    ("risk_utility", "counterfactual_results.jsonl", "future_random_adaptation_value", "utility", "partition",
     "Adaptation value and matched intervention outcome", "scatter"),
    ("commit_defer", "counterfactual_summary.csv", "partition", "paired_difference", "",
     "Paired defer gains with 95% intervals", "bar"),
    ("high_confidence_errors", "future_trajectory_metrics.parquet", "progress", "is_error", "trajectory",
     "Answer error rate among high-confidence predictions", "line"),
    ("covariance_sources", "analytical_covariance_metrics.csv", "method", "trace", "source",
     "Input covariance trace by source", "bar"),
    ("gaussian_jvp", "tangent_results.csv", "center", "relative_l2", "method",
     "Matched Gaussian covariance and JVP", "bar"),
    ("discrete_jvp", "tangent_results.csv", "center", "relative_l2", "method",
     "Matched discrete covariance and JVP", "bar"),
    ("decision_fidelity", "decision_projection.csv", "projection", "relative_l2", "method",
     "Fixed-margin variance fidelity", "bar"),
    ("residual_covariance", "residual_covariance.csv", "boundary", "norm", "source",
     "Empirical and tangent residual covariance", "bar"),
    ("exponent_sweep", "exponent_sweep.csv", "beta", "auroc", "control",
     "Margin–variance exponent and discrimination", "line"),
    ("accuracy_latency", "generation_summary.csv", "median_wall_seconds", "accuracy", "partition",
     "Generation accuracy and synchronized latency", "scatter"),
    ("compute_matched", "compute_matched_results.csv", "baseline", "net", "method",
     "Paired accuracy under matched forward rows", "bar"),
    ("remasking", "remasking_summary.csv", "strategy", "transitions", "source",
     "Beneficial and harmful remasking transitions", "bar"),
    ("pass_at_k", "diversification_results.csv", "wall_seconds", "coverage", "source",
     "Oracle Pass@k and continuation compute", "scatter"),
    ("token_heatmap", "future_readouts.parquet", "position", "uncertainty_score", "readout",
     "Per-token uncertainty on one observed state", "heat"),
)


def read_rows(path):
    if not path.is_file():
        return []
    if path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if path.suffix == ".parquet":
        return pq.read_table(path).to_pylist()
    raise ValueError(f"Unknown measured output {path}")


def number(value):
    if value is None or value == "":
        return None
    if value in ("True", "False"):
        return float(value == "True")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def transform(name, rows):
    if name == "original_future":
        return [r for r in rows if r.get("subset") == "all" and r.get("readout") in
                {"future_flip", "future_anchor_risk", "adaptation_value", "information_value"}]
    if name == "adaptation_value":
        return [r for r in rows if r.get("readout") == "adaptation_value"]
    if name == "commit_defer":
        return [r for r in rows if r.get("readout") == "net_intervention"]
    if name == "high_confidence_errors":
        return [r for r in rows if (number(r.get("current_confidence")) or 0) >= .95]
    if name == "covariance_sources":
        return [{**r, "source": src, "trace": r.get(src + "_trace")} for r in rows for src in ("lexical", "completion")]
    if name in {"gaussian_jvp", "discrete_jvp"}:
        return [r for r in rows if r.get("distribution") == name.split("_")[0]]
    if name == "residual_covariance":
        return [{**r, "source": src, "norm": r.get(field)} for r in rows
                for src, field in (("empirical", "empirical_cross_norm"), ("tangent", "cross_norm"))]
    if name == "compute_matched":
        return [{**r, "net": number(r["method_correct"]) - number(r["baseline_correct"])}
                for r in rows if r.get("protocol_match") == "True" and r.get("same_forward_rows") == "True"]
    if name in {"remasking", "pass_at_k"}:
        choices = (("incorrect_to_correct", "correct_to_incorrect") if name == "remasking"
                   else ("pass_at_1", "pass_at_4", "pass_at_8"))
        field = "transitions" if name == "remasking" else "coverage"
        return [{**r, "source": key, field: r.get(key)} for r in rows for key in choices if r.get(key) is not None]
    if name == "token_heatmap":
        first = next((r["state_id"] for r in rows if r.get("uncertainty_score") is not None), None)
        return [r for r in rows if r["state_id"] == first and r["readout"] in
                {"future_flip", "future_anchor_risk", "adaptation_value", "information_value", "future_mi"}]
    if name == "exponent_sweep":
        from probllada.p2fix.statistics import summarize
        from collections import defaultdict
        groups = defaultdict(list)
        for row in rows:
            groups[row["control"], row["beta"]].append({
                "uncertainty_score": number(row["score"]), "is_error": row["is_error"] == "True",
                "state_id": row["state_id"], "cluster": row["cluster"],
            })
        return [{"control": control, "beta": beta, "auroc": summarize(values)["auroc"]}
                for (control, beta), values in groups.items()]
    return rows


def plot(root, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from collections import defaultdict

    cache, status = {}, {}
    for name, file, x, y, category, title, kind in SPECS:
        if file not in cache:
            cache[file] = read_rows(root / file)
        rows = [r for r in transform(name, cache[file]) if number(r.get(y)) is not None and
                (x == "" or r.get(x) not in (None, ""))]
        if not rows:
            status[name] = "no available results"
            continue
        fig, ax = plt.subplots(figsize=(8.3, 4.6), layout="constrained")
        groups = defaultdict(list)
        for row in rows:
            groups[row.get(category, "")].append(row)
        if kind == "heat":
            positions = sorted({r[x] for r in rows})
            values = np.full((len(groups), len(positions)), np.nan)
            for i, items in enumerate(groups.values()):
                for r in items:
                    values[i, positions.index(r[x])] = number(r[y])
            img = ax.imshow(values, aspect="auto", interpolation="none")
            ax.set_yticks(range(len(groups)), list(groups))
            ax.set_xticks(range(0, len(positions), max(1, len(positions)//16)),
                          positions[::max(1, len(positions)//16)])
            fig.colorbar(img, ax=ax)
        else:
            for label, items in groups.items():
                if kind == "hist":
                    ax.hist([number(r[y]) for r in items], label=label, alpha=.55)
                elif kind == "scatter":
                    ax.scatter([number(r[x]) for r in items], [number(r[y]) for r in items], label=label, alpha=.65)
                else:
                    aggregate = defaultdict(list)
                    for r in items:
                        aggregate[r[x]].append(number(r[y]))
                    keys = sorted(aggregate, key=float) if kind == "line" else list(aggregate)
                    values = [np.mean(aggregate[key]) for key in keys]
                    if kind == "line":
                        ax.plot([float(k) for k in keys], values, marker=".", label=label)
                    else:
                        labels = [f"{key} · {label}" if label else str(key) for key in keys]
                        bars = ax.barh(labels, values)
                        if name == "commit_defer":
                            for bar, item in zip(bars, items, strict=False):
                                lo, hi = number(item.get("lo")), number(item.get("hi"))
                                if lo is not None and hi is not None:
                                    ax.hlines(bar.get_y() + bar.get_height()/2, lo, hi, color="#222222")
            if category and kind in {"hist", "scatter", "line"}:
                ax.legend(loc="best", fontsize=8)
            ax.set_xlabel((y if kind == "bar" else x or y).replace("_", " "))
            if kind != "bar":
                ax.set_ylabel(("observations" if kind == "hist" else y).replace("_", " "))
        ax.set_title(title, loc="left")
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{name}.png", dpi=160)
        plt.close(fig)
        status[name] = "rendered"
    if out.exists():
        (out / "plot_manifest.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    available = sum(v == "rendered" for v in status.values())
    print(f"{available}/{len(SPECS)} measured plots rendered" if available else "no available results")
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plot(args.results, args.output or args.results / "figures")
