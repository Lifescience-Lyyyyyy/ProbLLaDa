"""Render only measured P2-Fix/P3 figure panels from local result artifacts."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq


def rows(root, name):
    path = root / (name + ".csv")
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def number(row, key):
    item = row.get(key)
    try:
        value = float(item)
        return value if np.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def grouped(data, key, value):
    result = defaultdict(list)
    for row in data:
        n = number(row, value)
        if n is not None:
            result[row[key]].append(n)
    return result


class Figures:
    def __init__(self, output):
        self.output = output
        self.output.mkdir(parents=True, exist_ok=True)
        self.manifest = {}
        plt.rcParams.update({"figure.dpi": 145, "font.family": "DejaVu Sans", "font.size": 9,
                             "axes.spines.top": False, "axes.spines.right": False,
                             "axes.titleweight": "bold", "savefig.bbox": "tight"})

    def figure(self, name, title, draw, measured, size=(7.4, 4.4)):
        if not measured:
            self.manifest[name] = {"status": "missing_measured_data"}
            return
        fig, ax = plt.subplots(figsize=size, layout="constrained")
        ax.set_title(title, loc="left", pad=12)
        draw(ax)
        file = self.output / f"{name}.png"
        fig.savefig(file)
        plt.close(fig)
        self.manifest[name] = {"status": "rendered", "path": file.name}


def bars(ax, data, key, value, x_label, *, chance=False, interval=None):
    picks = sorted((row for row in data if number(row, value) is not None), key=lambda row: float(row[value]))
    ax.barh(range(len(picks)), [float(row[value]) for row in picks], color="#326d85")
    ax.set_yticks(range(len(picks)), [row[key].replace("_", " ") for row in picks])
    if interval:
        for idx, row in enumerate(picks):
            lo, hi = (number(row, field) for field in interval)
            if lo is not None and hi is not None:
                ax.hlines(idx, lo, hi, linewidth=1.3, color="#3c251b")
    ax.set_xlabel(x_label)
    if chance:
        ax.axvline(0.5, color="#6a6460", linewidth=0.9, linestyle=":")
        ax.set_xlim(0, 1)


def lines(ax, data, series, x, y, xlabel, ylabel, *, log=False):
    contents = defaultdict(lambda: defaultdict(list))
    for row in data:
        xx, yy = number(row, x), number(row, y)
        if xx is not None and yy is not None and (yy > 0 or not log):
            contents[row.get(series, "Observed")][xx].append(yy)
    for label, values in sorted(contents.items()):
        xs = sorted(values)
        ax.plot(xs, [np.mean(values[k]) for k in xs], marker="o", ms=3, label=label.replace("_", " "))
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if log:
        ax.set_yscale("log")
    if len(contents) > 1:
        ax.legend(frameon=False, fontsize=8)


def scatter(ax, data, x, y, xlabel, ylabel, series=None):
    groups = defaultdict(list)
    for row in data:
        xx, yy = number(row, x), number(row, y)
        if xx is not None and yy is not None:
            groups[row.get(series, "Observed")].append((xx, yy))
    for key, pairs in groups.items():
        pos = np.array(pairs)
        ax.scatter(pos[:, 0], pos[:, 1], s=17, alpha=0.7, label=key.replace("_", " "))
    ax.set(xlabel=xlabel, ylabel=ylabel)
    if len(groups) > 1:
        ax.legend(frameon=False, fontsize=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("p2", type=Path)
    parser.add_argument("--p3", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.p2
    figures = Figures(args.output or root / "figures")
    metrics = [row for row in rows(root, "mc_readout_results")
               if row["partition"] == "exploration" and number(row, "auroc") is not None]
    primary = [row for row in metrics if row["propagation"] == "full_mc" and row["initialization"] == "original"]
    max_k = max((int(row["k"]) for row in primary), default=0)
    primary = [row for row in primary if int(row["k"]) == max_k] + [row for row in metrics
                                                                  if row["initialization"] == "anchor"]
    figures.figure("01_readout_auroc", "Error-detection readouts on exploration data",
                   lambda ax: bars(ax, primary, "readout", "auroc", "Pooled AUROC with 95% cluster CI",
                                   chance=True, interval=("auroc_lo", "auroc_hi")),
                   primary, size=(7.2, max(4, len(primary) * .24)))
    init = [row for row in metrics if row["readout"] == "hidden_std"
            and ((row["k"] == "8" and row["propagation"] == "full_mc") or row["boundary"] == "0")]
    figures.figure("02_initialization", "Initialization screening with hidden standard deviation",
                   lambda ax: bars(ax, init, "initialization", "auroc", "Pooled AUROC", chance=True),
                   init, size=(7.2, max(4, len(init) * .24)))
    layer = rows(root, "layer_fidelity")
    paired = [r for r in layer if r["boundary"] == "8" and r["variant"] in ("p0", "p3")]
    figures.figure("03_mc_vs_analytical", "Empirical and analytical variance at matched layers",
                   lambda ax: scatter(ax, paired, "empirical_variance", "analytical_variance",
                                      "Monte Carlo mean variance", "Analytical mean variance", "variant"), paired)
    controls = [r for r in metrics if r["readout"] in ("hidden_std", "flip") and r["k"] == "8"
                and r["initialization"] in ("self", "context_self_matched", "original")]
    for row in controls:
        row["label"] = f"{row['initialization']}, {row['readout']}"
    figures.figure("04_self_context", "Self-only and target-protected context probes",
                   lambda ax: bars(ax, controls, "label", "auroc", "Pooled AUROC", chance=True), controls)
    trajectories = [{**r, "method": label, "variance": r[key]} for r in paired
                    for label, key in ((r["variant"], "analytical_variance"), ("Monte Carlo", "empirical_variance"))]
    figures.figure("05_layer_variance", "Mean variance along the suffix after boundary 8",
                   lambda ax: lines(ax, trajectories, "method", "layer", "variance", "Block boundary",
                                    "Mean coordinate variance", log=True), trajectories)
    sweep = rows(root, "boundary_sweep")
    curves = [{**r, "suffix": 32 - int(r["boundary"])} for r in sweep if r["variant"] in ("p0", "p3")]
    figures.figure("06_suffix_error", "Variance fidelity versus analytical suffix length",
                   lambda ax: lines(ax, curves, "variant", "suffix", "relative_l2", "Analytical layers",
                                    "Mean relative L2 error"), curves)
    figures.figure("07_variance_scale", "Variance scale relative to matched Monte Carlo",
                   lambda ax: lines(ax, curves, "variant", "boundary", "scale_ratio", "Block boundary",
                                    "Mean analytical to MC scale ratio", log=True), curves)
    at24 = [r for r in sweep if r["boundary"] == "24" and r["variant"] in ("p0", "p1", "p2", "p3")]
    composite = [{"name": key, "error": np.mean(values)} for key, values in grouped(at24, "variant", "relative_l2").items()]
    figures.figure("08_composite_attention", "Composite attention ablation at boundary 24",
                   lambda ax: bars(ax, composite, "name", "error", "Mean final relative L2 error"), composite)
    ops = rows(root, "operator_diagnostics")
    swiglu = [r for r in ops if r["operator"] == "swiglu"]
    figures.figure("09_swiglu_covariance", "Layer-local SwiGLU covariance ablation",
                   lambda ax: lines(ax, swiglu, "variant", "layer", "relative_l2", "Block", "Local relative L2 error"), swiglu)
    residual = rows(root, "residual_covariance")
    def heatmap(ax):
        data = defaultdict(list)
        for row in residual:
            data[(int(row["layer"]), row["sublayer"])].append(json.loads(row["token_signed_covariance"]))
        width = max(len(x) for group in data.values() for x in group)
        labels, matrix = [], []
        for (layer_id, site), group in sorted(data.items()):
            padded = np.full((len(group), width), np.nan)
            for idx, example in enumerate(group):
                padded[idx, :len(example)] = example
            matrix.append(np.nanmean(padded, axis=0, where=np.isfinite(padded)))
            labels.append(f"{layer_id} {site}")
        bound = max(np.nanmax(np.abs(matrix)), 1e-12)
        image = ax.imshow(matrix, aspect="auto", cmap="RdBu_r", vmin=-bound, vmax=bound)
        ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel="Position")
        ax.figure.colorbar(image, ax=ax, label="Mean signed covariance")
    figures.figure("10_residual_covariance", "Signed attention and MLP residual covariance", heatmap, residual)
    mismatch = [number(r, "mean_mismatch_rms") for r in curves if r["variant"] == "p0"
                and number(r, "mean_mismatch_rms") is not None]
    def histogram(ax):
        ax.hist(mismatch, bins=14, color="#326d85")
        ax.set(xlabel="Candidate mean minus native anchor RMS", ylabel="Observed states × boundaries")
    figures.figure("11_mean_mismatch", "Candidate center displacement", histogram, mismatch)
    precision = [{**r, "depth_label": f"Boundary {r['boundary']}"} for r in rows(root, "precision_audit")
                 if r["n"] == "256" and number(r, "zero_fraction") is not None]
    figures.figure("12_bf16_distortion", "Gaussian perturbations rounded to zero in BF16",
                   lambda ax: lines(ax, precision, "depth_label", "scale", "zero_fraction", "Noise scale",
                                    "Zero post-cast fraction"), precision)
    decisions = [r for r in metrics if r["initialization"] == "original" and r["boundary"] == "24"
                 and r["propagation"] == "diagonal_p3" and r["readout"] in (
                     "hidden_std", "raw_decision_variance", "standardized_margin_risk", "gaussian_top16_max")]
    decisions += [r for r in metrics if r["initialization"] == "anchor"]
    figures.figure("13_decision_risk", "Hidden uncertainty versus decision-directed risk",
                   lambda ax: bars(ax, decisions, "readout", "auroc", "Pooled AUROC", chance=True), decisions)
    negatives = [r for r in metrics if r["initialization"] == "original" and r["boundary"] == "24"
                 and r["propagation"] == "diagonal_p3" and r["readout"] in ("standardized_margin_risk",
                    "shuffled_variance_margin", "isotropic_variance_margin", "constant_variance_margin")]
    figures.figure("14_negative_controls", "Decision variance compared with matched controls",
                   lambda ax: bars(ax, negatives, "readout", "auroc", "Pooled AUROC", chance=True), negatives)
    conditioned = [r for r in rows(root, "confidence_conditioned") if r["partition"] == "exploration"
                   and ((r["initialization"] == "anchor" and r["readout"] in ("confidence", "entropy"))
                        or (r["initialization"] == "original" and r["readout"] in ("flip", "probe_mi")
                            and r["k"] == str(max_k)))]
    figures.figure("15_confidence_conditioned", "Error detection within anchor-confidence bins",
                   lambda ax: lines(ax, conditioned, "readout", "confidence_min", "auroc",
                                    "Lower edge of anchor-confidence bin", "Pooled AUROC"), conditioned)
    lex = [r for r in rows(root, "initialization_results") if r["method"].startswith("mixed_top") and r.get("lexical_trace")]
    sources = [{**r, "source": label, "mean_trace": r[key]} for r in lex
               for label, key in (("Lexical", "lexical_trace"), ("Corruption", "corruption_trace"))]
    figures.figure("16_covariance_sources", "Lexical and corruption covariance at the embedding",
                   lambda ax: lines(ax, sources, "source", "k", "mean_trace", "Categorical top-k",
                                    "Mean covariance trace", log=True), sources)
    tangent = [r for r in rows(root, "tangent_results") if "relative_l2" in r and r["method"] != "fd_epsilon_check"]
    shortlist = [r for r in tangent if r["boundary"] in ("24", "30") and r["seed"] == "43"]
    figures.figure("17_tangent_fidelity", "Tangent fidelity by probe count",
                   lambda ax: lines(ax, shortlist, "method", "k", "relative_l2", "Probes", "Mean relative L2 error"),
                   shortlist)
    pareto = [{**r, "family": "Analytical", "cost": r.get("wall_seconds")} for r in sweep if r.get("wall_seconds")]
    pareto += [{**r, "family": "Tangent nested pass",
                "cost": r.get("prefix_wall_seconds") or r["total_nested_wall_seconds"]} for r in tangent]
    def frontier(ax):
        scatter(ax, pareto, "cost", "relative_l2", "Synchronized compute region (s)", "Relative L2 error", "family")
        seen = 1e20
        best = []
        for x, y in sorted((number(row, "cost"), number(row, "relative_l2")) for row in pareto):
            if y < seen:
                best.append((x, y))
                seen = y
        if best:
            ax.plot(*zip(*best, strict=True), color="#333333", linewidth=1)
        ax.set_xscale("log")
    figures.figure("18_fidelity_runtime", "Measured variance fidelity and runtime", frontier, pareto)
    generation = rows(args.p3, "generation_summary") if args.p3 is not None else []
    figures.figure("19_generation_compute", "Preliminary accuracy and generation cost",
                   lambda ax: scatter(ax, generation, "median_latency_seconds", "accuracy", "Median latency (s)",
                                      "Development accuracy", "partition"), generation)
    intervention = [{**r, "label": f"{r['strategy']} · {r['partition']} (n={r['questions']})"}
                    for r in generation if r["strategy"].startswith("remask_")]
    figures.figure("20_counterfactual", "Same-state remasking versus original generation",
                   lambda ax: bars(ax, intervention, "label", "paired_delta", "Paired correctness change with 95% CI",
                                   interval=("paired_lo", "paired_hi")),
                   intervention, size=(8.3, max(4, len(intervention) * .28)))
    heat_rows = []
    token_path = root / "token_metrics.parquet"
    if token_path.is_file():
        chosen = None
        columns = ["state_id", "position", "partition", "initialization_method", "propagation_method",
                   "readout_method", "candidate_count", "boundary_layer", "uncertainty_score"]
        for batch in pq.ParquetFile(token_path).iter_batches(columns=columns):
            for row in batch.to_pylist():
                if row["partition"] != "exploration" or row["uncertainty_score"] is None:
                    continue
                chosen = chosen or row["state_id"]
                if row["state_id"] != chosen:
                    continue
                if row["readout_method"] in ("confidence", "entropy", "hidden_std", "flip", "probe_mi") and (
                    row["initialization_method"] == "anchor" or
                    (row["initialization_method"] in ("original", "context") and row["candidate_count"] == 8)
                ):
                    heat_rows.append(row)
    def token_heat(ax):
        values = defaultdict(dict)
        for row in heat_rows:
            key = f"{row['initialization_method']} · {row['propagation_method']} · {row['readout_method']}"
            values[key][row["position"]] = row["uncertainty_score"]
        positions = sorted({pos for score in values.values() for pos in score})
        matrix = [[score.get(pos, np.nan) for pos in positions] for score in values.values()]
        from probllada.p2fix.statistics import normalized_ranks
        for data in matrix:
            present = np.isfinite(data)
            if present.any():
                for idx, value in zip(np.flatnonzero(present), normalized_ranks(np.array(data)[present]), strict=True):
                    data[idx] = value
        image = ax.imshow(matrix, aspect="auto", vmin=0, vmax=1, cmap="viridis")
        ticks = range(0, len(positions), max(1, len(positions) // 10))
        ax.set(yticks=range(len(matrix)), yticklabels=list(values), xlabel="Masked token position",
               xticks=list(ticks), xticklabels=[positions[idx] for idx in ticks])
        ax.figure.colorbar(image, ax=ax, label="Within-readout uncertainty rank")
    figures.figure("21_token_uncertainty", "Token uncertainty on the first exploration state", token_heat, heat_rows)
    (figures.output / "plot_manifest.json").write_text(json.dumps(figures.manifest, indent=2) + "\n")
    print(sum(item["status"] == "rendered" for item in figures.manifest.values()), "measured figures")


if __name__ == "__main__":
    main()
