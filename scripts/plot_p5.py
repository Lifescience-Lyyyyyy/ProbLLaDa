#!/usr/bin/env python3
"""P5 figures from measured rows only."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


FIGURES = {
    "01_historical_before_after":("rescoring_summary", "strategy", "accuracy", "evaluator", "Historical final-answer accuracy", "history"),
    "02_historical_parse_failure":("rescoring_summary", "strategy", "parse_failure_rate", "evaluator", "Historical parse failure", "history"),
    "03_historical_extractor_accuracy":("rescoring_summary", "evaluator", "accuracy", "strategy", "Historical scoring protocol sensitivity", "history"),
    "04_future_mean_shift":("future_belief_metrics", "method", "auroc", "readout", "Future score and mean-shift discrimination", "score"),
    "05_variance_increment":("future_belief_metrics", "method", "delta_auroc", "readout", "Paired incremental variance discrimination", "variance"),
    "06_deterministic_stochastic":("deterministic_lookahead", "k_requested", "synchronized_forward_seconds", "method", "Lookahead candidates and measured forward latency", "scatter"),
    "07_margin_mean":("scalar_distribution_results", "method", "margin_mean_mae", "", "Directional margin mean fidelity", "bar"),
    "08_decision_variance":("matched_mc_fidelity", "boundary", "relative_l2", "projection", "Decision variance fidelity", "fidelity"),
    "09_gaussian_scalar_nonlinear":("scalar_distribution_results", "method", "flip", "predictor", "Matched pairwise flip rates", "flip"),
    "10_fixed_count_covariance":("fixed_count_directional", "method", "component_variance", "component", "Fixed-count projected variance components", "fixed"),
    "11_precision_perturbation":("precision_audit", "scale", "vanished_fraction", "dtype", "Perturbations lost after casting", "scatter"),
    "12_boundary_depth":("boundary_sweep", "boundary", "relative_l2", "projection", "Matched directional error across boundaries", "fidelity"),
    "13_derivative_runtime":("analytical_vjp_results", "vjp_wall_seconds", "variance_value", "method", "Directional variance and full input VJP latency", "derivative"),
    "14_intervention_sensitivity":("intervention_susceptibility", "predictor", "output_change_auroc", "", "Exploratory prediction of output change", "bar"),
    "15_intervention_transitions":("rescored_counterfactual_summary", "evaluator", "transitions", "direction", "Paired commitment correctness transitions", "transition"),
    "16_controller_reorders":("controller_results", "method", "reorder_rate", "", "Actual commitment reordering", "reorder"),
    "17_accuracy_latency":("accuracy_latency_frontier", "median_wall_seconds", "accuracy", "evaluator", "Historical accuracy and latency", "pareto"),
    "18_remasking_utility":("remasking_results", "method", "utility", "branch", "Measured remasking outcomes", "remask"),
    "19_pass_k":("diversification_results", "method", "coverage", "pass_metric", "Generated candidate coverage", "coverage"),
    "20_covariance_isotropic":("diversification_results", "mean_perturbation_rms", "unique_correct_texts", "method", "Noise magnitude and distinct correct solutions", "scatter"),
}
METHODS={"confidence","margin","future_anchor","future_mi_margin","future_adaptation_0.5","future_information"}
EVALUATORS={"E1","E2","E3","E4"}


def rows(root,name):
    choices=[root/f"{name}.csv",root/"rescoring"/f"{name}.csv"]
    if name=="future_belief_metrics":
        choices+= [root/"historical_future_belief.csv",root/"rescoring/historical_future_belief.csv"]
    if name=="accuracy_latency_frontier":
        choices+= [root/"generation_summary.csv"]
    for path in choices:
        if path.is_file():
            with path.open(newline="",encoding="utf-8") as stream:
                yield from csv.DictReader(stream)
            return


def f(x):
    if x in (None,"","None"):
        return None
    try:
        return float(x)
    except ValueError:
        return None


def expand(mode,data):
    for r in data:
        if mode in {"history","pareto"} and "source" in r:
            if r.get("source")!="p4_pilot" or r.get("length")!="128" or r.get("evaluator") not in EVALUATORS:
                continue
            if r["strategy"] not in METHODS:
                continue
        if mode=="variance" and "variance" not in r.get("readout",""):
            continue
        if mode=="score" and (r.get("subset","all")!="all" or r.get("readout") not in
                              {"confidence","negative_mean_shift","future_anchor_risk"}):
            continue
        if mode=="fidelity":
            for method in ("diagonal","jvp","vjp"):
                if r.get(method):
                    yield {**r,"projection":method,**json.loads(r[method])}
            continue
        if mode=="flip":
            for field in ("gaussian_pairwise_flip","scalar_pairwise_flip","nonlinear_pairwise_flip"):
                if r.get(field):
                    values=json.loads(r[field])
                    yield {**r,"predictor":field,"flip":statistics.mean(values)}
            continue
        if mode=="fixed":
            for field in ("lexical_variance","completion_variance"):
                if r.get(field):
                    yield {**r,"component":field,"component_variance":statistics.mean(json.loads(r[field]))}
            continue
        if mode=="derivative":
            if r.get("variance"):
                yield {**r,"variance_value":statistics.mean(json.loads(r["variance"]))}
            continue
        if mode=="transition":
            for field in ("incorrect_to_correct","correct_to_incorrect"):
                yield {**r,"direction":field,"transitions":r.get(field)}
            continue
        if mode=="coverage":
            for field in ("pass_at_1","pass_at_4","pass_at_8"):
                if r.get(field):
                    yield {**r,"pass_metric":field,"coverage":r[field]}
            continue
        if mode=="reorder":
            if f(r.get("triggers")):
                yield {**r,"reorder_rate":float(r["reorders"])/float(r["triggers"])}
            continue
        if mode=="remask":
            if r.get("method_correct") in {"True","False"}:
                yield {**r,"utility":int(r["method_correct"]=="True")-int(r["baseline_correct"]=="True")}
            continue
        yield r


def plot(root,out):
    out.mkdir(parents=True,exist_ok=True)
    legend={}
    for key,(filename,x,y,category,title,mode) in FIGURES.items():
        groups=defaultdict(list)
        for row in expand(mode,rows(root,filename)):
            if row.get(x) not in ("",None) and f(row.get(y)) is not None:
                groups[row.get(category,"")].append(row)
        if not groups:
            legend[key]="no available results"
            continue
        fig,ax=plt.subplots(figsize=(9,4.8),layout="constrained")
        for cat,data in groups.items():
            if mode in {"scatter","pareto","derivative"}:
                ax.scatter([f(r[x]) for r in data],[f(r[y]) for r in data],label=cat,alpha=.7)
            else:
                cells=defaultdict(list)
                for r in data:
                    cells[r[x]].append(f(r[y]))
                labels=[f"{name} / {cat}" if cat else name for name in cells]
                ax.barh(labels,[statistics.mean(a) for a in cells.values()])
        if mode in {"scatter","pareto","derivative"}:
            ax.set_xlabel(x.replace("_"," "))
            ax.set_ylabel(y.replace("_"," "))
            if category:
                ax.legend(fontsize=8)
        else:
            ax.set_xlabel(y.replace("_"," "))
            ax.tick_params(axis="y",labelsize=7)
        ax.set_title(title,loc="left")
        fig.savefig(out/(key+".png"),dpi=155)
        plt.close(fig)
        legend[key]="rendered"
    (out/"plot_manifest.json").write_text(json.dumps(legend,indent=2)+"\n")
    print(f"{sum(v=='rendered' for v in legend.values())}/{len(legend)} plots from measured data")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    plot(args.root,args.output or args.root/"figures")
