"""Stream P5 stage exports, summarize only measured rows, and freeze pilot selections."""

import argparse
import csv
import json
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np

from probllada.assets import write_json
from probllada.p2fix.statistics import row_key, summarize
from probllada.p4.evaluation import compare_scores, paired
from probllada.p4.output import csv_table
from probllada.p4.scheduler import read

from .validation import evidence, summarize as summarize_gates
COMMON="state_id sample_id cluster partition dataset split profile".split()
TABLES={
    "protocol_audit":"json","future_belief_metrics":"csv","mean_variance_ablation":"csv",
    "deterministic_lookahead":"csv","negative_controls":"csv","decision_moments":"csv",
    "analytical_vjp_results":"csv","fixed_count_directional":"csv","scalar_distribution_results":"csv",
    "precision_audit":"csv","boundary_sweep":"csv","matched_mc_fidelity":"csv","residual_covariance":"csv",
    "intervention_susceptibility":"csv","counterfactual_results":"jsonl","controller_results":"csv",
    "generation_results":"jsonl","generation_summary":"csv","remasking_results":"csv","diversification_results":"csv",
    "paired_comparisons":"csv","bootstrap_ci":"csv","token_metrics":"parquet","runtime_profile":"csv",
    "failures":"jsonl","selection":"json","budget":"json","status":"json",
    "gradient_reuse":"csv","future_belief_screen":"csv","future_belief_stratified":"csv",
    "trajectory_belief":"csv","intervention_paired_results":"jsonl","latent_candidate_signatures":"jsonl",
    "intervention_fixed_action_results":"jsonl","intervention_fixed_action_summary":"json",
    "latent_duplicate_audit":"csv","diversification_compute_matched":"csv",
    "mean_variance_paired_ablation":"csv","deterministic_stochastic_comparison":"csv",
    "lowstep_generation_summary":"csv","matched_mc_reference":"csv","analytical_vjp_fidelity":"csv",
    "precision_breakdown":"csv",
}
DERIVED={"future_belief_metrics","generation_summary","paired_comparisons","bootstrap_ci",
         "mean_variance_paired_ablation","deterministic_stochastic_comparison","lowstep_generation_summary",
         "matched_mc_reference","analytical_vjp_fidelity","precision_breakdown"}
TOKEN_SCHEMA=pa.schema([(key,pa.int64() if key=="sample_id" else pa.string()) for key in COMMON]+[
    ("position",pa.int64()),("method",pa.string()),("readout",pa.string()),("confidence",pa.float64()),
    ("score",pa.float64()),("is_error",pa.bool_()),("tags",pa.list_(pa.string())),("estimand",pa.string()),("sampling",pa.string())])


def schema():
    return {"tables":TABLES,"common":COMMON,"empty_is_not_complete":True,"unexecuted_gpu_status":"pending"}


def json_rows(path):
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def append(path,row):
    with path.open("a",encoding="utf-8") as stream:
        print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=stream)


def holm(rows,p_key):
    available=sorted((r for r in rows if r.get(p_key) is not None),key=lambda row:row[p_key])
    adjusted=0.
    for index,row in enumerate(available):
        adjusted=max(adjusted,min(1.,row[p_key]*(len(available)-index)))
        row["holm_p"]=adjusted
    return rows


def paired_metric(observed,baseline,*,seed,resamples):
    common=sorted(observed.keys()&baseline.keys())
    output={"pairs":len(common),"missing_pairs":len(observed.keys()|baseline.keys())-len(common)}
    if not common:
        return {**output,"delta":None,"lo":None,"hi":None,"paired_randomization_p":None}
    delta=np.array([observed[k]-baseline[k] for k in common],dtype=float)
    random=np.random.default_rng(seed)
    draws=random.choice(delta,size=(resamples,len(delta)),replace=True).mean(1)
    perm=(random.choice([-1.,1.],size=(resamples,len(delta)))*delta).mean(1)
    center=float(delta.mean())
    lo,hi=np.quantile(draws,(.025,.975)).tolist() if len(common)>1 else (None,None)
    return {**output,"delta":center,"lo":lo,"hi":hi,
            "paired_randomization_p":float((1+np.sum(np.abs(perm)>=abs(center)))/(resamples+1))}


def paired_intervention_summary(root,*,seed,resamples):
    grouped=defaultdict(list)
    for row in json_rows(root/"intervention_paired_results.jsonl"):
        grouped[row["method"]].append(row)
    merged=[]
    for name,rows in grouped.items():
        merged.append({"method":name,"endpoint":"defer_minus_commit",
                       **paired(rows,seed=seed,resamples=resamples)})
        for endpoint in ("output_token_changes","beneficial","harmful"):
            scores=[{**r,"is_error":bool(r[endpoint]),"uncertainty_score":r["selector_score"],
                     "position":0} for r in rows]
            merged.append({"method":name,"endpoint":endpoint,
                           **compare_scores(scores,{row_key(r):r["uncertainty_score"] for r in scores},
                                            seed=seed,resamples=resamples)})
    if merged:
        csv_table(root/"intervention_paired_summary.csv",merged)


def fixed_action_summary(root,*,seed,resamples):
    rows=list(json_rows(root/"intervention_fixed_action_results.jsonl"))
    if not rows:
        return
    readouts=[]
    for endpoint in ("beneficial","harmful"):
        scored=[{**row,"position":2*row["step"]+(row.get("stratum")=="high_gap"),"is_error":row[endpoint],
                 "uncertainty_score":row["scores"]["future_anchor_risk"]} for row in rows]
        for baseline in ("confidence","margin"):
            prior={row_key(row):row["scores"][baseline] for row in scored}
            control=[{**row,"uncertainty_score":prior[row_key(row)]} for row in scored]
            values=compare_scores(scored,prior,seed=seed,resamples=resamples)
            reference=summarize(control)
            readouts.append({"endpoint":endpoint,"baseline":baseline,"baseline_auprc":reference["auprc"],
                             "baseline_auroc":reference["auroc"],**values})
    utility=paired(rows,seed=seed,resamples=resamples)
    utility.pop("mcnemar_exact_p")  # Two action labels per question share a baseline.
    by_stratum={}
    for stratum in ("low_gap","high_gap"):
        group=[row for row in rows if row.get("stratum")==stratum]
        if group:
            by_stratum[stratum]={"actions":len(group),"beneficial":sum(row["beneficial"] for row in group),
                                 "harmful":sum(row["harmful"] for row in group),
                                 "median_gap":statistics.median(row["margin_gap"] for row in group)}
    write_json(root/"intervention_fixed_action_summary.json",{
        "actions":len(rows),"questions":len({row["cluster"] for row in rows}),
        "beneficial_questions":len({row["cluster"] for row in rows if row["beneficial"]}),
        "harmful_questions":len({row["cluster"] for row in rows if row["harmful"]}),
        "utility":utility,"scores":readouts,"by_stratum":by_stratum})


def diversification_comparison(root,selection,*,seed,resamples):
    data=defaultdict(dict)
    path=root/"diversification_compute_matched.csv"
    if not path.is_file():
        return
    fields=("pass_at_4","verifier_selected_correct","deployment_forward_rows","deployment_wall_seconds")
    with path.open(encoding="utf-8",newline="") as stream:
        for row in csv.DictReader(stream):
            for key in fields:
                value=row.get(key,"")
                if value in {"True","False"}:
                    value=int(value=="True")
                if value!="":
                    data[row["method"],row["radius_mode"],key][row["sample_id"]]=float(value)
    comparisons=[]
    for (method,mode,key),values in data.items():
        if method not in selection.get("methods",["structured_directed"]):
            continue
        for control in selection.get("baselines",["isotropic","gradient_directed","temperature","temperature_full"]):
            base=data.get((control,mode,key),{})
            comparisons.append({"method":method,"baseline":control,"pool_mode":mode,"metric":key,
                                **paired_metric(values,base,seed=seed,resamples=resamples)})
    if comparisons:
        csv_table(root/"diversification_paired_comparisons.csv",holm(comparisons,"paired_randomization_p"))

def export_run(run,jobs):
    out=run/"results/p5"
    out.mkdir(parents=True,exist_ok=True)
    fields=defaultdict(set)
    observations=[]
    config=read(run/"config.json")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        temp=Path(tmp)
        manifest=temp/"manifest.jsonl"
        for j in jobs:
            key=j["key"]
            metadata={"state_id":key,**{k:j[k] for k in COMMON[1:]}}
            file=run/"samples"/f"{key}.json"
            error=run/"failures"/f"{key}.json"
            item=read(file) if file.is_file() else read(error) if error.is_file() else {}
            append(manifest,{**metadata,**j,"state":item.get("state","completed" if file.is_file() else
                                                            "failed" if error.is_file() else "pending"),
                             "evidence_path":str(file if file.is_file() else error) if item else None})
            if not file.exists():
                continue
            raw=item["tables"]
            observations.extend(evidence(raw,j,file,config))
            for name,rows in raw.items():
                if name not in TABLES:
                    raise ValueError(f"Unexpected worker table {name}")
                for row in rows:
                    target={**metadata,**row}
                    fields[name].update(target)
                    append(temp/f"{name}.jsonl",target)
        for file in sorted((run/"failures").glob("*.json")):
            append(temp/"failures.jsonl",read(file))
        for name,kind in TABLES.items():
            if name in DERIVED or kind=="json":
                continue
            data=temp/f"{name}.jsonl"
            final=out/f"{name}.{kind}"
            if kind=="jsonl":
                data.touch()
                data.replace(final)
            elif kind=="csv":
                header=list(dict.fromkeys(COMMON+sorted(fields[name])))
                with final.open("w",encoding="utf-8",newline="") as stream:
                    writer=csv.DictWriter(stream,fieldnames=header)
                    writer.writeheader()
                    for row in json_rows(data):
                        writer.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v
                                         for k,v in row.items()})
            else:
                with pq.ParquetWriter(final,TOKEN_SCHEMA,compression="zstd") as writer:
                    batch=[]
                    for row in json_rows(data):
                        batch.append(row)
                        if len(batch)>=512:
                            writer.write_table(pa.Table.from_pylist(batch,schema=TOKEN_SCHEMA))
                            batch=[]
                    if batch:
                        writer.write_table(pa.Table.from_pylist(batch,schema=TOKEN_SCHEMA))
        manifest.touch()
        (out/"partial_job_manifest.jsonl").write_bytes(manifest.read_bytes())
        manifest.replace(out/"manifest.jsonl")
    checks=summarize_gates(observations)
    write_json(out/"gates.json",{**checks,"observations":observations})
    write_json(out/"method_eligibility.json",checks["eligibility"])
    csv_table(out/"gate_details.csv",observations)
    with (out/"gate_failures.jsonl").open("w",encoding="utf-8") as stream:
        for row in observations:
            if not row["passed"]:
                print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=stream)
        for row in json_rows(out/"failures.jsonl"):
            if row.get("state") in {"failed","skipped_budget","skipped_gate","skipped_infeasible"}:
                print(json.dumps(row,ensure_ascii=False,allow_nan=False),file=stream)
    write_json(out/"schema.json",schema())


def summarize_run(root,*,seed=55071,resamples=2000):
    if not (root/"manifest.jsonl").is_file():
        raise ValueError("No real P5 run manifest found")
    pin_path=root.parent.parent/"config.json"
    selection=(read(pin_path).get("selection") if pin_path.is_file() else None) or {}
    metrics=defaultdict(dict)
    for row in json_rows(root/"generation_results.jsonl"):
        if row.get("candidate") is not None or row.get("selector") or row["strategy"].startswith(
                ("remask_","latent_","context_","commit_now","defer")):
            continue
        k=(row["partition"],row["length"],row["steps"],row["strategy"])
        metrics[k][row["sample_id"]]=row
    out,comp=[],[]
    for (fold,length,steps,method),rows in metrics.items():
        out.append({"partition":fold,"length":length,"steps":steps,"strategy":method,"questions":len(rows),
                    "correct":sum(r["correct"] for r in rows.values()),
                    "accuracy":statistics.mean(r["correct"] for r in rows.values()),
                    "parse_failure_rate":statistics.mean(r["parse_status"]!="parsed" for r in rows.values()),
                    "format_compliance":statistics.mean(r["format_compliant"] for r in rows.values()),
                    "truncation_rate":statistics.mean(r["truncated"] for r in rows.values()),
                    "legacy_accuracy":statistics.mean(r["legacy_correct"] for r in rows.values()),
                    "median_forward_rows":statistics.median(r.get("deployment_forward_rows",r["forward_rows"]) for r in rows.values()),
                    "median_wall_seconds":statistics.median(r.get("deployment_wall_seconds",r["wall_seconds"]) for r in rows.values())})
        for (pf,ln,bs,bm),baseline in metrics.items():
            contrast=(method,bm) in {("mean_var_a","mean_a"),("mean_var_b","mean_b"),
                                     ("mean_var_b","constant_variance"),("mean_var_b","shuffled_variance")}
            if (pf,ln)!=(fold,length) or (bs,bm)==(steps,method) or (contrast and bs!=steps) or (not contrast and bm not in {
                "confidence","margin","entropy","confidence_more_steps","confidence_replay_placebo"
            }):
                continue
            ids=rows.keys()|baseline.keys()
            cases=[{"cluster":f"gsm8k:{i}","baseline_correct":baseline.get(i,{}).get("correct"),
                    "method_correct":rows.get(i,{}).get("correct")} for i in ids]
            common=rows.keys()&baseline.keys()
            comparisons={"median_extra_rows":statistics.median(
                rows[i].get("deployment_forward_rows",rows[i]["forward_rows"])-baseline[i].get(
                    "deployment_forward_rows",baseline[i]["forward_rows"]) for i in common),
                "median_latency_ratio":statistics.median(
                    rows[i].get("deployment_wall_seconds",rows[i]["wall_seconds"])/baseline[i].get(
                        "deployment_wall_seconds",baseline[i]["wall_seconds"]) for i in common)} if common else {}
            comp.append({"partition":fold,"length":length,"steps":steps,"strategy":method,"variance_contrast":contrast,
                         "baseline":bm,"baseline_steps":bs,**comparisons,**paired(cases,seed=seed,resamples=resamples)})
    if out:
        csv_table(root/"generation_summary.csv",out)
        csv_table(root/"paired_comparisons.csv",comp)
        csv_table(root/"lowstep_generation_summary.csv",[r for r in out if r["length"]==256])
        if selection.get("track")=="generation":
            primary=[r for r in comp if r["strategy"] in {m["name"] for m in selection["methods"]}
                     and r["baseline"] in selection["baselines"] and r["length"]==256
                     and r["baseline_steps"]==r["steps"] and r["steps"] in {16,32,64}]
            csv_table(root/"confirmation_primary_generation.csv",holm(primary,"mcnemar_exact_p"))
    scores=defaultdict(list)
    parquet=root/"token_metrics.parquet"
    if parquet.is_file():
        for batch in pq.ParquetFile(parquet).iter_batches(batch_size=2048):
            for item in batch.to_pylist():
                row={**item,"uncertainty_score":item["score"]}
                scores[row["partition"],row["estimand"],row["sampling"] or "uniform",row["method"],row["readout"]].append(row)
    belief=[]
    ablations=[]
    deterministic=[]
    for (fold,estimand,sampling,method,readout),rows in scores.items():
        subsets={"all":rows,**{f"confidence_ge_{v:.2f}":[r for r in rows if r["confidence"]>=v] for v in (.9,.95,.99)},
                 **{tag:[r for r in rows if tag in (r["tags"] or ())] for tag in
                    ("near_commitment","numerical","operator","reasoning","final_answer","low_margin","early","middle","late")}}
        for subset,valid in subsets.items():
            if valid:
                baseline={row_key(r):1-r["confidence"] for r in valid}
                meta={"partition":fold,"estimand":estimand,"sampling":sampling,"method":method,"readout":readout,"subset":subset,
                      "insufficient_errors":sum(r["is_error"] for r in valid)<5}
                belief.append({**meta,**compare_scores(valid,baseline,seed=seed,resamples=resamples)})
                base={"mean_variance_alpha_0.5_beta_0.25":"mean_alpha_0.5","mean_variance_beta_0.25":"mean_alpha_1",
                      "constant_variance":"mean_alpha_1"}.get(readout)
                if readout.startswith("shuffled_variance"):
                    base="mean_alpha_1"
                if base:
                    lookup={row_key(r):r["score"] for r in scores.get((fold,estimand,sampling,method,base),())}
                    ablations.append({**meta,"baseline":base,**compare_scores(valid,lookup,seed=seed,resamples=resamples)})
                if method.startswith("deterministic_") and readout=="future_anchor_risk":
                    for other in ("future_fixed_count-1","future_fixed_count-4","future_random-8"):
                        lookup={row_key(r):r["score"] for r in scores.get((fold,estimand,sampling,other,readout),())}
                        if lookup:
                            deterministic.append({**meta,"baseline":other,
                                **compare_scores(valid,lookup,seed=seed,resamples=resamples)})
    if belief:
        csv_table(root/"future_belief_metrics.csv",belief)
        csv_table(root/"bootstrap_ci.csv",belief)
    if ablations or comp:
        csv_table(root/"mean_variance_paired_ablation.csv",ablations+[r for r in comp if r["variance_contrast"]])
    if deterministic:
        csv_table(root/"deterministic_stochastic_comparison.csv",deterministic)
    for original,alias in (("scalar_distribution_results","matched_mc_reference"),
                           ("analytical_vjp_results","analytical_vjp_fidelity"),("precision_audit","precision_breakdown")):
        if (root/f"{original}.csv").is_file():
            (root/f"{alias}.csv").write_bytes((root/f"{original}.csv").read_bytes())
    paired_intervention_summary(root,seed=seed,resamples=resamples)
    fixed_action_summary(root,seed=seed,resamples=resamples)
    diversification_comparison(root,selection,seed=seed,resamples=resamples)
    return out,comp




def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--freeze",type=Path)
    parser.add_argument("--track",choices=("belief","math","generation","diversification"),default="generation")
    args=parser.parse_args()
    generation,comparison=summarize_run(args.root,resamples=args.bootstrap)
    if args.freeze:
        from .confirmation import freeze_track
        from .protocol import settings
        freeze_track(args.root,args.freeze,args.track,generation,comparison,settings(f"confirmation_{args.track}"))
    print(f"Summarized {len(generation)} measured generation groups")
