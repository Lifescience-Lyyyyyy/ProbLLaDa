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

from probllada.assets import write_json
from probllada.p2fix.statistics import row_key
from probllada.p4.evaluation import compare_scores, paired
from probllada.p4.output import csv_table
from probllada.p4.scheduler import read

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
}
DERIVED={"future_belief_metrics","generation_summary","paired_comparisons","bootstrap_ci"}
TOKEN_SCHEMA=pa.schema([(key,pa.int64() if key=="sample_id" else pa.string()) for key in COMMON]+[
    ("position",pa.int64()),("method",pa.string()),("readout",pa.string()),("confidence",pa.float64()),
    ("score",pa.float64()),("is_error",pa.bool_())])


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


def export_run(run,jobs):
    out=run/"results/p5"
    out.mkdir(parents=True,exist_ok=True)
    fields=defaultdict(set)
    checks={"generation":False,"mathematics":False,"mathematics_rows":0,"mathematics_gate_rows":0}
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        temp=Path(tmp)
        manifest=temp/"manifest.jsonl"
        for j in jobs:
            key=j["key"]
            metadata={"state_id":key,**{k:j[k] for k in COMMON[1:]}}
            file=run/"samples"/f"{key}.json"
            error=run/"failures"/f"{key}.json"
            append(manifest,{**metadata,"state":"completed" if file.is_file() else "failed" if error.is_file() else "pending"})
            if not file.exists():
                continue
            raw=read(file)["tables"]
            for row in raw.get("controller_results",[]):
                if row.get("method")=="smoke_hard_gates":
                    checks["generation"]=bool(row["official_equivalent"] and row["zero_equivalent"])
            diagnostic_gate=raw.get("matched_mc_fidelity",[])
            checks["mathematics_rows"]+=len(diagnostic_gate)
            fp32=[r for r in raw.get("precision_audit",[]) if r["dtype"]=="torch.float32" and not r["tf32"]]
            if fp32 and any(r["jvp_vjp_max_abs"]<=1e-4 for r in fp32):
                checks["mathematics_gate_rows"]+=len(fp32)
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
        manifest.replace(out/"manifest.jsonl")
    checks["mathematics"]=bool(checks["mathematics_rows"] and checks["mathematics_gate_rows"])
    write_json(out/"gates.json",checks)
    write_json(out/"schema.json",schema())


def summarize_run(root,*,seed=55071,resamples=2000):
    if not (root/"manifest.jsonl").is_file():
        raise ValueError("No real P5 run manifest found")
    metrics=defaultdict(dict)
    for row in json_rows(root/"generation_results.jsonl"):
        if row.get("candidate") is not None or row["strategy"].startswith(("remask_","latent_")):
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
                    "median_forward_rows":statistics.median(r["forward_rows"] for r in rows.values()),
                    "median_wall_seconds":statistics.median(r["wall_seconds"] for r in rows.values())})
        for (pf,ln,bs,bm),baseline in metrics.items():
            if (pf,ln)!=(fold,length) or (bs,bm)==(steps,method) or bm not in {
                "confidence","margin","entropy","confidence_more_steps","confidence_replay_placebo"
            }:
                continue
            ids=rows.keys()|baseline.keys()
            cases=[{"cluster":f"gsm8k:{i}","baseline_correct":baseline.get(i,{}).get("correct"),
                    "method_correct":rows.get(i,{}).get("correct")} for i in ids]
            common=rows.keys()&baseline.keys()
            comparisons={"median_extra_rows":statistics.median(rows[i]["forward_rows"]-baseline[i]["forward_rows"] for i in common),
                         "median_latency_ratio":statistics.median(rows[i]["wall_seconds"]/baseline[i]["wall_seconds"] for i in common)} if common else {}
            comp.append({"partition":fold,"length":length,"steps":steps,"strategy":method,
                         "baseline":bm,"baseline_steps":bs,**comparisons,**paired(cases,seed=seed,resamples=resamples)})
    if out:
        csv_table(root/"generation_summary.csv",out)
        csv_table(root/"paired_comparisons.csv",comp)
    scores=defaultdict(list)
    parquet=root/"token_metrics.parquet"
    if parquet.is_file():
        for batch in pq.ParquetFile(parquet).iter_batches(batch_size=2048):
            for item in batch.to_pylist():
                if item["readout"] in {"confidence","margin","entropy","future_anchor_risk",
                    "negative_mean_shift","variance_only","mean_variance_beta_0.25"} or item["readout"].startswith("shuffled_"):
                    row={**item,"uncertainty_score":item["score"]}
                    scores[row["partition"],row["method"],row["readout"]].append(row)
    belief=[]
    for (fold,method,readout),rows in scores.items():
        for subset,valid in (("all",rows),("confidence_ge_0.95",[r for r in rows if r["confidence"]>=.95])):
            if valid:
                baseline={row_key(r):1-r["confidence"] for r in valid}
                belief.append({"partition":fold,"method":method,"readout":readout,"subset":subset,
                               **compare_scores(valid,baseline,seed=seed,resamples=resamples)})
    if belief:
        csv_table(root/"future_belief_metrics.csv",belief)
        csv_table(root/"bootstrap_ci.csv",belief)
    return out,comp


def freeze(root, output, generation, comparison):
    config=read(root.parent.parent/"config.json")
    status=read(root/"status.json")
    audit=read(root/"protocol_audit.json")
    if config["profile"]!="pilot" or status["state"]!="completed":
        raise ValueError("Only an actual completed exploration pilot can freeze confirmation methods")
    available={r["name"]:r for r in config["cfg"]["controllers"]}
    ranked=[]
    for item in generation:
        if item["partition"]!="exploration" or (item["length"],item["steps"])!=(256,64) or item["strategy"] not in available:
            continue
        pairs=[r for r in comparison if r["partition"]=="exploration" and r["length"]==256 and r["steps"]==64
               and r["strategy"]==item["strategy"] and r["baseline"] in {"confidence","margin","confidence_more_steps"}
               and r["pairs"]==item["questions"] and r["missing_pairs"]==0]
        if {"confidence","margin"}<={r["baseline"] for r in pairs}:
            improvement=min(r["paired_difference"] for r in pairs)
            if improvement>0:
                ranked.append((-improvement,item["median_wall_seconds"],item["strategy"]))
    methods=[available[name] for _,_,name in sorted(ranked)[:3]]
    out={"state":"frozen" if methods else "threshold_not_met","methods":methods,"source_run":status["run_id"],
         "commit":config["commit"],"confirmation_ids_sha256":audit["hashes"]["confirmation"]}
    write_json(output/"selection.json",out)
    write_json(output/"selected_method_config.yaml",methods)
    write_json(output/"selection_criteria.json",{"primary_length":256,"primary_steps":64,
          "common_questions_required":True,"positive_difference_vs":["confidence","margin","available_more_steps"],
          "maximum_methods":3,"tie_break":"median measured latency"})
    write_json(output/"confirmation_ids.json",audit["folds"]["confirmation"])
    (output/"confirmation_ids_sha256").write_text(audit["hashes"]["confirmation"]+"\n",encoding="utf-8")
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--bootstrap",type=int,default=2000)
    parser.add_argument("--freeze",type=Path)
    args=parser.parse_args()
    generation,comparison=summarize_run(args.root,resamples=args.bootstrap)
    if args.freeze:
        freeze(args.root,args.freeze,generation,comparison)
    print(f"Summarized {len(generation)} measured generation groups")
