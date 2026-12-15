"""Track-specific preregistration against disjoint slices of the frozen P5 cohort."""

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from probllada.assets import MODEL_REVISION, write_json
from probllada.p4.scheduler import digest, read

from . import answer_extraction, answer_v2
from .rescoring import sha
from .validation import controller_class

TRACKS={
    "belief":{"sources":["belief_screen"],"metrics":["paired_auroc","auprc","aurc"],
              "methods":["future_random","future_confidence_weighted"],"baselines":["confidence","deterministic_confidence"]},
    "math":{"sources":["math_embedding"],"metrics":["margin_mean_mae","relative_l2","scalar_flip_mae","deployment_cost"],
            "methods":["future_random","future_lexical_cold","future_fixed_count"],"baselines":["scalar_discrete_mc","nonlinear_mc"]},
    "generation":{"sources":["generation_lowstep","generation","pilot"],"metrics":["paired_numerical_accuracy","deployment_cost"],
                  "baselines":["confidence","margin"]},
    "diversification":{"sources":["diversification"],"metrics":["pass_at_4","verifier_selected_correct","deployment_cost"],
                       "methods":["structured_directed"],"baselines":["isotropic","gradient_directed","temperature"]},
}
GENERATION_STEPS=(16,32,64)


def cohort(audit,track):
    index=list(TRACKS).index(track)
    return audit["folds"]["confirmation"][index*64:(index+1)*64]


def evaluator_identity():
    return {"version":answer_v2.VERSION,
            "sha256":digest({name:sha(Path(module.__file__)) for name,module in
                             (("v1",answer_extraction),("v2",answer_v2))})}


def freeze_track(root,output,track,generation,comparison,config):
    if track not in TRACKS:
        raise ValueError("Unknown confirmation track")
    source=read(root.parent.parent/"config.json")
    status=read(root/"status.json")
    audit=read(root/"protocol_audit.json")
    route=TRACKS[track]
    if source["profile"] not in route["sources"] or status["state"]!="completed":
        raise ValueError("Expected a completed exploration run for this track")
    if source.get("evaluator")!=evaluator_identity():
        raise ValueError("Exploration evaluator hash differs from the current evaluator")
    eligibility=read(root/"environment.json")["cfg"].get("eligibility",{})
    if track=="generation":
        specs={r["name"]:r for r in source["cfg"].get("controllers",())}
        candidates=[]
        for name,spec in specs.items():
            if not eligibility.get(controller_class(spec),{}).get("eligible"):
                continue
            cells={(r["steps"],r["baseline"]):r for r in comparison
                   if r["strategy"]==name and r["length"]==256 and r["baseline_steps"]==r["steps"]
                   and r["steps"] in GENERATION_STEPS and r["baseline"] in route["baselines"]
                   and r["partition"]=="exploration" and not r["missing_pairs"] and r["pairs"]==source["cfg"]["questions"]}
            if len(cells)!=len(GENERATION_STEPS)*len(route["baselines"]):
                continue
            delta=sum(r["paired_difference"] for r in cells.values())/len(cells)
            if delta>0:
                candidates.append((-delta,name))
        methods=[specs[name] for _,name in sorted(candidates)[:3]]
    else:
        gate={"belief":"empirical","math":"fixed_count:future_fixed_count",
              "diversification":"directional_latent"}[track]
        methods=route["methods"] if eligibility.get(gate,{}).get("eligible") else []
        artifacts={"belief":"token_metrics.parquet","math":"matched_mc_reference.csv",
                   "diversification":"diversification_compute_matched.csv"}
        if not (root/artifacts[track]).is_file():
            raise ValueError("No measured results exist for this confirmation track")
        if track=="belief":
            import pyarrow.parquet as pq
            measured=defaultdict(set)
            for batch in pq.ParquetFile(root/artifacts[track]).iter_batches(
                    columns=["sample_id","method","readout","sampling"]):
                for row in batch.to_pylist():
                    if row["readout"]=="future_anchor_risk" and row["sampling"]=="uniform":
                        measured[row["method"]].add(row["sample_id"])
            required={"future_random-4","future_confidence_weighted-4","deterministic_confidence"}
            if any(len(measured[key])<source["cfg"]["questions"] for key in required):
                methods=[]
        if track in {"math","diversification"}:
            import csv
            path=root/artifacts[track]
            with path.open(encoding="utf-8",newline="") as stream:
                observed={r["method"] for r in csv.DictReader(stream)
                          if (track=="math" and (r.get("reference_kind")=="population_mc")) or
                          (track=="diversification" and r.get("pass_at_4") not in {"",None})}
            if not set(methods)<=observed or (track=="diversification" and not set(route["baselines"])<=observed):
                methods=[]
    ids=cohort(audit,track)
    if not methods:
        raise ValueError("No measured and eligible candidate meets the frozen selection criteria")
    path=output/f"selection_{track}.json"
    if path.exists():
        raise ValueError("A selection is already frozen at this path")
    value={"track":track,"state":"frozen","methods":methods,"source_run":status["run_id"],
           "commit":source["commit"],"model_revision":source["model"],"evaluator":evaluator_identity(),
           "dataset_ids":ids,"dataset_ids_sha256":digest(ids),"parent_confirmation_sha256":audit["hashes"]["confirmation"],
           "baselines":route["baselines"],"primary_metrics":route["metrics"],"full_config":config,
           "target_schedule":config["schedules"],"candidate_counts":{"latent":config.get("candidates"),
            "mc":config.get("stochastic_k",config.get("reference_k"))},
           "hypothesis":f"{track}: predefined paired differences against all listed baselines",
           "cumulative_compute_cap_hours":4,"statistics":{"unit":"question","bootstrap_resamples":2000,
                                                          "primary_contrasts":"Holm within track"},
           "frozen_at":datetime.now(timezone.utc).isoformat()}
    write_json(path,value)
    if track=="generation":
        write_json(output/"selection.json",value)
    return value


def validate(selection,track,commit,audit,cfg,root):
    if not selection or selection.get("state")!="frozen" or selection.get("track")!=track:
        raise ValueError("This route requires its own frozen confirmation selection")
    ids=cohort(audit,track)
    if (selection.get("commit")!=commit or selection.get("model_revision")!=MODEL_REVISION
        or selection.get("evaluator")!=evaluator_identity() or selection.get("dataset_ids")!=ids
        or selection.get("dataset_ids_sha256")!=digest(ids)
        or selection.get("parent_confirmation_sha256")!=audit["hashes"]["confirmation"]
        or selection.get("full_config")!=cfg or not selection.get("methods")):
        raise ValueError("Frozen evaluator, cohort, configuration, or code does not match the requested run")
    source_name=selection.get("source_run","")
    if not source_name or Path(source_name).name!=source_name:
        raise ValueError("Invalid frozen source run identifier")
    source=root/source_name
    if not (source/"config.json").is_file() or read(source/"config.json")["profile"] not in TRACKS[track]["sources"]:
        raise ValueError("Frozen selection has no matching observed source run")
    if read(source/"results/p5/status.json")["state"]!="completed":
        raise ValueError("Source run is not complete")
    path=root/f"accepted_confirmation_{track}.json"
    if path.exists() and read(path)!=selection:
        raise ValueError("This confirmation cohort was already assigned a different frozen protocol")
    if not path.exists():
        write_json(path,selection)
