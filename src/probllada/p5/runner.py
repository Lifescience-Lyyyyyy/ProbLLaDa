"""Persistent P5 profiles. CPU plan/prepare never import or load a checkpoint."""

import argparse
import json
import os
import platform
import subprocess
import time
import traceback
from datetime import datetime,timezone
from pathlib import Path

import torch

from probllada.assets import DATA, MODEL_DIR, MODEL_FILES, MODEL_REVISION, RUNS, write_json
from probllada.p4.scheduler import Cache, Run as P4Run, digest, lock, read
from probllada.p4.generation import BudgetExceeded

from .protocol import PROFILES, ROOT, freeze_splits, plan, protect_split, settings
from .confirmation import TRACKS, evaluator_identity, validate
from .validation import summarize as summarize_gates

CAPS={"smoke":.5,"core":4.,"pilot":4.,"intervention":2.,"diversification":2.,"confirmation":4.}
SOFT_HOURS={"smoke":.5,"belief_screen":.5,"trajectory_belief":.5,"math_local":.5,"math_embedding":.75,
            "math_precision":.5,"generation_lowstep":.75,"intervention_paired":.25,
            "intervention_fixed_action":.5,"intervention_margin_screen":.25,
            "intervention_margin_expand":.25,"diversification":.5}


def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args],text=True).strip()


class Run(P4Run):
    """Reuse P4's resume, sample accounting, and signal handling with P5 artifact names."""
    def __init__(self, root, setting, limit, resume, retry_failed=False, profile_limit=None):
        if not 0<limit<=12:
            raise ValueError("P5 cumulative wall-time ceiling must be in (0,12] hours")
        self.root=root
        self.identity=digest(setting)
        matching=[p.parent for p in sorted(root.glob("p5-*/config.json")) if read(p)["hash"]==self.identity]
        stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.path=matching[-1] if resume and matching else root/f"p5-{stamp}-{self.identity[:8]}"
        self.results=self.path/"results/p5"
        self.status=self.results/"status.json"
        for directory in (self.results,self.path/"samples",self.path/"failures"):
            directory.mkdir(parents=True,exist_ok=True)
        if not (self.path/"config.json").exists():
            write_json(self.path/"config.json",{"hash":self.identity,**setting})
        self.prior,self.used=0.,0.
        self.profile_prior=0.
        self.profile_limit=profile_limit
        self.limit=limit*3600.
        for path in root.glob("p5-*/results/p5/status.json"):
            data=read(path)
            elapsed=data["elapsed_seconds"]+data.get("uncheckpointed_reservation_seconds",0.)
            if path==self.status:
                self.used=elapsed
            else:
                self.prior+=elapsed
                previous=path.parents[2]/"config.json"
                if previous.is_file() and read(previous).get("profile")==setting.get("profile"):
                    self.profile_prior+=elapsed
        self.begin=time.monotonic()
        self.deadline=self.begin+max(0.,self.limit-self.prior-self.used)
        if profile_limit is not None:
            self.deadline=min(self.deadline,self.begin+max(0.,profile_limit*3600-self.profile_prior-self.used))
        self.retry_failed=retry_failed
        self.stopping=self.hard_failure=False
        self.inflight_start=None

    def update(self, phase, *, job=None, reserve=0., total=0):
        super().update(phase,job=job,reserve=reserve,total=total)
        budget=read(self.results/"budget.json")
        budget["scope"]="P5 cumulative recorded run wall seconds on this data disk"
        budget["profile_soft_cap_hours"]=self.profile_limit
        budget["prior_profile_seconds"]=self.profile_prior
        write_json(self.results/"budget.json",budget)

    def pending(self,jobs):
        for job in jobs:
            if self.stopping or time.monotonic()>=self.deadline:
                break
            key=job["key"]
            failure=self.path/"failures"/f"{key}.json"
            if (self.path/"samples"/f"{key}.json").exists():
                continue
            if failure.exists() and not self.retry_failed and read(failure).get("state") not in {
                    "skipped_budget","interrupted"}:
                continue
            yield job

    def terminal_state(self,jobs):
        if self.hard_failure:
            return "failed"
        states=[]
        for job in jobs:
            key=job["key"]
            success=self.path/"samples"/f"{key}.json"
            failure=self.path/"failures"/f"{key}.json"
            states.append(read(success).get("state","completed") if success.is_file() else
                          read(failure).get("state","failed") if failure.is_file() else "pending")
        if "pending" in states or "interrupted" in states or "skipped_budget" in states:
            return "interrupted" if self.stopping else "budget_exhausted" if time.monotonic()>=self.deadline else "completed_with_warnings"
        if "failed" in states:
            return "completed_with_failures"
        return "completed" if set(states)<={"completed"} else "completed_with_warnings"


def execute_task(run,job,worker):
    key=job["key"]
    sample=run.path/"samples"/f"{key}.json"
    failure=run.path/"failures"/f"{key}.json"
    if sample.exists():
        return read(sample)["state"]
    try:
        tables=worker()
        failures=tables.get("failures",[])
        infeasible=failures and all(r.get("state")=="skipped_infeasible" for r in failures)
        skipped_gate=failures and all(r.get("state")=="skipped_gate" for r in failures)
        state=("skipped_infeasible" if infeasible else "skipped_gate" if skipped_gate and sum(map(len,tables.values()))==len(failures)
               else "completed_with_warnings" if failures and not skipped_gate else "completed")
        if infeasible and sum(map(len,tables.values()))>len(failures)+len(tables.get("runtime_profile",[])):
            state="completed_with_warnings"
        write_json(sample,{"job":job,"state":state,"tables":tables})
        if failure.exists():
            failure.unlink()
    except Exception as exc:
        state=("skipped_budget" if isinstance(exc,(BudgetExceeded,TimeoutError)) else
               "interrupted" if run.stopping else "failed")
        write_json(failure,{"key":key,"task":job.get("task"),"state":state,
                            "reason":type(exc).__name__,"traceback":traceback.format_exc()})
        if isinstance(exc,torch.OutOfMemoryError) and torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        if "equivalence failed" in str(exc).lower():
            run.hard_failure=True
    return state


def budget_status(root,cap=None):
    profiles={}
    latest=None
    for path in sorted(root.glob("p5-*/results/p5/status.json")):
        row=read(path)
        pin=read(path.parents[2]/"config.json")
        good,bad,total=(row.get(k,0) for k in ("completed","failed","total"))
        entry=profiles.setdefault(pin["profile"],{"elapsed_seconds":0.,"inflight_reserved_seconds":0.,
                                                   "completed_jobs":0,"failed_jobs":0,"pending_jobs":0})
        entry["elapsed_seconds"]+=row["elapsed_seconds"]
        entry["inflight_reserved_seconds"]+=row.get("uncheckpointed_reservation_seconds",0.)
        entry["completed_jobs"]+=good
        entry["failed_jobs"]+=bad
        entry["pending_jobs"]+=max(0,total-good-bad)
        latest=read(path.parent/"budget.json").get("max_hours") if (path.parent/"budget.json").is_file() else latest
    cap=(latest or 4.) if cap is None else cap
    elapsed=sum(p["elapsed_seconds"] for p in profiles.values())
    reserved=sum(p["inflight_reserved_seconds"] for p in profiles.values())
    return {"scope":"cumulative GPU wall time on this persistent ledger","total_cap_hours":cap,
            "recorded_elapsed_seconds":elapsed,"inflight_reserved_seconds":reserved,
            "remaining_seconds":max(0,cap*3600-elapsed-reserved),"profiles":profiles}


def prepare(audit):
    from .output import schema
    if torch.cuda.is_available():
        raise RuntimeError("CPU preparation requires hidden CUDA devices")
    torch.set_num_threads(1)
    output=ROOT/"results/p5/patch"
    if not os.access(ROOT,os.W_OK):
        output=DATA/"protocol/p5"
    facts={"state":"P5_PATCH_CPU_PREPARED","platform":platform.platform(),"python":platform.python_version(),
           "torch":str(torch.__version__),"visible_cuda":False,"model_loaded":False,
           "cpu_threads":torch.get_num_threads(),"commit":git("rev-parse","HEAD"),
           "cached_files":len([p for p in MODEL_FILES if (MODEL_DIR/p).is_file()]),
           "expected_model_files":len(MODEL_FILES),"model_revision":MODEL_REVISION,
           "profiles":{name:len(list(plan(name,settings(name),audit))) for name in PROFILES}}
    protect_split(DATA/"protocol/p5_split.json",audit)
    write_json(output/"protocol_audit.json",audit)
    write_json(output/"schema.json",schema())
    write_json(output/"status.json",{**facts,"gpu_profiles":"pending"})
    write_json(output/"budget_status.json",budget_status(RUNS/"p5"))
    if not (output/"selection.json").exists():
        write_json(output/"selection.json",{"state":"pending","methods":[]})
    print(json.dumps(facts,ensure_ascii=False))


def gates(root,profile,commit,selection,audit):
    rows=[]
    for file in sorted(root.glob("p5-*/results/p5/status.json")):
        run=file.parents[2]
        config=read(run/"config.json")
        if config["commit"]!=commit or config.get("model")!=MODEL_REVISION or config.get("evaluator")!=evaluator_identity():
            continue
        checks=file.parent/"gates.json"
        if checks.is_file():
            rows.extend(read(checks).get("observations",[]))
    values=summarize_gates(rows)
    if profile!="smoke" and not values["engineering_passed"]:
        raise ValueError("Run the real-model smoke generation and unchanged-policy gates on this commit first")
    return values["eligibility"]


def compute(args, questions,audit,cfg,jobs):
    if os.environ.get("PROBLLADA_P5_GPU")!="1" or not torch.cuda.is_available():
        raise RuntimeError("GPU execution requires visible CUDA and explicit PROBLLADA_P5_GPU=1")
    if git("status","--porcelain"):
        raise RuntimeError("Commit P5 source and configuration before starting a GPU run")
    device=torch.cuda.get_device_properties(0)
    approved=os.environ.get("PROBLLADA_EXPECT_GPU","RTX PRO 6000 Blackwell")
    if approved not in device.name or device.total_memory<38*1024**3 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Unexpected accelerator or insufficient BF16 support")
    if args.max_hours is None:
        args.max_hours=CAPS.get(args.profile,4.)
    if args.profile=="smoke":
        if args.profile_hours is None:
            args.profile_hours=.5
        if not 0<args.profile_hours<=.5:
            raise ValueError("The cumulative allocation for the smoke profile is at most 0.5 hours")
    if args.max_hours>4 and not args.expanded_budget:
        raise ValueError("Above 4 hours requires the explicit --expanded-budget flag")
    commit=git("rev-parse","HEAD")
    selection=read(args.selection) if args.selection else None
    root=RUNS/"p5"
    from probllada.llada import load_checkpoint
    from .diagnostics import belief_screen, decision_screen
    from .experiments import generation_job
    from .output import export_run
    from .screening import screen
    with lock(root):
        eligibility=gates(root,args.profile,commit,selection,audit)
        track="generation" if args.profile=="confirmation" else args.profile.removeprefix("confirmation_")
        if track in TRACKS and args.profile.startswith("confirmation"):
            validate(selection,track,commit,audit,cfg,root)
            if args.max_hours>selection["cumulative_compute_cap_hours"]:
                raise ValueError("Requested cumulative cap exceeds the frozen confirmation budget")
            if track=="generation":
                cfg["controllers"]=selection["methods"]
            elif track=="belief":
                cfg["screen"]=selection["methods"]
            elif track=="math":
                cfg["directional_laws"]=selection["methods"]
                cfg["lexical_reference_widths"]=[]
            elif track=="diversification":
                cfg["frozen_latent_methods"]=selection["methods"]+selection["baselines"]
        protect_split(DATA/"protocol/p5_split.json",audit)
        pin={"profile":args.profile,"commit":commit,"model":MODEL_REVISION,"gpu":device.name,"cfg":cfg,
             "precision":"bfloat16","backend":"native+math_sdpa_diagnostics",
             "split_hashes":audit["hashes"],"selection":selection,"evaluator":evaluator_identity()}
        run=Run(root,pin,args.max_hours,args.resume,args.retry_failed,args.profile_hours)
        environment={**pin,"cfg":{**cfg,"eligibility":eligibility},"torch":str(torch.__version__),"compiled_cuda":torch.version.cuda}
        write_json(run.results/"environment.json",environment)
        cfg={**cfg,"eligibility":eligibility}
        write_json(run.results/"protocol_audit.json",audit)
        if not any(run.pending(jobs)):
            export_run(run.path,jobs)
            run.update(run.terminal_state(jobs),total=len(jobs))
            return
        cache=Cache(root/"cache",{k:pin[k] for k in ("commit","model","precision","backend","gpu","evaluator")})
        with run.signals():
            run.inflight_start=run.elapsed()
            run.update("running",job="load_and_warmup",reserve=max(0.,min(180.,run.deadline-time.monotonic())),total=len(jobs))
            try:
                model,tokenizer=load_checkpoint()
                model.eval().requires_grad_(False)
                with torch.no_grad():
                    warm=tokenizer("Compute 2 + 2.",return_tensors="pt").input_ids.to(model.device)
                    model(warm,use_cache=False)
                torch.cuda.synchronize()
            except Exception:
                write_json(run.path/"failures/_setup.json",{"reason":"model_setup","traceback":traceback.format_exc()})
                run.hard_failure=True
                run.inflight_start=None
                export_run(run.path,jobs)
                run.update("failed",total=len(jobs))
                raise
            finally:
                run.inflight_start=None
                run.update("running",total=len(jobs))
            for job in run.pending(jobs):
                key=job["key"]
                timeout=min(run.deadline,time.monotonic()+cfg["job_timeout_seconds"])
                run.inflight_start=run.elapsed()
                run.update("running",job=key,reserve=max(0.,timeout-time.monotonic()),total=len(jobs))
                def worker():
                    q=questions[job["sample_id"]]
                    with torch.no_grad():
                        if job["task"] in {"belief_screen","trajectory_belief"}:
                            return (screen if "protected_group" in cfg else belief_screen)(job,q,model,tokenizer,cfg,timeout,cache)
                        if job["task"] in {"analytical_vjp","matched_discrete_mc","boundary_fidelity",
                                           "precision_reference","residual_diagnostics"}:
                            return decision_screen(job,q,model,tokenizer,cfg,timeout)
                        if job["task"]=="diversification" and args.profile!="smoke" and not eligibility["latent"]["eligible"]:
                            return {"failures":[{"method":"latent","state":"skipped_gate","required":"latent"}]}
                        return generation_job(job,q,model,tokenizer,cfg,timeout,cache)
                state=execute_task(run,job,worker)
                run.inflight_start=None
                run.update("running",total=len(jobs))
                print(f"{run.path.name} {key} {state}",flush=True)
                if run.hard_failure:
                    break
        export_run(run.path,jobs)
        run.update(run.terminal_state(jobs),total=len(jobs))
        write_json(run.results/"budget_status.json",budget_status(root,args.max_hours))


def describe_plan(profile,cfg,jobs):
    from collections import Counter
    kinds=Counter(j["task"] for j in jobs)
    limits=cfg["budget"]
    states=Counter()
    estimates=Counter()
    warnings=set()
    for job in jobs:
        task=job["task"]
        m=cfg.get("decision_targets",1)*(job.get("competitor_count",max(cfg.get("competitors",[2])))-1)
        k=job.get("reference_k",cfg.get("diagnostic_k",4))
        if task in {"belief_screen","trajectory_belief"}:
            targets=cfg.get("targets",4)
            width=cfg.get("protected_group",4)
            groups=(targets+width-1)//width
            boosted=len(cfg.get("boost_strata",[]))*2
            groups+=(boosted+width-1)//width
            candidates=groups*(sum(cfg.get("stochastic_k",[4]))*len(cfg.get("screen",[0]))+7)
            states["targets_upper_bound"]+=targets
            states["stratified_extra_targets_upper_bound"]+=boosted
            estimates["candidate_rows"]+=candidates
            estimates["model_forward_rows"]+=candidates+1+(job["steps"] if task=="trajectory_belief" else 0)
        elif task in {"analytical_vjp","matched_discrete_mc","boundary_fidelity","precision_reference","residual_diagnostics"}:
            laws=len(cfg.get("directional_laws",[0]))+int(bool(cfg.get("lexical_reference_widths")))
            if task in {"boundary_fidelity","precision_reference","residual_diagnostics"}:
                laws=1
            candidates=0 if task=="analytical_vjp" else k*laws
            estimates["candidate_rows"]+=candidates
            estimates["model_forward_rows"]+=candidates+4
            estimates["vjp"]+=m
            repeats=len(cfg.get("scales",[])) if task=="precision_reference" else 2 if task=="boundary_fidelity" else 0
            estimates["vjp"]+=m*repeats
            estimates["jvp"]+=(k+1)*repeats+(4 if task=="boundary_fidelity" else 0)
            estimates["partial_suffix_calls"]+=(2*k+3)*repeats
            if m*(1+repeats)>limits.get("extra_vjp_count",float("inf")):
                warnings.add(f"{task}: derivative count may exceed the per-job VJP cap")
            if (2*k+3)*repeats>limits.get("extra_model_calls",float("inf")):
                warnings.add(f"{task}: suffix calls may exceed the per-job call cap")
        elif task=="intervention_fixed_action":
            steps=cfg["fixed_action_steps"]
            if cfg.get("margin_strata"):
                step=steps[job["diagnostic_index"]%len(steps)]
                estimates["model_forward_rows"]+=job["steps"]+1+4*(job["steps"]-step)
                estimates["candidate_rows"]+=8
            else:
                estimates["model_forward_rows"]+=job["steps"]+sum(1+2*(job["steps"]-step) for step in steps)
                estimates["candidate_rows"]+=4*len(steps)
        elif task=="generation":
            if profile=="generation_matched":
                estimates["model_forward_rows"]+=job["steps"]*(4 if job["steps"]==32 else 1)
                if job["steps"]==32:
                    estimates["candidate_rows"]+=3*4*(job["steps"]//4)
                continue
            methods=1+len(cfg.get("baselines",[]))+len(cfg.get("controllers",[]))
            estimates["model_forward_rows"]+=job["steps"]*methods
            estimates["configured_extra_row_ceiling"]+=limits.get("extra_forward_rows",0)*len(cfg.get("controllers",[]))
        else:
            count=cfg.get("candidates",4) if task=="diversification" else 2
            estimates["model_forward_rows_lower_bound"]+=job["steps"]+count
            estimates["candidates_per_latent_pool_or_swaps"]+=count
    track="generation" if profile=="confirmation" else profile.removeprefix("confirmation_")
    confirmation=profile.startswith("confirmation") and track in TRACKS
    return {"profile":profile,"jobs":len(jobs),"tasks":dict(kinds),"samples":len({j["sample_id"] for j in jobs}),
            "partition":jobs[0]["partition"],"states_or_subtasks":len(jobs),**states,
            "schedules":sorted({(j["length"],j["steps"],j["block"]) for j in jobs}),
            "estimated_compute":dict(estimates),"per_job_timeout_seconds":cfg["job_timeout_seconds"],
            "per_method_limits":limits,"cumulative_cap_hours":CAPS.get(profile,4.),
            "profile_soft_allocation_hours":SOFT_HOURS.get(profile),"potential_infeasibility":sorted(warnings),
            "dependencies":["explicit GPU","official equivalence and prompt checks"]
                +(["validated frozen evaluator, eligibility, source run and disjoint cohort"] if confirmation else []),
            "cache_reuse":"shared same-state, same-mask proposals; one fixed margin gradient per subtask across laws",
            "model_loaded":False,"estimates_only":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=PROFILES,default="smoke")
    parser.add_argument("--max-hours",type=float)
    parser.add_argument("--profile-hours",type=float)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--retry-failed",action="store_true")
    parser.add_argument("--expanded-budget",action="store_true")
    parser.add_argument("--selection",type=Path)
    parser.add_argument("--plan",action="store_true")
    parser.add_argument("--budget-status",action="store_true")
    parser.add_argument("--confirmation-schema",action="store_true")
    parser.add_argument("--prepare-cpu",action="store_true")
    args=parser.parse_args()
    if args.profile_hours is not None and not 0<args.profile_hours<=12:
        parser.error("--profile-hours must be in (0,12]")
    if args.budget_status:
        print(json.dumps(budget_status(RUNS/"p5",args.max_hours),ensure_ascii=False))
        return
    if args.confirmation_schema:
        track="generation" if args.profile=="confirmation" else args.profile.removeprefix("confirmation_")
        if track not in TRACKS:
            parser.error("--confirmation-schema requires a confirmation profile")
        print(json.dumps({"track":track,"schema_only":True,"evaluator":evaluator_identity(),
                          "required_runtime_fields":["state","commit","model_revision","dataset_ids_sha256",
                                                     "evaluator","methods","source_run","full_config"],
                          "protocol":TRACKS[track],"model_loaded":False}))
        return
    if not (args.plan or args.prepare_cpu) and os.environ.get("PROBLLADA_P5_GPU")!="1":
        parser.error("GPU execution requires explicit PROBLLADA_P5_GPU=1")
    questions,audit=freeze_splits()
    if args.prepare_cpu:
        prepare(audit)
        return
    cfg=settings(args.profile)
    jobs=list(plan(args.profile,cfg,audit))
    if args.plan:
        print(json.dumps(describe_plan(args.profile,cfg,jobs),ensure_ascii=False))
        return
    compute(args,questions,audit,cfg,jobs)


if __name__=="__main__":
    main()
