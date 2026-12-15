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

from .protocol import PROFILES, ROOT, freeze_splits, plan, protect_split, settings

CAPS={"smoke":.5,"core":4.,"pilot":4.,"intervention":2.,"diversification":2.,"confirmation":4.}


def git(*args):
    return subprocess.check_output(["git","-C",str(ROOT),*args],text=True).strip()


class Run(P4Run):
    """Reuse P4's resume, sample accounting, and signal handling with P5 artifact names."""
    def __init__(self, root, setting, limit, resume, retry_failed=False):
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
        self.limit=limit*3600.
        for path in root.glob("p5-*/results/p5/status.json"):
            data=read(path)
            elapsed=data["elapsed_seconds"]+data.get("uncheckpointed_reservation_seconds",0.)
            if path==self.status:
                self.used=elapsed
            else:
                self.prior+=elapsed
        self.begin=time.monotonic()
        self.deadline=self.begin+max(0.,self.limit-self.prior-self.used)
        self.retry_failed=retry_failed
        self.stopping=self.hard_failure=False
        self.inflight_start=None

    def update(self, phase, *, job=None, reserve=0., total=0):
        super().update(phase,job=job,reserve=reserve,total=total)
        budget=read(self.results/"budget.json")
        budget["scope"]="P5 cumulative recorded run wall seconds on this data disk"
        write_json(self.results/"budget.json",budget)


def prepare(audit):
    from .output import schema
    if torch.cuda.is_available():
        raise RuntimeError("CPU preparation requires hidden CUDA devices")
    torch.set_num_threads(1)
    output=ROOT/"results/p5"
    if not os.access(ROOT,os.W_OK):
        output=DATA/"protocol/p5"
    facts={"state":"CPU_PREPARED","platform":platform.platform(),"python":platform.python_version(),
           "torch":str(torch.__version__),"visible_cuda":False,"model_loaded":False,
           "cpu_threads":torch.get_num_threads(),"commit":git("rev-parse","HEAD"),
           "cached_files":len([p for p in MODEL_FILES if (MODEL_DIR/p).is_file()]),
           "expected_model_files":len(MODEL_FILES),"model_revision":MODEL_REVISION,
           "profiles":{name:len(list(plan(name,settings(name),audit))) for name in PROFILES}}
    protect_split(DATA/"protocol/p5_split.json",audit)
    write_json(output/"protocol_audit.json",audit)
    write_json(output/"schema.json",schema())
    write_json(output/"status.json",{**facts,"gpu_profiles":"pending"})
    if not (output/"selection.json").exists():
        write_json(output/"selection.json",{"state":"pending","methods":[]})
    print(json.dumps(facts,ensure_ascii=False))


def gates(root,profile,commit,selection,audit):
    gates={}
    for file in sorted(root.glob("p5-*/results/p5/status.json")):
        run=file.parents[2]
        state=read(file)
        config=read(run/"config.json")
        if config["commit"]!=commit or state["state"] not in {"completed","completed_with_failures"}:
            continue
        checks=file.parent/"gates.json"
        if checks.is_file():
            gates[config["profile"]]=read(checks)|{"run":state["run_id"]}
    if profile=="smoke":
        return False
    if not gates.get("smoke",{}).get("generation"):
        raise ValueError("Run the real-model smoke generation and unchanged-policy gates on this commit first")
    if profile=="confirmation":
        if (not selection or selection.get("state")!="frozen" or selection.get("commit")!=commit
             or selection.get("confirmation_ids_sha256")!=audit["hashes"]["confirmation"]
             or not 1<=len(selection.get("methods",[]))<=3
             or selection.get("source_run")!=gates.get("pilot",{}).get("run")):
            raise ValueError("Independent confirmation requires a frozen completed-pilot selection and matching cohort")
    return bool(gates.get("core",{}).get("mathematics"))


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
        args.max_hours=CAPS[args.profile]
    if args.profile=="smoke" and not 0<args.max_hours<=.5:
        raise ValueError("Smoke cumulative ceiling is at most 0.5 hours")
    if args.max_hours>4 and not args.expanded_budget:
        raise ValueError("Above 4 hours requires the explicit --expanded-budget flag")
    commit=git("rev-parse","HEAD")
    selection=read(args.selection) if args.selection else None
    root=RUNS/"p5"
    from probllada.llada import load_checkpoint
    from .diagnostics import belief_screen, decision_screen
    from .experiments import generation_job
    from .output import export_run
    with lock(root):
        cfg["math_verified"]=gates(root,args.profile,commit,selection,audit)
        if args.profile=="confirmation":
            cfg["controllers"]=selection["methods"]
        protect_split(DATA/"protocol/p5_split.json",audit)
        pin={"profile":args.profile,"commit":commit,"model":MODEL_REVISION,"gpu":device.name,"cfg":cfg,
             "precision":"bfloat16","backend":"native+math_sdpa_diagnostics",
             "split_hashes":audit["hashes"],"selection":selection}
        run=Run(root,pin,args.max_hours,args.resume,args.retry_failed)
        write_json(run.results/"environment.json",{**pin,"torch":str(torch.__version__),"compiled_cuda":torch.version.cuda})
        write_json(run.results/"protocol_audit.json",audit)
        if not any(run.pending(jobs)):
            export_run(run.path,jobs)
            run.update(run.terminal_state(jobs),total=len(jobs))
            return
        cache=Cache(root/"cache",pin)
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
                try:
                    q=questions[job["sample_id"]]
                    with torch.no_grad():
                        if args.profile=="core":
                            data=belief_screen(job,q,model,tokenizer,cfg,timeout,cache)
                            if job["diagnostic_index"]<cfg["mathematics_states"]:
                                extra=decision_screen(job,q,model,tokenizer,cfg,timeout)
                                for name,rows in extra.items():
                                    data.setdefault(name,[]).extend(rows)
                        else:
                            data=generation_job(job,q,model,tokenizer,cfg,timeout)
                            if args.profile=="smoke":
                                try:
                                    extra=decision_screen(job,q,model,tokenizer,cfg,timeout)
                                except (ValueError,RuntimeError,TimeoutError) as exc:
                                    extra={"failures":[{"method":"smoke_mathematics","reason":type(exc).__name__,
                                                        "traceback":traceback.format_exc()}]}
                                    if isinstance(exc,torch.OutOfMemoryError):
                                        torch.cuda.empty_cache()
                                for name,rows in extra.items():
                                    data.setdefault(name,[]).extend(rows)
                    write_json(run.path/"samples"/f"{key}.json",{"job":job,"tables":data})
                except Exception as exc:
                    write_json(run.path/"failures"/f"{key}.json",{"key":key,"reason":type(exc).__name__,
                                                                 "traceback":traceback.format_exc()})
                    if isinstance(exc,torch.OutOfMemoryError):
                        torch.cuda.empty_cache()
                    if "equivalence failed" in str(exc).lower():
                        run.hard_failure=True
                        break
                finally:
                    run.inflight_start=None
                    run.update("running",total=len(jobs))
                print(f"{run.path.name} {key}",flush=True)
        export_run(run.path,jobs)
        run.update(run.terminal_state(jobs),total=len(jobs))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",choices=PROFILES,default="smoke")
    parser.add_argument("--max-hours",type=float)
    parser.add_argument("--resume",action="store_true")
    parser.add_argument("--retry-failed",action="store_true")
    parser.add_argument("--expanded-budget",action="store_true")
    parser.add_argument("--selection",type=Path)
    parser.add_argument("--plan",action="store_true")
    parser.add_argument("--prepare-cpu",action="store_true")
    args=parser.parse_args()
    if not (args.plan or args.prepare_cpu) and os.environ.get("PROBLLADA_P5_GPU")!="1":
        parser.error("GPU execution requires explicit PROBLLADA_P5_GPU=1")
    questions,audit=freeze_splits()
    if args.prepare_cpu:
        prepare(audit)
        return
    cfg=settings(args.profile)
    jobs=list(plan(args.profile,cfg,audit))
    if args.plan:
        print(f"{args.profile} {len(jobs)} jobs; split {jobs[0]['partition']}; cumulative default {CAPS[args.profile]} hours")
        return
    compute(args,questions,audit,cfg,jobs)


if __name__=="__main__":
    main()
