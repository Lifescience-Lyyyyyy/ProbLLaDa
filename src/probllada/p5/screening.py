"""Grouped protected sampling on reference and model-generated states."""

import re

import torch

from probllada.llada import prompt_ids
from probllada.p2fix.data import stable_seed
from probllada.p4.generation import Schedule, generate, initial_tokens
from probllada.p4.probes import layout, rng

from .controller import ProfiledForward
from .diagnostics import proposal_settings, recovery
from .experiments import output_record
from .future_belief import ablations, protected_probe
from .protocol import prompt


def target_groups(masked, count, width, generator):
    positions=masked.nonzero().flatten()
    order=torch.randperm(len(positions),device=positions.device,generator=generator)
    chosen=positions[order[:count]]
    return chosen.split(min(width,max(1,len(positions)-1))) if len(positions)>1 else ()


def trajectory_observation(trace,position,start,final):
    rows=[]
    for row in trace[start:]:
        if position not in row["positions"]:
            break
        index=row["positions"].index(position)
        rows.append((row["step"],row["top1"][index]))
        if position in row["committed"]:
            break
    if not rows:
        raise ValueError("Target is already committed at the observation state")
    return {"natural_prediction_changes":sum(a[1]!=b[1] for a,b in zip(rows,rows[1:])),
            "observable_steps":len(rows),"commit_step":rows[-1][0],
            "final_token":int(final[position]),"later_top1":[token for _,token in rows[1:]]}


def screen(job,question,model,tokenizer,cfg,deadline,cache):
    trajectory=job["task"]=="trajectory_belief"
    seed=stable_seed(cfg["seed"],job["sample_id"],job.get("state_index",0))
    make=lambda:ProfiledForward(model,batch=cfg["batch"],deadline=deadline,budget=cfg["budget"])
    runtime=[]
    if trajectory:
        prefix=prompt_ids(tokenizer,model,prompt(question["question"],cfg["prompt"]))[0]
        schedule=Schedule(len(prefix),job["length"],job["steps"],job["block"])
        mask=model.config.mask_token_id
        baseline=generate(make(),initial_tokens(prefix,schedule.length,mask),schedule,mask,seed=seed)
        runtime.append({"method":"trajectory_baseline","scope":"shared_offline_diagnostic",**baseline.accounting})
        step=int((.25,.5,.75)[job["state_index"]]*schedule.steps)
        x=baseline.states[step]
        state=layout(x,mask,prompt=torch.arange(len(x),device=x.device)<len(prefix),
                     special_ids=tokenizer.all_special_ids)
        final=baseline.tokens
        correct=output_record(baseline,question,tokenizer,model,schedule)["correct"]
        kinds=None
        left,right=schedule.block_bounds(step)
        eligible=state.masked & (torch.arange(len(x),device=x.device)>=left) & (
            torch.arange(len(x),device=x.device)<right)
    else:
        state,final,kinds=recovery(job,question,model,tokenizer,with_kinds=True)
        eligible=state.masked
        step=correct=None
    anchor=make()
    logits=anchor(state.tokens[None])[0]
    p,top=logits.float().softmax(-1).max(-1)
    margin=-logits.float().topk(2).values.diff().flatten()
    groups=target_groups(eligible,cfg["targets"],cfg["protected_group"],rng(logits.device,seed))
    if not groups:
        return {"failures":[{"reason":"no_eligible_context","state":"skipped_infeasible"}],"runtime_profile":runtime}
    positions=torch.cat(groups)
    natural_sample=set(positions.tolist())
    natural=eligible.nonzero().flatten()
    commit_count=schedule.counts()[step] if trajectory else max(1,len(natural)//4)
    cutoff=p[natural].topk(min(commit_count,len(natural))).values[-1]
    low_margin=margin[natural].median()
    kinds_by_pos={}
    for pos in natural.tolist():
        word=tokenizer.decode([int(final[pos])]).strip() if kinds is None else ""
        category=(kinds[pos] if kinds is not None else "numerical" if re.search(r"\d",word) else
                  "operator" if re.fullmatch(r"[-+*/=×÷^()]+",word) else "reasoning")
        fraction=float(pos-int(natural[0]))/max(1,int(natural[-1]-natural[0])+1)
        tags=[category,("early","middle","late")[min(2,int(fraction*3))]]
        tags += [f"confidence_ge_{threshold:.2f}" for threshold in (.9,.95,.99) if p[pos]>=threshold]
        if abs(float(p[pos]-cutoff))<=.03:
            tags.append("near_commitment")
        if margin[pos]<=low_margin:
            tags.append("low_margin")
        kinds_by_pos[pos]=tags
    # Diagnostic strata use additional positions and cannot enter the uniform estimate.
    extra=set()
    for tag in cfg.get("boost_strata",()):
        pool=[i for i,tags in kinds_by_pos.items() if tag in tags and i not in natural_sample and i not in extra]
        if pool:
            order=torch.randperm(len(pool),device=logits.device,generator=rng(logits.device,stable_seed(seed,tag)))
            extra.update(pool[i] for i in order[:2].tolist())
    if extra:
        n=min(cfg["protected_group"],int(state.masked.sum())-1)
        groups+=torch.tensor(sorted(extra),device=logits.device).split(n)
    metrics=[{"stratum":tag,"eligible_targets":sum(tag in v for v in kinds_by_pos.values()),
              "selected_targets":sum(tag in kinds_by_pos[i] for i in positions.tolist()),
              "oversampled_targets":sum(tag in kinds_by_pos[i] for i in extra),
              "error_count":sum(tag in kinds_by_pos[i] and bool(top[i]!=final[i]) for i in positions.tolist()),
              "eligible_context":int(state.masked.sum())>1}
             for tag in sorted(set().union(*map(set,kinds_by_pos.values())))]
    runtime.append({"method":"anchor","scope":"shared_offline_diagnostic",**anchor.record()})
    rows,observations,counts=[],[],[]
    methods=[(name,k,None) for name in cfg["screen"] for k in cfg["stochastic_k"]]
    methods += [("future_fixed_count",1,"confidence"),("future_fixed_count",1,"margin"),
                ("future_fixed_count",1,None),("future_fixed_count",4,None)]
    for name,k,det in methods:
        method=f"{name}-{k}" if det is None else f"deterministic_{det}"
        measured=make()
        for i,group in enumerate(groups):
            values,info=protected_probe(state,logits,group,proposal_settings(name,k),measured,
                                        generator=rng(logits.device,stable_seed(seed,i)),deterministic=det,cache=cache)
            counts.append({"method":method,"group":i,"requested_k":k,**info})
            if values is None:
                continue
            readouts={**ablations(values),"margin":-margin[group]}
            for j,pos in enumerate(group.tolist()):
                meta={"method":method,"position":pos,"tags":kinds_by_pos[pos],"confidence":float(p[pos]),
                      "sampling":"uniform" if pos in natural_sample else "strata_boost",
                      "is_error":bool(top[pos]!=final[pos]),"estimand":"token_consistency" if trajectory else "reference_recovery"}
                rows.extend({**meta,"readout":metric,"score":float(score[j])} for metric,score in readouts.items())
                if trajectory:
                    observations.append({**meta,"step":step,"original_top1":int(top[pos]),"original_margin":float(margin[pos]),
                        "final_numerical_correctness":correct,
                        **{name:float(values[name][j]) for name in ("support_mean","support_variance","future_flip",
                                                                  "adaptation_value","information_value")},
                        **trajectory_observation(baseline.trace,pos,step,final)})
        runtime.append({"method":method,"scope":"shared_offline_diagnostic",**measured.record()})
    return {"token_metrics":rows,"future_belief_screen":counts,"future_belief_stratified":metrics,
            "trajectory_belief":observations,"runtime_profile":runtime}
