"""Equal-budget intervention branches and covariance-supported latent proposals."""

import statistics
from collections import Counter, defaultdict

import torch

from probllada.p2fix.generation import arithmetic_checks
from probllada.p4.covariance import pass_at_k
from probllada.p4.generation import generate, select
from probllada.p4.probes import layout, rng

from .answer_extraction import extract
from .decision_moments import gaussian_flip, input_vjp
from .future_belief import make_proposal, protected_probe


def match_swaps(tokens,schedule,step,mask,baseline,*,risk,matching,count):
    start,stop=schedule.block_bounds(step)
    eligible=torch.zeros_like(tokens,dtype=torch.bool)
    eligible[start:stop]=tokens[start:stop].eq(mask)
    budget=schedule.counts()[step]
    baseline_ids=select(baseline,eligible,budget)
    outside=eligible.clone()
    outside[baseline_ids]=False
    count=min(count,len(baseline_ids),int(outside.sum()))
    if count<=0:
        return None
    order=risk[baseline_ids].argsort(descending=True,stable=True)
    selected=baseline_ids[order[:count]]
    replacements=[]
    for target in selected:
        distance=(matching-matching[target]).abs().masked_fill(~outside,torch.inf)
        other=int(distance.argmin())
        outside[other]=False
        replacements.append(other)
    common=baseline_ids[~torch.isin(baseline_ids,selected)]
    return selected,torch.tensor(replacements,device=tokens.device),common


def swap_branches(make_forward,tokens,schedule,step,mask,swap,*,delay,seed,strategy="confidence"):
    targets,replacements,common=swap
    if delay<1:
        raise ValueError("Delay must be positive")
    blocks_until_end=step
    while blocks_until_end+1<schedule.steps and schedule.block_bounds(blocks_until_end+1)==schedule.block_bounds(step):
        blocks_until_end+=1
    until=min(step+delay,blocks_until_end)

    def postpone(_,logits,allowed,base,confidence,margin,step_index,budget,forward):
        banned=targets[allowed[targets]]
        if step_index>=until or not len(banned):
            return base,[]
        if int(allowed.sum())-len(banned)<budget:
            return base,[{"defer_released":"insufficient_alternatives"}]
        scores=base.clone()
        scores[banned]=torch.finfo(base.dtype).min
        return scores,[]

    now=generate(make_forward(),tokens,schedule,mask,start=step,seed=seed,strategy=strategy,
                 first_choice=torch.cat((common,targets)))
    deferred=generate(make_forward(),tokens,schedule,mask,start=step,seed=seed,strategy=strategy,policy=postpone,
                      first_choice=torch.cat((common,replacements)))
    committed={p:r["step"] for r in deferred.trace for p in r["committed"]}
    actual={str(int(p)):committed[int(p)]-step for p in targets}
    return now,deferred,{"requested_delay":delay,"actual_delays":actual,"last_block_step":blocks_until_end,
                         "targets":targets.tolist(),"replacements":replacements.tolist(),"count":len(targets),
                         "common":common.tolist(),"actual_delay_shorter":any(v<delay for v in actual.values())}


def remask_positions(tokens,mask,prompt_length,block_bounds,*,special_ids=()):
    left,right=block_bounds
    state=layout(tokens,mask,prompt=torch.arange(len(tokens),device=tokens.device)<prompt_length,
                 special_ids=special_ids)
    pos=state.visible.nonzero().flatten()
    return state,pos[(pos>=left)&(pos<right)]


def committed_scores(forward,state,positions,config,*,seed,method,groups=4):
    if (state.tokens[positions]==state.mask_id).any():
        raise ValueError("A committed-token score requires the original visible token")
    result={}
    details=[]
    random=rng(state.tokens.device,seed)
    for group in positions.tensor_split(min(groups,len(positions))) if len(positions) else ():
        if not forward.can_probe(1):
            break
        x=state.tokens.clone()
        a=x[group].clone()
        x[group]=state.mask_id
        fixed=state.with_tokens(x)
        logits=forward(x[None],kind="probe")[0]
        selected=logits[group].float()
        prob=selected.softmax(-1).gather(-1,a[:,None]).flatten()
        rival=selected.clone().scatter_(-1,a[:,None],-torch.inf).amax(-1)
        signed=selected.gather(-1,a[:,None]).flatten()-rival
        if method=="random":
            values=torch.rand(len(group),device=x.device,generator=random)
        elif method=="masked_confidence":
            values=1-prob
        elif method=="masked_margin":
            values=-signed
        elif method in {"mean_shift_risk","directional_sensitivity"}:
            protect=torch.zeros_like(fixed.editable)
            protect[group]=True
            law=make_proposal(fixed,logits,protect,config)
            if law.active.any() and forward.can_probe(1,vjp=len(group)):
                with forward.derivatives(vjp=len(group),rows=1):
                    stats,*_=input_vjp(forward.model,fixed,logits,group,law,anchors=a,forward=forward)
                values=(gaussian_flip(stats.mean,stats.variance) if method=="mean_shift_risk"
                        else stats.contributions.abs().sum(0))
            else:
                values=1-prob
        else:
            belief,meta=protected_probe(fixed,logits,group,config,forward,generator=random,anchors=a)
            values=(1-prob) if belief is None else belief[method]
            details.append({**meta,"positions":group.tolist()})
        result.update({int(pos):float(val) for pos,val in zip(group,values,strict=True)})
    return result,details


def covariance_direction(factors,gradient,radius):
    if factors.shape[1:]!=gradient.shape or radius<0 or not factors.isfinite().all() or not gradient.isfinite().all():
        raise ValueError("Invalid covariance factor shape, radius or values")
    flat=factors.flatten(1)
    projected=flat@gradient.flatten()
    norm=projected.norm()
    if not len(projected) or float(norm)==0 or radius==0:
        return torch.zeros_like(gradient)
    return (flat.T@(radius*projected/norm)).reshape_as(gradient)


def matched_rms(delta,rms):
    if rms<0 or not delta.isfinite().all():
        raise ValueError("Invalid noise or RMS")
    observed=delta.square().mean().sqrt()
    return delta*(rms/observed) if float(observed)>0 else torch.zeros_like(delta)


def perturbations(center,factors,gradient,rms,*,generator):
    plus=covariance_direction(factors,gradient,1.)
    Gaussian=torch.randn((len(factors),),device=center.device,dtype=factors.dtype,generator=generator)
    cov=(Gaussian@factors.flatten(1)).reshape_as(center)
    iso=torch.randn(center.shape,device=center.device,dtype=factors.dtype,generator=generator)
    return {name:matched_rms(noise,rms) for name,noise in
            (("positive",plus),("negative",-plus),("covariance",cov),("isotropic",iso))}


def confidence_score(result):
    values=[]
    for r in result.trace:
        conf=dict(zip(r["positions"],r["confidence"],strict=True))
        values.extend(conf[p] for p in r["committed"] if p in conf)
    return statistics.mean(values) if values else 0.


def choose(rows,method):
    """Deployment selection accepts text and scores only. The reference lives with evaluation."""
    if not rows:
        raise ValueError("Need at least one candidate")
    if method=="confidence":
        return max(range(len(rows)),key=lambda i:rows[i]["confidence"])
    if method=="future_support":
        return max(range(len(rows)),key=lambda i:rows[i].get("future_support",float("-inf")))
    answers=[extract(row["text"],contextual=True).answer for row in rows]
    if method=="majority":
        votes=Counter(a for a in answers if a is not None)
        return max(range(len(rows)),key=lambda i:(votes[answers[i]],rows[i]["confidence"]))
    if method=="verifier":
        def verified(i):
            observed=Counter(r["label"] for r in arithmetic_checks(rows[i]["text"]))
            return -observed["arithmetic_error"], observed["verified"], rows[i]["confidence"]
        return max(range(len(rows)),key=verified)
    raise ValueError(f"Unknown choice method {method}")


def diversity(rows):
    count=len(rows)
    if count<1:
        raise ValueError("Empty generation population")
    correct=sum(r["correct"] for r in rows)
    sanitized=[{k:r[k] for k in ("text","confidence","future_support") if k in r} for r in rows]
    methods=["confidence","majority","verifier"]
    if all("future_support" in r for r in rows):
        methods.append("future_support")
    measured_rms=[r["perturbation_rms"] for r in rows if "perturbation_rms" in r]
    return {"candidates":count,"correct_candidates":correct,
            **{f"pass_at_{k}":pass_at_k(count,correct,k) for k in (1,4,8) if k<=count},
            **{f"{name}_selected_correct":rows[choose(sanitized,name)]["correct"]
               for name in methods},
            "unique_answers":len({r["answer"] for r in rows if r["answer"] is not None}),
            "unique_correct_texts":len({r["text"] for r in rows if r["correct"]}),
            "mean_perturbation_rms":statistics.mean(measured_rms) if measured_rms else None,
            "sum_forward_rows":sum(r["forward_rows"] for r in rows),
            "total_wall_seconds":sum(r["wall_seconds"] for r in rows),
            "selection_forward_rows":sum(r.get("selection_forward_rows",0) for r in rows),
            "selection_seconds":sum(r.get("selection_seconds",0) for r in rows),
            "sampling_estimand":"coverage of these correlated generated candidates"}
