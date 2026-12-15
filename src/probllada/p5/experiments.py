"""Real-model generation workers, kept separate from historical scoring."""

import time

import torch

from probllada.llada import official_generate, prompt_ids
from probllada.p2fix.data import stable_seed
from probllada.p2fix.probes import forward_hidden
from probllada.p2fix.propagation import propagate, trace
from probllada.p4.covariance import directional, input_gradients, moments as embedding_moments
from probllada.p4.generation import Schedule, generate, initial_tokens, select
from probllada.p4.probes import layout, rng

from .answer_extraction import VERSION, answer_protocols, score
from .controller import ProfiledForward, policy
from .decision_moments import gaussian_flip, input_vjp
from .diagnostics import proposal_settings
from .future_belief import make_proposal, protected_probe
from .interventions import (choose, committed_scores, confidence_score, diversity, match_swaps,
                            matched_rms, perturbations, remask_positions, swap_branches)
from .precision_reference import math_backend, suffix_function
from .protocol import prompt


def output_record(result,question,tokenizer,model,schedule):
    ids=result.tokens[schedule.prompt_length:].tolist()
    stop={model.config.eos_token_id,tokenizer.convert_tokens_to_ids("<|eot_id|>")}
    first_eos=next((i for i,word in enumerate(ids) if word in stop),None)
    text=tokenizer.decode(ids[:first_eos],skip_special_tokens=True)
    outputs=answer_protocols(text,truncated=first_eos is None)
    reference=answer_protocols(question["answer"])["E2"].answer
    if reference is None:
        reference=answer_protocols(question["answer"],truncated=False)["E1"].answer
    if reference is None:
        raise ValueError("Pinned reference has no numerical conclusion")
    parsed=outputs["E3"]
    lines=text.rstrip().splitlines()
    return {"text":text,"generated_ids":ids,"reference_answer":reference,"answer":parsed.answer,
            "correct":score(parsed,reference),"parse_status":parsed.status,"format_compliant":
            bool(lines and lines[-1].strip().startswith("#### ") and parsed.answer is not None),
            "legacy_correct":score(outputs["E4"],reference),"extractor":VERSION,
            "first_eos":first_eos,"actual_length":len(ids) if first_eos is None else first_eos,
            "truncated":first_eos is None,"mask_residual":ids.count(model.config.mask_token_id),
            "confidence":confidence_score(result),"wall_seconds":result.wall_seconds,**result.accounting}


def masked_support(tokens,positions,mask,forward):
    probe=tokens.clone()
    probe[positions]=mask
    logits=forward(probe[None],kind="probe")[0,positions].float()
    return float(logits.softmax(-1).gather(-1,tokens[positions,None]).mean())


def generation_job(job,question,model,tokenizer,cfg,deadline,cache=None):
    text_prompt=prompt(question["question"],cfg["prompt"])
    prefix=prompt_ids(tokenizer,model,text_prompt)[0]
    schedule=Schedule(len(prefix),job["length"],job["steps"],job["block"])
    mask=model.config.mask_token_id
    tokens=initial_tokens(prefix,schedule.length,mask)
    eos_ids=tuple(tokenizer.all_special_ids)
    seed=stable_seed(cfg["seed"],job["sample_id"],job["length"])
    result={name:[] for name in ("generation_results","controller_results","counterfactual_results",
                                "intervention_susceptibility","remasking_results","diversification_results",
                                "runtime_profile","failures")}
    def forward():
        return ProfiledForward(model,batch=cfg["batch"],deadline=deadline,budget=cfg["budget"])
    def record(name,generated,*,schedule_used=schedule,**metadata):
        row={"strategy":name,"length":schedule_used.length,"steps":schedule_used.steps,"block":schedule_used.block,
             "prompt_variant":cfg["prompt"],"prompt_text":text_prompt,"temperature":0.,"cfg":0.,
             "batch":cfg["batch"],"backend":"native","precision":str(next(model.parameters()).dtype),
             **output_record(generated,question,tokenizer,model,schedule_used),**metadata}
        result["generation_results"].append(row)
        result["runtime_profile"].append({"method":name,"scope":"standalone_deployment",**generated.accounting})
        return row

    baseline=generate(forward(),tokens,schedule,mask,seed=seed)
    primary=record("confidence",baseline)
    if job["profile"]=="smoke":
        with torch.no_grad():
            checked=official_generate()(model,prefix[None],steps=schedule.steps,gen_length=schedule.length,
                                        block_length=schedule.block,temperature=0.,cfg_scale=0.,mask_id=mask)
        if not torch.equal(checked[0],baseline.tokens):
            raise RuntimeError("P5 official generation equivalence failed")
        zero=policy({"mode":"mean","alpha":0.},mask,len(prefix),eos_ids,proposal_settings("future_random"),seed)
        null=generate(forward(),tokens,schedule,mask,seed=seed,policy=zero)
        if not torch.equal(null.tokens,baseline.tokens) or null.accounting["probe_rows"]:
            raise RuntimeError("P5 controller zero-coefficient equivalence failed")
        result["controller_results"].append({"method":"smoke_hard_gates","official_equivalent":True,"zero_equivalent":True})
    if job["profile"] in {"smoke","pilot","confirmation"}:
        for name in cfg.get("baselines",[]):
            record(name,generate(forward(),tokens,schedule,mask,seed=seed,strategy=name))
        if cfg.get("longer_baseline") and schedule.steps*2<=schedule.length:
            more=Schedule(schedule.prompt_length,schedule.length,schedule.steps*2,schedule.block)
            record("confidence_more_steps",generate(forward(),tokens,more,mask,seed=seed),schedule_used=more)
        replay_rows=None
        for spec in cfg.get("controllers",[]):
            name=spec["name"]
            if spec.get("requires_math") and not cfg.get("math_verified"):
                result["failures"].append({"method":name,"state":"pending","reason":"matching real-model mathematics gate not passed"})
                continue
            ctrl=policy(spec,mask,len(prefix),eos_ids,proposal_settings(spec["proposal"],spec.get("k",4)),seed,
                        cache=None)
            try:
                generated=generate(forward(),tokens,schedule,mask,seed=seed,policy=ctrl,
                                   strategy=spec.get("base","confidence"))
            except (RuntimeError, ValueError) as exc:
                result["failures"].append({"method":name,"reason":type(exc).__name__,"message":str(exc)})
                if isinstance(exc,torch.OutOfMemoryError):
                    torch.cuda.empty_cache()
                if isinstance(exc,TimeoutError):
                    break
                continue
            record(name,generated)
            events=[ev for step in generated.trace for ev in step["probe"] if ev.get("triggered")]
            result["controller_results"].append({"method":name,"triggers":len(events),
                "reorders":sum(r.get("reordered",False) for r in events),
                "no_op":sum(not r.get("reordered",False) for r in events),
                "candidate_groups":sum(r.get("candidate_groups",0) for r in events),
                "candidates":sum(r.get("candidate_count",0) for r in events),**generated.accounting})
            if replay_rows is None:
                replay_rows=generated.accounting["probe_rows"]
        if cfg.get("replay") and replay_rows:
            def placebo(x,l,a,s,c,m,step,count,account):
                if step==schedule.steps//2 and account.can_probe(replay_rows):
                    for _ in account.stream(x.expand(replay_rows,-1),kind="candidate"):
                        pass
                return s,[]
            record("confidence_replay_placebo",generate(forward(),tokens,schedule,mask,seed=seed,policy=placebo))
        if cfg.get("ordinary_candidates"):
            ordinary=[]
            for k in range(cfg["ordinary_candidates"]):
                r=generate(forward(),tokens,schedule,mask,seed=stable_seed(seed,k),temperature=.5)
                ordinary.append(record("ordinary_temperature",r,candidate=k,temperature=.5))
            result["diversification_results"].append({"method":"ordinary_temperature",**diversity(ordinary)})
    if job["profile"]=="intervention":
        interventions(job,cfg,model,tokenizer,schedule,baseline,primary,seed,forward,record,result)
    if job["profile"]=="diversification":
        latent(job,cfg,model,tokenizer,schedule,baseline,seed,forward,record,result)
    return result


def interventions(job,cfg,model,tokenizer,schedule,baseline,primary,seed,forward,record,result):
    mask=model.config.mask_token_id
    used_schedule=cfg.get("commit_grid",[[.5,2,2],[.5,4,4],[.25,2,2],[.75,2,2]])
    timing,count,delay=used_schedule[job["diagnostic_index"]%len(used_schedule)]
    step=min(schedule.steps-2,int(schedule.steps*timing))
    current=baseline.states[step]
    shared=forward()
    logits=shared(current[None],kind="probe")[0]
    p=logits.softmax(-1).amax(-1)
    margin=-logits.float().topk(2).values.diff().flatten()
    group=torch.arange(len(current),device=current.device)
    left,right=schedule.block_bounds(step)
    state=layout(current,mask,prompt=group<schedule.prompt_length,special_ids=tokenizer.all_special_ids)
    eligible=state.masked&(group>=left)&(group<right)
    ncommit=schedule.counts()[step]
    selection=cfg.get("target_selection",["confidence","margin","future_flip","future_anchor_risk","adaptation_value",
                                         "random","mean_shift_risk","directional_sensitivity"])
    by=selection[job["diagnostic_index"]%len(selection)]
    risk=-p
    if by=="margin":
        risk=-margin
    elif by=="random":
        risk=torch.rand(p.shape,device=p.device,generator=rng(p.device,seed))
    elif by!="confidence" and int(eligible.sum())>ncommit:
        near=eligible.nonzero().flatten()
        near=near[p[near].argsort(descending=True)][max(0,ncommit-8):ncommit]
        speculative_config=proposal_settings("future_random") if by!="mean_shift_risk" else proposal_settings("future_fixed_count")
        if by in {"mean_shift_risk","directional_sensitivity"}:
            mask_target=torch.zeros_like(eligible)
            mask_target[near]=True
            law=make_proposal(state,logits,mask_target,speculative_config)
            if law.active.any() and shared.can_probe(1,vjp=len(near)):
                with math_backend(),shared.derivatives(vjp=len(near),rows=1):
                    dm,*_=input_vjp(model,state,logits,near,law,forward=shared)
                risk[near]=gaussian_flip(dm.mean,dm.variance) if by=="mean_shift_risk" else dm.contributions.abs().sum(0)
        else:
            belief,info=protected_probe(state,logits,near,speculative_config,shared,generator=rng(p.device,seed))
            if belief is not None:
                risk[near]=belief[by]
    swap=match_swaps(current,schedule,step,mask,p,risk=risk,matching=margin,count=count)
    if swap:
        immediate,later,meta=swap_branches(forward,current,schedule,step,mask,swap,delay=delay,seed=seed)
        a,b=record("commit_now",immediate),record("defer",later)
        touched=int(immediate.tokens.ne(later.tokens).sum())
        summary={"selector":by,"step":step,"requested_count":count,"token_changes":touched,
                 "baseline_correct":a["correct"],"method_correct":b["correct"],
                 "answer_changed":a["answer"]!=b["answer"] if a["answer"] is not None and b["answer"] is not None else None,
                 "utility":int(b["correct"])-int(a["correct"]),"shared_cost":shared.record(),
                 "extra_seconds":b["wall_seconds"]+shared.probe_seconds-a["wall_seconds"],**meta}
        result["counterfactual_results"].append(summary)
        result["intervention_susceptibility"].append(summary)
    else:
        result["failures"].append({"method":"commitment_swap","reason":"no_same_budget_alternative","step":step})

    if swap and job["diagnostic_index"]%4==0:
        target=swap[0][:1]
        pool=eligible.clone()
        pool[target]=False
        fixed=state.masked & ~pool
        law=make_proposal(state,logits,fixed,proposal_settings("future_random"))
        count=min(2,ncommit,int(law.active.sum()))
        if count and shared.can_probe(5,vjp=1):
            with math_backend(),shared.derivatives(vjp=1,rows=1):
                stats,*_=input_vjp(model,state,logits,target,law,forward=shared)
            positions=law.active.nonzero().flatten()
            ranks={
                "random":torch.rand(len(positions),device=p.device,generator=rng(p.device,seed)),
                "local":-(positions-target).abs(),
                "directional_sensitivity":stats.contributions[:,0].abs(),
                "independent_variance_contribution":stats.independent_position_variance[:,0],
            }
            for name,rank in ranks.items():
                selected=positions[rank.argsort(descending=True,stable=True)[:count]]
                completed=current.clone()
                completed[selected]=logits[selected].argmax(-1)
                outcome=shared(completed[None],kind="probe")[0,target].argmax(-1)
                rest=pool.clone()
                rest[selected]=False
                first=torch.cat((selected,select(p,rest,ncommit-count)))
                alternative=generate(forward(),current,schedule,mask,start=step,seed=seed,first_choice=first)
                variant=record(f"context_{name}",alternative)
                result["intervention_susceptibility"].append({
                    "intervention":"context_contribution","selector":name,"step":step,"target":target.tolist(),
                    "context_positions":selected.tolist(),"candidate_count":1,"fixed_net_budget":ncommit,
                    "target_prediction_changed":bool(outcome.ne(logits[target].argmax(-1)).any()),
                    "token_changes":int(alternative.tokens.ne(baseline.tokens).sum()),
                    "baseline_correct":primary["correct"],"method_correct":variant["correct"],
                    "utility":int(variant["correct"])-int(primary["correct"]),"shared_cost":shared.record(),
                    "continuation_cost":alternative.accounting})
        result["failures"].append({"method":"context_high_attention","state":"not_implemented",
                                    "reason":"Pinned upstream raises when output_attentions is enabled"})

    timings=cfg.get("remask_timing",["middle","late","every_eighth","conflict"])
    timing_name=timings[job["diagnostic_index"]%len(timings)]
    if timing_name=="late":
        steps=[int(.75*schedule.steps)]
    elif timing_name=="every_eighth":
        steps=list(range(8,schedule.steps-1,8))
    elif timing_name=="conflict":
        steps=[step] if float(p[eligible].max()-p[eligible].min())>.05 else []
    else:
        steps=[schedule.steps//2]
    for when in steps[:cfg.get("max_remask_states",2)]:
        x=baseline.states[when]
        local,positions=remask_positions(x,mask,schedule.prompt_length,schedule.block_bounds(when),special_ids=tokenizer.all_special_ids)
        if not len(positions):
            continue
        methods=cfg.get("remask_methods",["masked_confidence","future_anchor_risk","future_flip","masked_margin",
                                         "corrected_original","mean_shift_risk","directional_sensitivity","random"])
        name=methods[job["diagnostic_index"]%len(methods)]
        f=forward()
        proposal_name="corrected_original" if name=="corrected_original" else "future_fixed_count" if name=="mean_shift_risk" else "future_random"
        score_method="future_flip" if name=="corrected_original" else name
        with math_backend():
            scores,details=committed_scores(f,local,positions,proposal_settings(proposal_name),seed=seed,method=score_method)
        if not scores:
            continue
        ratio=cfg.get("remask_ratios",[.05,.1,.2])[job["diagnostic_index"]%len(cfg.get("remask_ratios",[.05,.1,.2]))]
        n=max(1,round(len(positions)*ratio))
        n=min(n,len(scores))
        sorted_pos=sorted(scores,key=scores.get)
        random_keys=torch.randperm(len(sorted_pos),device=x.device,generator=rng(x.device,seed)).tolist()
        grouped={"high":sorted_pos[-n:],"low":sorted_pos[:n],"random":[sorted_pos[i] for i in random_keys[:n]]}
        selection_targets=torch.tensor(grouped["high"],device=x.device)
        original_support=forward()
        selection_rows=[{**primary,"future_support":masked_support(baseline.tokens,selection_targets,mask,original_support)}]
        for branch,indices in grouped.items():
            targets=torch.tensor(indices,device=x.device)
            alt=generate(forward(),x,schedule,mask,start=when,seed=seed,remask=targets)
            variant=record(f"remask_{name}_{branch}",alt,remask_step=when)
            support=forward()
            support_score=masked_support(alt.tokens,selection_targets,mask,support)
            selection_rows.append({**variant,"future_support":support_score})
            result["remasking_results"].append({"method":name,"timing":timing_name,"branch":branch,"step":when,
                "positions":indices,"old_ids":x[targets].tolist(),"new_ids":alt.tokens[targets].tolist(),
                "chosen_scores":[scores[v] for v in indices],"probe_details":details,"shared_cost":f.record(),
                "selection_support_cost":support.record(),"future_support":support_score,"continuation_cost":alt.accounting,
                "baseline_correct":primary["correct"],"method_correct":variant["correct"],
                "output_token_changes":int(alt.tokens.ne(baseline.tokens).sum()),
                "latency":alt.wall_seconds+f.probe_seconds+support.probe_seconds})
        result["remasking_results"].append({"method":name,"step":when,"branch":"selection",
            "support_positions":selection_targets.tolist(),"baseline_future_support":selection_rows[0]["future_support"],
            "baseline_support_cost":original_support.record(),
            "oracle_correct":any(r["correct"] for r in selection_rows),
            **{f"{criterion}_correct":selection_rows[choose(selection_rows,criterion)]["correct"]
               for criterion in ("confidence","majority","verifier","future_support")}})


def latent(job,cfg,model,tokenizer,schedule,baseline,seed,forward,record,result):
    mask=model.config.mask_token_id
    step=schedule.steps//2
    current=baseline.states[step]
    left,right=schedule.block_bounds(step)
    state=layout(current,mask,prompt=torch.arange(len(current),device=current.device)<schedule.prompt_length,
                 special_ids=tokenizer.all_special_ids)
    targets=state.masked.nonzero().flatten()
    targets=targets[(targets>=left)&(targets<right)][:1]
    if not len(targets):
        return
    backbone=model.model.transformer
    depth=len(backbone.blocks)-1
    block=backbone.blocks[depth]
    logits,anchor=forward_hidden(model,current[None],(depth,))
    center=anchor[depth][0]
    protect=torch.zeros_like(state.editable)
    protect[targets]=True
    law=make_proposal(state,logits[0],protect,proposal_settings("future_lexical_cold"))
    if not law.active.any():
        return
    gen=rng(current.device,seed)
    sampled=law.draw(gen,count=cfg.get("candidates",4))
    _,sample_hidden=forward_hidden(model,sampled,(depth,))
    values=sample_hidden[depth].float()
    factors=(values-values.mean(0))/len(values)**.5
    ids=logits[0,targets].topk(2).indices
    head=model.get_output_embeddings().weight.detach()
    head_diff=(head[ids[:,0]]-head[ids[:,1]]).float()[:,None]
    with math_backend():
        grad=input_gradients(suffix_function(backbone,depth,targets,head_diff),center)[0].float()
    native=trace(model,current)
    embedding=model.get_input_embeddings().weight.detach()
    initial=embedding_moments(law,embedding)
    q=initial.lexical.square().sum(-2)
    c=initial.completion.square()
    diag={name:propagate(native,0,value[None],"p3",stop=depth)[0][0].clamp_min(0)
          for name,value in (("future_lexical",q),("future_completion",c),("total_covariance",q+c))}
    original=make_proposal(state,logits[0],protect,proposal_settings("corrected_original")).draw(gen,count=len(sampled))
    start=min(8,depth)
    _,original_hidden=forward_hidden(model,original,(start,))
    diag["probformer_diagonal"]=propagate(native,start,original_hidden[start].float().var(0,unbiased=False)[None],
                                         "p0",stop=depth)[0][0].clamp_min(0)
    try:
        base_embed=embedding[current]
        vectors=embedding[sampled].float()
        vectors=(vectors-vectors.mean(0))/len(vectors)**.5
        def capture(x):
            observed=[]
            handle=block.register_forward_pre_hook(lambda module,args:observed.append(args[0]))
            try:
                model(inputs_embeds=x[None],use_cache=False)
            finally:
                handle.remove()
            return observed[0][0]
        with math_backend():
            tangent=torch.stack([directional(capture,base_embed,v).float() for v in vectors])
    except (RuntimeError,NotImplementedError) as exc:
        tangent=None
        result["failures"].append({"method":"jvp_covariance","reason":type(exc).__name__,"message":str(exc)})
        if isinstance(exc,torch.OutOfMemoryError):
            torch.cuda.empty_cache()
    setup={"scope":"shared_offline_latent_reference","forward_rows":2+len(sampled)+len(original),
           "vjp_count":1,"jvp_count":0 if tangent is None else len(tangent)}
    result["runtime_profile"].append({"method":"latent_setup",**setup})
    methods=cfg.get("latent_methods",["temperature","isotropic","covariance","positive","negative"])
    for method in methods:
        if method=="jvp_covariance" and tangent is None:
            continue
        candidates=[]
        for j in range(cfg.get("candidates",4)):
            candidate_seed=stable_seed(seed,j)
            gen=rng(current.device,candidate_seed)
            rms=cfg.get("rms",.03)
            accounting=forward()
            if method=="temperature":
                delta=torch.zeros_like(center)
            elif method in diag:
                delta=matched_rms(torch.randn(center.shape,device=current.device,generator=gen)*diag[method].sqrt(),rms)
            else:
                used="covariance" if method=="jvp_covariance" else method
                delta=perturbations(center,tangent if method=="jvp_covariance" else factors,grad,rms,generator=gen)[used]
            handle=None
            if method!="temperature":
                def inject(module,args):
                    return (args[0]+delta.to(args[0]),*args[1:])
                handle=block.register_forward_pre_hook(inject)
            class FirstStep:
                device=model.device
                def __call__(self,*args,**kwargs):
                    nonlocal handle
                    try:
                        return model(*args,**kwargs)
                    finally:
                        if handle is not None:
                            handle.remove()
                            handle=None
            accounting.model=FirstStep()
            try:
                generated=generate(accounting,current,schedule,mask,start=step,seed=candidate_seed,
                                   temperature=.5 if method=="temperature" else 0.)
            finally:
                if handle is not None:
                    handle.remove()
            actual=(center+delta.to(center)).float()-center.float()
            row=record(f"latent_{method}",generated,candidate=j,temperature=.5 if method=="temperature" else 0.,
                       perturbation_rms=actual.square().mean().sqrt().item())
            measuring=forward()
            row["future_support"]=masked_support(generated.tokens,targets,mask,measuring)
            row["selection_forward_rows"]=measuring.rows
            row["selection_seconds"]=measuring.probe_seconds
            candidates.append(row)
        result["diversification_results"].append({"method":method,"boundary":depth,"shared_cost":setup,**diversity(candidates)})
