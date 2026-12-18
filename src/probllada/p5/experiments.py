"""Real-model generation workers, kept separate from historical scoring."""

import time

import torch

from probllada.llada import official_generate, prompt_ids
from probllada.p2fix.data import stable_seed
from probllada.p4.covariance import directional, input_gradients
from probllada.p4.generation import Schedule, generate, initial_tokens, select
from probllada.p4.probes import layout, rng

from .answer_extraction import score
from .answer_v2 import VERSION, protocols, reference as gsm8k_reference
from .controller import ProfiledForward, policy
from .decision_moments import gaussian_flip, profiled_vjp
from .diagnostics import proposal_settings
from .future_belief import make_proposal, protected_probe
from .interventions import (candidate_signature, choose, committed_scores, confidence_score, diversity,
                            latent_direction, match_swaps, remask_positions, swap_branches, tensor_hash)
from .precision_reference import math_backend, suffix_function
from .protocol import prompt
from .validation import controller_class


def output_record(result,question,tokenizer,model,schedule):
    ids=result.tokens[schedule.prompt_length:].tolist()
    stop={model.config.eos_token_id,tokenizer.convert_tokens_to_ids("<|eot_id|>")}
    first_eos=next((i for i,word in enumerate(ids) if word in stop),None)
    text=tokenizer.decode(ids[:first_eos],skip_special_tokens=True)
    outputs,conflicts=protocols(text,truncated=first_eos is None)
    label=gsm8k_reference(question["answer"])
    reference=label["canonical_reference"]
    if not label["reference_valid"]:
        raise ValueError("Pinned GSM8K reference lacks a valid final marker")
    parsed=outputs["E3"]
    lines=text.rstrip().splitlines()
    return {"text":text,"generated_ids":ids,"reference_answer":reference,"answer":parsed.answer,**label,
            "earlier_answer_conflict":conflicts["E3"],"answer_source_span":parsed.source_span,
            "answer_rule":parsed.extraction_rule,
            "correct":score(parsed,reference),"parse_status":parsed.status,"format_compliant":
            bool(lines and lines[-1].strip().startswith("#### ") and parsed.answer is not None),
            "legacy_correct":score(outputs["E4"],reference),"extractor":VERSION,
            "first_eos":first_eos,"actual_length":len(ids) if first_eos is None else first_eos,
            "truncated":first_eos is None,"mask_residual":ids.count(model.config.mask_token_id),
            "confidence":confidence_score(result),"wall_seconds":result.wall_seconds,
            "deployment_wall_seconds":result.wall_seconds+result.accounting["cache_reused_wall_seconds"],
            **result.accounting}


def masked_support(tokens,positions,mask,forward):
    probe=tokens.clone()
    probe[positions]=mask
    logits=forward(probe[None],kind="probe")[0,positions].float()
    return float(logits.softmax(-1).gather(-1,tokens[positions,None]).mean())


def matched_confidence_replay(make_forward,tokens,schedule,mask,seed,baseline,candidate):
    """Replay the fixed-K controller's candidate forward at its original step."""
    rows_by_step={step["step"]:sum(event.get("candidate_count",0) for event in step["probe"])
                  for step in candidate.trace}
    expected=candidate.accounting
    if (not expected["probe_rows"] or sum(rows_by_step.values())!=expected["probe_rows"]
            or expected["cache_reused_rows"]):
        raise RuntimeError("Matched replay requires measured uncached candidate rows")
    def placebo(x,logits,eligible,scores,confidence,margin,step,count,forward):
        if rows:=rows_by_step.get(step,0):
            for _ in forward.stream(x.expand(rows,-1),kind="candidate"):
                pass
        return scores,[]
    replay=generate(make_forward(),tokens,schedule,mask,seed=seed,policy=placebo)
    if (not torch.equal(replay.tokens,baseline.tokens)
            or any(replay.accounting[key]!=expected[key] for key in ("probe_rows","extra_calls","forward_rows"))):
        raise RuntimeError("Matched replay changed confidence tokens or the candidate forward budget")
    return replay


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

    matched=job["profile"]=="generation_matched"
    if matched and schedule.steps==64:
        record("margin",generate(forward(),tokens,schedule,mask,seed=seed,strategy="margin"))
        return result
    if job.get("task")=="intervention_fixed_action":
        baseline=generate(forward(),tokens,schedule,mask,seed=seed,strategy="margin")
        record("margin",baseline)
        result["intervention_fixed_action_results"]=fixed_action_interventions(
            job,cfg,tokenizer,schedule,mask,baseline,seed,forward,record)
        return result
    baseline=generate(forward(),tokens,schedule,mask,seed=seed)
    primary=record("confidence",baseline)
    task=job.get("task","generation")
    if job["profile"]=="smoke" and task=="generation":
        with torch.no_grad():
            checked=official_generate()(model,prefix[None],steps=schedule.steps,gen_length=schedule.length,
                                        block_length=schedule.block,temperature=0.,cfg_scale=0.,mask_id=mask)
        if not torch.equal(checked[0],baseline.tokens):
            raise RuntimeError("P5 official generation equivalence failed")
        zero=policy({"mode":"mean","alpha":0.},mask,len(prefix),eos_ids,proposal_settings("future_random"),seed)
        null=generate(forward(),tokens,schedule,mask,seed=seed,policy=zero)
        if not torch.equal(null.tokens,baseline.tokens) or null.accounting["probe_rows"]:
            raise RuntimeError("P5 controller zero-coefficient equivalence failed")
        result["controller_results"].append({"method":"smoke_hard_gates","official_equivalent":True,"zero_equivalent":True,
            "prompt_immutable":torch.equal(baseline.tokens[:len(prefix)],prefix),
            "no_residual_masks":primary["mask_residual"]==0,"finite":bool(torch.isfinite(torch.tensor(primary["confidence"])))})
    if task=="generation":
        for name in cfg.get("baselines",[]):
            record(name,generate(forward(),tokens,schedule,mask,seed=seed,strategy=name))
        if cfg.get("longer_baseline") and schedule.steps*2<=schedule.length:
            more=Schedule(schedule.prompt_length,schedule.length,schedule.steps*2,schedule.block)
            record("confidence_more_steps",generate(forward(),tokens,more,mask,seed=seed),schedule_used=more)
        replay_rows=None
        matched_candidate=None
        for spec in cfg.get("controllers",[]) if schedule.steps!=128 or schedule.length!=256 else ():
            name=spec["name"]
            required=controller_class(spec)
            if (job["profile"]!="smoke" or spec["mode"]=="risk") and not cfg.get(
                    "eligibility",{}).get(required,{}).get("eligible",False):
                result["failures"].append({"method":name,"state":"skipped_gate","required":required})
                continue
            ctrl=policy(spec,mask,len(prefix),eos_ids,proposal_settings(spec["proposal"],spec.get("k",4)),seed,
                        cache=None if matched else cache,schedule=schedule)
            try:
                generated=generate(forward(),tokens,schedule,mask,seed=seed,policy=ctrl,
                                   strategy=spec.get("base","confidence"))
            except (RuntimeError, ValueError, TimeoutError) as exc:
                result["failures"].append({"method":name,"reason":type(exc).__name__,"message":str(exc),
                                           "state":"skipped_budget" if isinstance(exc,TimeoutError) else "failed"})
                if isinstance(exc,torch.OutOfMemoryError):
                    torch.cuda.empty_cache()
                if isinstance(exc,TimeoutError):
                    break
                continue
            record(name,generated)
            if matched and name=="mean_var_b":
                matched_candidate=generated
            events=[ev for step in generated.trace for ev in step["probe"] if ev.get("triggered")]
            mismatches=[r["max_absolute_margin_difference"] for r in events if r.get("reason")=="anchor_margin_mismatch"]
            result["controller_results"].append({"method":name,"triggers":len(events),
                "reorders":sum(r.get("reordered",False) for r in events),
                "no_op":sum(not r.get("reordered",False) for r in events),
                "candidate_groups":sum(r.get("candidate_groups",0) for r in events),
                "candidates":sum(r.get("candidate_count",0) for r in events),
                "anchor_margin_mismatches":len(mismatches),
                "max_absolute_margin_difference":max((v for v in mismatches if v is not None),default=None),
                "probe_validated":any(r.get("candidate_count",0) for r in events) and
                    all(r.get("target_protected") and r.get("status")!="nonfinite"
                        for r in events if r.get("candidate_count",0)),
                "variance_controls_active":sum(r.get("variance_control_nontrivial",False) for r in events),
                **generated.accounting})
            if replay_rows is None:
                replay_rows=generated.accounting["probe_rows"]
        if matched:
            if matched_candidate is None or len(result["controller_results"])!=2:
                raise RuntimeError("Both matched generation controllers must complete")
            replay=matched_confidence_replay(forward,tokens,schedule,mask,seed,baseline,matched_candidate)
            record("confidence_replay_placebo",replay,replay_target="mean_var_b")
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
    if task=="intervention":
        interventions(job,cfg,model,tokenizer,schedule,baseline,primary,seed,forward,record,result)
    if task=="intervention_paired":
        paired_interventions(job,cfg,model,tokenizer,schedule,baseline,primary,seed,forward,record,result)
    if task=="diversification":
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
            dm,diagnostic=profiled_vjp(shared,state,logits,near,law)
            if dm is not None:
                risk[near]=gaussian_flip(dm.mean,dm.variance) if by=="mean_shift_risk" else dm.contributions.abs().sum(0)
            else:
                result["failures"].append({"method":by,"state":"skipped_gate",**diagnostic})
                by="confidence_fallback"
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
            stats,diagnostic=profiled_vjp(shared,state,logits,target,law)
            positions=law.active.nonzero().flatten()
            ranks={
                "random":torch.rand(len(positions),device=p.device,generator=rng(p.device,seed)),
                "local":-(positions-target).abs(),
            }
            if stats is not None:
                ranks["directional_sensitivity"]=stats.contributions[:,0].abs()
                ranks["independent_variance_contribution"]=stats.independent_position_variance[:,0]
            else:
                result["failures"].append({"method":"context_directional","state":"skipped_gate",**diagnostic})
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


def margin_nominations(margin,eligible,count,nomination):
    """Nominate one native commitment in each half of the gap-to-reserve ranking."""
    committed=select(margin,eligible,count)
    if len(committed)<2 or int(eligible.sum())<=count:
        raise ValueError("Margin strata require at least two native commitments and a replacement")
    # Both strata face the same highest-margin, currently uncommitted reserve.
    ordered=committed[margin[committed].argsort(stable=True)]
    for name,pool in zip(("low_gap","high_gap"),ordered.tensor_split(2),strict=True):
        allowed=torch.zeros_like(eligible)
        allowed[pool]=True
        yield name,nomination.masked_fill(~allowed,-torch.inf)


def fixed_action_interventions(job,cfg,tokenizer,schedule,mask,baseline,seed,forward,record):
    """Score identical, randomly nominated native commitments before branching."""
    rows=[]
    steps=cfg["fixed_action_steps"]
    stratified=cfg.get("margin_strata",False)
    if stratified:
        steps=[steps[job["diagnostic_index"]%len(steps)]]
    for step in steps:
        current=baseline.states[step]
        shared=forward()
        logits=shared(current[None],kind="probe")[0]
        margin=-logits.float().topk(2).values.diff().flatten()
        block=schedule.block_bounds(step)
        positions=torch.arange(len(current),device=current.device)
        state=layout(current,mask,editable=(positions>=block[0])&(positions<block[1]),
                     prompt=positions<schedule.prompt_length,special_ids=tokenizer.all_special_ids)
        nomination=torch.rand(current.shape,device=current.device,generator=rng(current.device,stable_seed(seed,step,721)))
        eligible=current.eq(mask)&(positions>=block[0])&(positions<block[1])
        choices=(margin_nominations(margin,eligible,schedule.counts()[step],nomination)
                 if stratified else (("uniform",nomination),))
        for stratum,weights in choices:
            swap=match_swaps(current,schedule,step,mask,margin,risk=weights,matching=margin,count=1)
            if swap is None:
                raise ValueError("Fixed action has no admissible replacement")
            target,replacement,_=swap
            probe_forward=forward() if stratified else shared
            belief,probe=protected_probe(state,logits,target,proposal_settings("future_confidence_weighted",4),
                                        probe_forward,generator=rng(current.device,stable_seed(seed,step,317)),block=block)
            if belief is None or probe["candidate_count"]!=4 or not probe["target_protected"]:
                raise ValueError("Fixed action requires four protected lookahead candidates")
            confidence=1-logits[target].float().softmax(-1).amax()
            risk={"confidence":float(confidence),"margin":-float(margin[target].item()),
                  "future_anchor_risk":float(belief["future_anchor_risk"].item())}
            if not torch.isfinite(torch.tensor(list(risk.values()))).all():
                raise ValueError("Fixed action risk scores must be finite")
            now,later,action=swap_branches(forward,current,schedule,step,mask,swap,
                                          delay=cfg["fixed_action_delay"],seed=seed,strategy="margin")
            if (not torch.equal(now.tokens,baseline.tokens) or action["actual_delay_shorter"]
                    or now.accounting["forward_rows"]!=later.accounting["forward_rows"]):
                raise RuntimeError("Fixed action failed native-commit, delay or forward-budget equivalence")
            before=record("commit_now",now,selector="fixed_action",intervention_step=step,stratum=stratum)
            after=record("defer",later,selector="fixed_action",intervention_step=step,stratum=stratum)
            rows.append({"step":step,"stratum":stratum,**action,"scores":risk,"probe":probe,
                         "margin_gap":float((margin[target]-margin[replacement]).item()),
                         "shared_cost":probe_forward.record(),
                         "state_anchor_cost":shared.record() if stratum=="low_gap" else None,
                         "baseline_correct":before["correct"],"method_correct":after["correct"],
                         "commit_parse_status":before["parse_status"],"defer_parse_status":after["parse_status"],
                         "commit_answer":before["answer"],"defer_answer":after["answer"],
                         "beneficial":not before["correct"] and after["correct"],
                         "harmful":before["correct"] and not after["correct"],
                         "output_token_changes":int(now.tokens.ne(later.tokens).sum()),
                         "commit_cost":now.accounting,"defer_cost":later.accounting})
    return rows


def paired_interventions(job,cfg,model,tokenizer,schedule,baseline,primary,seed,forward,record,result):
    mask=model.config.mask_token_id
    step=max(1,(schedule.steps//(schedule.length//schedule.block))//2)
    x=baseline.states[step]
    shared=forward()
    logits=shared(x[None],kind="probe")[0]
    confidence=logits.float().softmax(-1).amax(-1)
    margin=-logits.float().topk(2).values.diff().flatten()
    left,right=schedule.block_bounds(step)
    local,committed=remask_positions(x,mask,schedule.prompt_length,(left,right),special_ids=tokenizer.all_special_ids)
    eligible=local.masked.clone()
    eligible[:left]=False
    eligible[right:]=False
    count=schedule.counts()[step]
    targets=eligible.nonzero().flatten()
    near=targets[confidence[targets].argsort(descending=True)][:count]
    methods={"random":torch.rand(confidence.shape,device=x.device,generator=rng(x.device,seed)),
             "confidence":-confidence,"margin":-margin}
    probed=near[-min(8,len(near)):]
    common_pool=torch.zeros_like(eligible)
    common_pool[probed]=True
    methods={name:score.masked_fill(~common_pool,-torch.inf) for name,score in methods.items()}
    belief,info=protected_probe(local,logits,probed,proposal_settings("future_random"),shared,
                                generator=rng(x.device,seed),block=(left,right))
    if belief is not None:
        for readout in ("future_flip","future_anchor_risk","adaptation_value"):
            # Restrict the scored strategies to the same probed near-threshold commitments.
            values=torch.full_like(confidence,-1.)
            values[probed]=belief[readout]
            methods[readout]=values
    risk_eligible=cfg.get("eligibility",{}).get("fixed_count:future_fixed_count",{}).get("eligible")
    if risk_eligible and len(probed) and shared.can_probe(1,vjp=len(probed)):
        protect=torch.zeros_like(eligible)
        protect[probed]=True
        law=make_proposal(local,logits,protect,proposal_settings("future_fixed_count"))
        dm,diagnostic=profiled_vjp(shared,local,logits,probed,law)
        if dm is not None:
            risk=torch.full_like(confidence,-1.)
            risk[probed]=gaussian_flip(dm.mean,dm.variance)
            methods["directional_risk"]=risk
        else:
            result["failures"].append({"method":"directional_risk","state":"skipped_gate",**diagnostic})
    data=result.setdefault("intervention_paired_results",[])
    for method,risk in methods.items():
        swap=match_swaps(x,schedule,step,mask,confidence,risk=risk,matching=margin,count=2)
        if not swap:
            result["failures"].append({"method":method,"state":"skipped_infeasible","reason":"no matched swap"})
            continue
        first,second,meta=swap_branches(forward,x,schedule,step,mask,swap,delay=2,seed=seed)
        a=record("commit_now",first,selector=method)
        b=record("defer",second,selector=method)
        changed=int(first.tokens.ne(second.tokens).sum())
        comparable=a["answer"] is not None and b["answer"] is not None
        row={"method":method,"step":step,**meta,"output_token_changes":changed,
             "numerical_answer_changed":a["answer"]!=b["answer"] if comparable else None,
             "format_only_change":bool(changed and comparable and a["answer"]==b["answer"]
                                       and a["format_compliant"]!=b["format_compliant"]),
             "baseline_correct":a["correct"],"method_correct":b["correct"],
             "beneficial":not a["correct"] and b["correct"],"harmful":a["correct"] and not b["correct"],
             "utility":int(b["correct"])-int(a["correct"]),"selector_score":float(risk[swap[0]].mean()),
             "probe":info,"shared_cost":shared.record(),"commit_cost":first.accounting,"defer_cost":second.accounting}
        data.append(row)
        result["intervention_susceptibility"].append(row)
    if job["profile"]=="smoke" and len(committed):
        targets=committed[:1]
        alt=generate(forward(),x,schedule,mask,start=step,seed=seed,remask=targets)
        remasked=record("remask_smoke",alt)
        result["remasking_results"].append({"method":"one_token_smoke","positions":targets.tolist(),
            "old_ids":x[targets].tolist(),"new_ids":alt.tokens[targets].tolist(),"mask_residual":remasked["mask_residual"],
            "continuation_cost":alt.accounting})


def latent(job,cfg,model,tokenizer,schedule,baseline,seed,forward,record,result):
    mask=model.config.mask_token_id
    step=max(1,(schedule.steps//(schedule.length//schedule.block))//2)
    current=baseline.states[step]
    left,right=schedule.block_bounds(step)
    state=layout(current,mask,prompt=torch.arange(len(current),device=current.device)<schedule.prompt_length,
                 special_ids=tokenizer.all_special_ids)
    targets=state.masked.nonzero().flatten()
    targets=targets[(targets>=left)&(targets<right)][:1]
    if not len(targets):
        result["failures"].append({"method":"latent","state":"skipped_infeasible","reason":"no target in current block"})
        return
    backbone=model.model.transformer
    depth=len(backbone.blocks)-1
    block=backbone.blocks[depth]
    anchor_cost=forward()
    logits,anchor=anchor_cost.capture(current[None],(depth,))
    center=anchor[depth][0]
    protect=torch.zeros_like(state.editable)
    protect[targets]=True
    law=make_proposal(state,logits[0],protect,proposal_settings("future_lexical_cold"))
    if not law.active.any():
        result["failures"].append({"method":"latent","state":"skipped_infeasible","reason":"no covariance context"})
        return
    k=2 if job["profile"]=="smoke" else cfg.get("candidates",4)
    gen=rng(current.device,seed)
    sampled=law.draw(gen,count=k)
    factor_cost=forward()
    _,sample_hidden=factor_cost.capture(sampled,(depth,),kind="candidate")
    values=sample_hidden[depth].float()
    factors=(values-values.mean(0))/len(values)**.5
    ids=logits[0,targets].topk(4).indices
    head=model.get_output_embeddings().weight.detach()
    head_diff=(head[ids[:,0]][:,None]-head[ids[:,1:]]).float()
    if getattr(model.model.config,"scale_logits",False):
        head_diff*=model.model.config.d_model**-.5
    fn=suffix_function(backbone,depth,targets,head_diff)
    gradient_cost=forward()
    with math_backend():
        observed=gradient_cost.partial(lambda:fn(center))
        expected=logits[0,targets].gather(-1,ids[:,:1])-logits[0,targets].gather(-1,ids[:,1:])
        if not torch.allclose(observed.float(),expected.flatten().float(),atol=.15,rtol=.01):
            raise ValueError("Latent margin does not match native anchor")
        grad=gradient_cost.partial(lambda:input_gradients(fn,center),vjp=3).float()
    methods=cfg.get("latent_methods",[]) or ["isotropic","structured_directed"]
    if job["profile"]!="smoke":
        methods=["temperature","temperature_full","isotropic","gradient_directed","diagonal_directed","covariance",
                 "structured_directed","shuffled_directed","jvp_covariance","signed_radius","orthogonal_directed","multi_competitor"]
    if cfg.get("frozen_latent_methods"):
        methods=cfg["frozen_latent_methods"]
    tangent=None
    tangent_cost=forward()
    if "jvp_covariance" in methods:
        embedding=model.get_input_embeddings().weight.detach()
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
        try:
            with math_backend():
                tangent_rows=[]
                for v in vectors:
                    with tangent_cost.derivatives(jvp=1,rows=1):
                        tangent_rows.append(directional(capture,embedding[current],v).float())
                tangent=torch.stack(tangent_rows)
        except (RuntimeError,NotImplementedError) as exc:
            result["failures"].append({"method":"jvp_covariance","state":"completed_with_warnings",
                                       "reason":type(exc).__name__,"message":str(exc)})
            if isinstance(exc,torch.OutOfMemoryError):
                torch.cuda.empty_cache()
    anchor_hash=tensor_hash(current)
    all_signatures=result.setdefault("latent_candidate_signatures",[])
    duplicates=result.setdefault("latent_duplicate_audit",[])
    notes=result.setdefault("diversification_compute_matched",[])
    rms_grid=(.01,.03,.1)
    radius_mode=job["profile"]=="confirmation_diversification" or (
        job["profile"]!="smoke" and job["diagnostic_index"]%2==0)
    radius_offset=(job["diagnostic_index"]//2)%2
    for method in methods:
        if method=="jvp_covariance" and tangent is None:
            continue
        if (job["profile"]!="smoke" and method in {"structured_directed","signed_radius","orthogonal_directed","multi_competitor"}
            and not cfg.get("eligibility",{}).get("directional_latent",{}).get("eligible")):
            result["failures"].append({"method":method,"state":"skipped_gate","required":"directional_latent"})
            continue
        candidates=[]
        seen=set()
        perturbations_used=set()
        ordinary=method in {"temperature","temperature_full"}
        for j in range(k):
            seed_j=stable_seed(seed,j)
            radius=(rms_grid[(radius_offset+j//2)%len(rms_grid)]
                    if radius_mode or method=="signed_radius" else cfg.get("rms",.03))
            competitor=j%len(grad) if method=="multi_competitor" else 0
            delta=torch.zeros_like(center) if ordinary else latent_direction(
                method,tangent if method=="jvp_covariance" else factors,grad[competitor],j,radius,
                generator=rng(current.device,seed_j))
            actual=(center+delta.to(center)).float()-center.float()
            temperature=.5 if ordinary else 0.
            sig=candidate_signature(anchor_hash,depth,float(expected.flatten()[competitor]),int(ids[0,competitor+1]),
                                    actual,radius if j%2==0 else -radius,seed_j,temperature,seed_j)
            duplicate=sig["evaluation_key"] in seen
            all_signatures.append({"method":method,"candidate":j,**sig,"duplicate":duplicate,
                   "intended_rms":float(delta.float().square().mean().sqrt()),
                   "post_cast_rms":float(actual.square().mean().sqrt()),"vanished_fraction":float(actual.eq(0).float().mean()),
                   "relative_hidden_rms":float(actual.norm()/center.float().norm().clamp_min(1e-12))})
            if duplicate:
                continue
            seen.add(sig["evaluation_key"])
            perturbations_used.add(sig["direction_hash"])
            accounting=forward()
            handle=None
            if not ordinary:
                def inject(_module,args):
                    nonlocal handle
                    handle.remove()
                    handle=None
                    return (args[0]+delta.to(args[0]),*args[1:])
                handle=block.register_forward_pre_hook(inject)
            try:
                start=0 if method=="temperature_full" else step
                generated=generate(accounting,baseline.states[0] if start==0 else current,schedule,mask,
                                   start=start,seed=seed_j,temperature=temperature)
            finally:
                if handle is not None:
                    handle.remove()
            row=record(f"latent_{method}",generated,candidate=j,temperature=temperature,
                       perturbation_rms=float(actual.square().mean().sqrt()))
            if not ordinary:
                with math_backend():
                    margin=accounting.partial(lambda:fn((center+delta.to(center))))[competitor]
                all_signatures[-1]["post_cast_margin_change"]=float(margin-observed[competitor])
            measuring=forward()
            row["future_support"]=masked_support(generated.tokens,targets,mask,measuring)
            row["selection_forward_rows"]=measuring.rows
            row["selection_seconds"]=measuring.probe_seconds
            candidates.append(row)
        audit={"method":method,"requested_candidates":k,"evaluated_candidates":len(candidates),
               "distinct_perturbations":len(perturbations_used),"distinct_outputs":len({r["text"] for r in candidates}),
               "duplicate_rate":1-len(candidates)/k}
        duplicates.append(audit)
        if not candidates:
            continue
        setup=[] if ordinary else [anchor_cost.record()]
        if method in {"diagonal_directed","covariance","structured_directed","shuffled_directed",
                      "signed_radius","orthogonal_directed","multi_competitor","jvp_covariance"}:
            setup.append(factor_cost.record())
        if method not in {"temperature","temperature_full","isotropic","covariance","jvp_covariance"}:
            setup.append(gradient_cost.record())
        if method=="jvp_covariance":
            setup.append(tangent_cost.record())
        summary=diversity(candidates)
        token_pairs=[sum(x!=y for x,y in zip(a["generated_ids"],b["generated_ids"],strict=True))
                     for i,a in enumerate(candidates) for b in candidates[:i]]
        prefix_rows=0 if method=="temperature_full" else step
        prefix_wall=sum(r["step_wall_seconds"] for r in baseline.trace[:prefix_rows])
        costs={"deployment_forward_rows":prefix_rows+summary["sum_forward_rows"]+summary["selection_forward_rows"]
               +sum(s["forward_rows"] for s in setup),"shared_prefix_rows":prefix_rows,
               "deployment_wall_seconds":prefix_wall+summary["total_wall_seconds"]+summary["selection_seconds"]
               +sum(s["synchronized_forward_seconds"]+s["partial_suffix_wall_seconds"]
                    + (s["jvp_wall_seconds"] if s["native_forward_rows"] else 0) for s in setup),
               "gradient_calls":sum(s["vjp_count"] for s in setup),"jvp_calls":sum(s["jvp_count"] for s in setup)}
        report={**audit,"boundary":depth,"radius_mode":"sweep" if radius_mode or method=="signed_radius" else "matched_rms",
                "mean_pairwise_token_changes":sum(token_pairs)/len(token_pairs) if token_pairs else None,
                **summary,**costs}
        notes.append(report)
        result["diversification_results"].append(report)
    for label,measured in (("anchor",anchor_cost),("factors",factor_cost),("gradient",gradient_cost),("tangent",tangent_cost)):
        result["runtime_profile"].append({"method":f"latent_{label}","scope":"shared_offline_diagnostic",**measured.record()})
