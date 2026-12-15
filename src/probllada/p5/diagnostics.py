"""Matched numerical and precision diagnostics on future real-model runs."""

import time
from dataclasses import replace

import torch

from probllada.p4.generation import BudgetExceeded
from probllada.p2fix.data import stable_seed, state as recovery_state
from probllada.p2fix.probes import entropy_of
from probllada.p4.probes import ProbeConfig, layout, rng

from .controller import ProfiledForward
from .decision_moments import apply_margin_vjp, fixed_margins, gaussian_flip, joint_gaussian, margin_vjp, scalar_draw
from .future_belief import ablations, make_proposal, matched_remask_factorial, protected_probe
from .precision_reference import (_safe_fidelity, matched_fidelity, math_backend, precision_sweep,
                                  residual_components, suffix_function)

PROPOSALS={
    "future_confidence_weighted":{"selection":"confidence","completion_rate":.25},
    "future_lexical_cold":{"lexical":"top_k","top_k":8,"temperature":.5,"completion_rate":.25},
    "future_native_stochastic":{"selection":"confidence","lexical":"top_k","top_k":8,"horizon":4,"completion_rate":.5},
    "future_local":{"locality":"local","window":8,"completion_rate":.25},
    "future_fixed_count":{"strength":"fixed_count","completion_rate":.25},
    "future_random":{"completion_rate":.25},
    "future_top4":{"lexical":"top_k","top_k":4,"completion_rate":.25},
    "future_top16":{"lexical":"top_k","top_k":16,"completion_rate":.25},
    "future_top32":{"lexical":"top_k","top_k":32,"completion_rate":.25},
    "future_full_reference":{"lexical":"categorical","completion_rate":.25},
    "corrected_original":{"family":"original_corrected"},
}


def proposal_settings(name,k=4):
    return ProbeConfig(candidate_count=k,group_count=1,**PROPOSALS[name])


def recovery(job,question,model,tokenizer,*,with_kinds=False):
    ratio=(.25,.5,.75)[job.get("state_index",1)]
    raw=recovery_state(tokenizer,model,{**job,"row":question,"task":"solution","ratio":ratio})
    prefix=torch.tensor([name=="prompt" for name in raw.kinds],device=raw.tokens.device)
    state=layout(raw.tokens,model.config.mask_token_id,editable=raw.editable,prompt=prefix,
                 special_ids=tokenizer.all_special_ids)
    return (state,raw.reference,raw.kinds) if with_kinds else (state,raw.reference)


def belief_screen(job, question, model, tokenizer, cfg, deadline, cache):
    state,reference=recovery(job,question,model,tokenizer)
    positions=state.masked.nonzero().flatten()[:cfg.get("targets",4)]
    targets=torch.zeros_like(state.editable)
    targets[positions]=True
    baseline=ProfiledForward(model,batch=cfg["batch"],deadline=deadline)
    logits=baseline(state.tokens[None])[0]
    p=logits[positions].float().softmax(-1)
    confidence,top=p.max(-1)
    strength=cfg.get("factorial_strength",.25)
    seed=stable_seed(cfg["seed"],job["sample_id"])
    rows,counts,controls,timing=[],[],[],[{"method":"anchor",**baseline.record()}]
    proposals=cfg.get("screen", ["future_random"])
    k_grid=cfg.get("stochastic_k",[4]) if job["diagnostic_index"]<cfg.get("k_sweep_states",1) else [4]
    methods=[(name,k,None) for name in proposals for k in (k_grid if name=="future_random" else [4])]
    methods.extend((("future_fixed_count",1,"confidence"),("future_fixed_count",1,"margin"),
                    ("future_fixed_count",1,None)))
    for name,k,kind in methods:
        method=(f"{name}-{k}" if kind is None else f"deterministic_{kind}")
        f=ProfiledForward(model,batch=cfg["batch"],deadline=deadline,budget=cfg["budget"])
        result,info=protected_probe(state,logits,positions,proposal_settings(name,k),f,
                generator=rng(logits.device,seed),deterministic=kind,cache=cache)
        f.cache_hits+=bool(info.get("cache_hit"))
        counts.append({"method":method,"k_requested":k,"deterministic":kind,**info,**f.record()})
        timing.append({"method":method,**f.record()})
        if result is None:
            continue
        baseline_scores={"margin":-logits[positions].float().topk(2).values.diff().neg().flatten(),
                         "entropy":entropy_of(p)}
        for score,values in {**ablations(result),**baseline_scores}.items():
            for i,pos in enumerate(positions):
                entry={"method":method,"readout":score,"score":float(values[i]),"position":int(pos),
                       "confidence":float(confidence[i]),"is_error":bool(top[i]!=reference[pos])}
                rows.append(entry)
                if score.startswith(("shuffled","constant")) or score in {"margin","entropy"}:
                    controls.append(entry)
    f=ProfiledForward(model,batch=cfg["batch"],deadline=deadline,budget=cfg["budget"])
    for (replace,protect),draws in matched_remask_factorial(state,logits,targets,strength=strength,
                                    count=cfg.get("factorial_k",4),generator=rng(logits.device,seed)).items():
        if not f.can_probe(len(draws)):
            break
        out=f(draws,kind="candidate")[:,positions].float()
        current=state.tokens[state.visible]
        visible=draws[:,state.visible]
        rows.extend({"method":f"factorial_visible_{replace}_protect_{protect}","readout":"future_anchor_risk",
                    "position":int(pos),"score":float(1-out[:,i].softmax(-1)[:,top[i]].mean()),
                    "confidence":float(confidence[i]),"is_error":bool(top[i]!=reference[pos])}
                    for i,pos in enumerate(positions))
        controls.append({"method":"factorial","visible_replacement":replace,"target_protection":protect,
                         "nonmask_visible_changes":int(((visible!=current)&visible.ne(state.mask_id)).sum()),
                         "exposed_targets":int(draws[:,targets].ne(state.mask_id).sum()),"strength":strength})
    timing.append({"method":"factorial_shared","scope":"offline_four_cell_comparison",**f.record()})
    return {"token_metrics":rows,"mean_variance_ablation":rows,"deterministic_lookahead":counts,
            "negative_controls":controls,"runtime_profile":timing}


def decision_screen(job, question, model, tokenizer, cfg, deadline):
    state,_=recovery(job,question,model,tokenizer)
    device=state.tokens.device
    seed=stable_seed(cfg["seed"]+job.get("reference_replicate",0),job["sample_id"])
    stage=job.get("task","all")
    if stage not in {"analytical_vjp","matched_discrete_mc","boundary_fidelity","precision_reference","residual_diagnostics"}:
        stage="all"
    positions=state.masked.nonzero().flatten()[:cfg.get("decision_targets",1)]
    protect=torch.zeros_like(state.editable)
    protect[positions]=True
    f=ProfiledForward(model,batch=cfg["batch"],deadline=deadline,budget=cfg["budget"])
    result={name:[] for name in ("decision_moments","analytical_vjp_results","fixed_count_directional",
            "scalar_distribution_results","precision_audit","boundary_sweep","matched_mc_fidelity",
            "residual_covariance","runtime_profile","failures","negative_controls","gradient_reuse")}
    native_logits=f(state.tokens[None])[0]
    with math_backend(False):
        backbone=model.model.transformer
        total=len(backbone.blocks)
        depths=tuple(d for d in cfg.get("boundaries",[total-1]) if 0<=d<total)
        if "boundary" in job:
            depth=job["boundary"]
            if depth>=total:
                raise ValueError(f"Boundary {depth} is outside the fixed model")
            depths=(depth,)
        if stage in {"analytical_vjp","matched_discrete_mc"}:
            depths=()
        captured_logits,anchor_hidden=f.capture(state.tokens[None],depths)
        logits=captured_logits[0]
        if not (state.masked&~protect).any():
            raise ValueError("No masked contexts for protected decision diagnostics")
        embedding=model.get_input_embeddings().weight.detach()
        cfg_laws=list(cfg.get("directional_laws",["future_fixed_count"]))
        pool=cfg.get("lexical_reference_widths",[])
        if pool:
            cfg_laws.append(pool[job["diagnostic_index"]%len(pool)])
        if stage in {"boundary_fidelity","precision_reference","residual_diagnostics"}:
            cfg_laws=cfg_laws[:1]
        size=job.get("competitor_count",cfg.get("competitors",[2])[job["diagnostic_index"]%len(cfg.get("competitors",[2]))])
        required_vjp=(size-1)*len(positions)
        if not required_vjp or not f.can_probe(1,vjp=required_vjp):
            raise BudgetExceeded(f"Decision VJP requires {required_vjp} backwards and one model row")
        before=f.record()
        with f.derivatives(vjp=required_vjp,rows=1):
            projection=margin_vjp(model,state,logits,positions,size=size,forward=f)
        projected,_,a,b=projection
        native=fixed_margins(native_logits,positions,a,b).flatten().float()
        with f.derivatives(rows=1):
            embed_logits=f.embeddings({"inputs_embeds":embedding[state.tokens][None],"use_cache":False},backs=0)[0]
        embedded=fixed_margins(embed_logits,positions,a,b).flatten().float()
        anchor_comparisons={"native_math_anchor_abs":float((native-projected.float()).abs().max()),
                            "embedding_math_anchor_abs":float((embedded-projected.float()).abs().max())}
        tolerance=float(cfg.get("anchor_tolerance",.15))
        anchor_comparisons["anchor_consistent"]=all(x<=tolerance for x in anchor_comparisons.values())
        projection_cost={key:f.record()[key]-before[key] for key in
                   ("forward_rows","candidate_rows","vjp_count","vjp_wall_seconds","cuda_event_seconds","host_process_cpu_seconds")}
        if not anchor_comparisons["anchor_consistent"]:
            raise ValueError(f"Fixed-margin adapter/backend mismatch {anchor_comparisons}")
        for name in cfg_laws:
            local=state
            if name=="future_full_reference":
                limited=protect.clone()
                limited[(state.masked&~protect).nonzero().flatten()[:2]]=True
                local=replace(state,editable=state.editable&limited)
            k=job.get("reference_k",cfg.get("diagnostic_k",4))
            law=make_proposal(local,logits,protect,proposal_settings(name,k))
            reused=name!=cfg_laws[0]
            f.gradient_reuses+=int(reused)
            dm,grad,d,a,b=apply_margin_vjp(model,local,law,projection)
            distance=dm.details()
            distance.update({"method":name,"target_positions":positions.tolist(),"anchors":a.tolist(),
                             "competitors":b.tolist(),"competitor_count":size,"inclusion_law":law.rule,
                             "gradient_reused":reused,"required_vjp":required_vjp,**anchor_comparisons,
                             "standalone_projection_cost":projection_cost,
                             **{key:0 if reused else value for key,value in projection_cost.items()}})
            if law.rule=="uniform_without_replacement":
                audit=law.draw(rng(device,seed),count=2)
                distance["law_draw_validated"]=bool((audit[:,law.active].ne(state.mask_id).sum(-1)==law.count).all()
                    and audit[:,protect].eq(state.mask_id).all())
            result["decision_moments"].append(distance)
            result["analytical_vjp_results"].append(distance)
            result["gradient_reuse"].append({"method":name,"reused":reused,
                "source_law":cfg_laws[0],"avoided_vjp_count":required_vjp if reused else 0,
                "anchors":a.tolist(),"competitors":b.tolist(),"targets":positions.tolist(),"backend":"math_sdpa"})
            if law.rule=="uniform_without_replacement":
                result["fixed_count_directional"].append({**distance,"n":len(law.rates),"k":law.count})
            if law.config.lexical=="top_k":
                subset_logits=logits[law.active].float().clone()
                subset_logits[:,[j for j in state.forbidden if 0<=j<subset_logits.shape[-1]]]=-torch.inf
                scaled=subset_logits/law.config.temperature
                mass=(scaled.gather(1,law.ids).logsumexp(-1)-scaled.logsumexp(-1)).exp()
                distance["retained_lexical_mass_mean"]=float(mass.mean())
                distance["lexical_normalization"]="temperature-scaled restricted support renormalization"
            if stage=="analytical_vjp":
                continue
            if not f.can_probe(k):
                raise BudgetExceeded(f"Decision reference for {name} requires {k} candidate rows")
            discrete=law.draw(rng(device,seed))
            active_depths=depths if name==cfg_laws[0] else ()
            logits_draw,hidden=f.capture(discrete,active_depths,kind="candidate")
            nonlinear=fixed_margins(logits_draw,positions,a,b).float().flatten(1)
            ref_flip=nonlinear.lt(0).float().mean(0)
            empirical_var=nonlinear.var(0,unbiased=False)
            est=gaussian_flip(dm.mean,dm.variance)
            q=law.rates
            count=law.count if law.rule=="uniform_without_replacement" else None
            # Match per-position input covariance trace, retaining scalar contribution units.
            base_embedding=embedding[state.tokens[law.active]].float()
            chunks=list(zip(law.ids.split(256,dim=-1),law.probs.split(256,dim=-1),strict=True))
            lex_mean=sum(((embedding[ids].float()-base_embedding[:,None,:])*p[...,None]).sum(1) for ids,p in chunks)
            trace_pos=sum((p*(embedding[ids].float()-base_embedding[:,None,:]-lex_mean[:,None,:]).square().sum(-1)).sum(1)
                          for ids,p in chunks)*q
            trace_pos+=q*(1-q)*lex_mean.square().sum(-1)
            isotropic=(grad[:,law.active].float().square().mean(-1)*trace_pos).sum(-1)
            comparison={"original_margin":dm.anchor.lt(0).float(),"future_mean_only":dm.mean.lt(0).float(),
                        "variance_only":gaussian_flip(dm.anchor,dm.variance),"joint":est,
                        "isotropic":gaussian_flip(dm.mean,isotropic),
                        "shuffled_variance":gaussian_flip(dm.mean,dm.variance[torch.randperm(len(dm.variance),generator=rng(device,seed),device=device)]),
                        "nonlinear_mc":ref_flip}
            for ablation,pred in comparison.items():
                result["negative_controls"].append({"method":name,"control":ablation,
                    "mean_pairwise_flip":float(pred.mean()),"mean_noise_defined_flip":float(ref_flip.mean()),
                    "brier_against_empirical_pairwise_flip":float((pred-ref_flip).square().mean())})
            for draws in cfg.get("scalar_k",[128,512,2048]) if stage in {"all","matched_discrete_mc"} else ():
                scalar=scalar_draw(dm.anchor,d,law.probs,q,k=count,count=draws,generator=rng(device,seed))
                gaussian=joint_gaussian(dm,draws,generator=rng(device,seed+1))
                restricted=nonlinear.reshape(len(nonlinear),len(positions),-1).lt(0).any(-1)
                original_top=logits[positions].argmax(-1)
                result["scalar_distribution_results"].append({
                    "method":name,"scalar_samples":draws,"reference_k":len(nonlinear),"reference_seed":seed,
                    "reference_law":law.rule,"reference_kind":"population_mc" if k>=16 else "matched_small_sample",
                    "mean_mc_standard_error":(nonlinear.std(0,unbiased=True)/len(nonlinear)**.5).tolist(),
                    "variance_split_half_gap":(nonlinear[::2].var(0,unbiased=False)
                                               -nonlinear[1::2].var(0,unbiased=False)).abs().tolist(),
                    "scalar_mean_mae":float((dm.mean-scalar.mean(0)).abs().mean()),
                    "scalar_variance_error":_safe_fidelity(dm.variance,scalar.var(0,unbiased=False)),
                    "margin_mean_mae":float((dm.mean-nonlinear.mean(0)).abs().mean()),
                    "scalar_pairwise_flip":scalar.lt(0).float().mean(0).tolist(),
                    "gaussian_pairwise_flip":est.tolist(),"nonlinear_pairwise_flip":ref_flip.tolist(),
                    "max_pairwise_risk":est.reshape(len(positions),-1).amax(-1).tolist(),
                    "union_bound_risk":est.reshape(len(positions),-1).sum(-1).clamp_max(1).tolist(),
                    "joint_scalar_restricted_flip":scalar.reshape(draws,len(positions),-1).lt(0).any(-1).float().mean(0).tolist(),
                    "joint_gaussian_restricted_flip":gaussian.reshape(draws,len(positions),-1).lt(0).any(-1).float().mean(0).tolist(),
                    "nonlinear_restricted_flip":restricted.float().mean(0).tolist(),
                    "nonlinear_unrestricted_flip":logits_draw[:,positions].argmax(-1).ne(original_top).float().mean(0).tolist(),
                    **_safe_fidelity(dm.variance,empirical_var)})
                if count is not None:
                    approx=scalar_draw(dm.anchor,d,law.probs,q,count=draws,generator=rng(device,seed+2))
                    result["scalar_distribution_results"][-1]["independent_approx_pairwise_flip"]=approx.lt(0).float().mean(0).tolist()
            if name != cfg_laws[0]:
                continue
            if not depths:
                continue
            head=model.get_output_embeddings().weight.detach()
            head_delta=(head[a][:,None]-head[b]).float()
            if getattr(model.model.config,"scale_logits",False):
                head_delta*=model.model.config.d_model**-.5
            for depth in depths:
                started=time.perf_counter()
                try:
                    f.check_deadline()
                    center=anchor_hidden[depth][0]
                    variance_input=hidden[depth].float().var(0,unbiased=False)
                    fn=suffix_function(backbone,depth,positions,head_delta)
                    native=f.partial(lambda:fn(center))
                    expected=fixed_margins(logits,positions,a,b).flatten().float()
                    match=float((native-expected).abs().max())
                    if match>float(cfg.get("anchor_tolerance",.15)):
                        raise ValueError(f"Suffix anchor mismatch {match}")
                    for branch_center in ("anchor","candidate_mean") if stage in {"all","boundary_fidelity"} else ():
                        stat=matched_fidelity(fn,center,hidden[depth],center=branch_center,
                                               randomized=4 if branch_center=="anchor" else 0,check=f.check_deadline,profile=f)
                        diag=_safe_fidelity(torch.tensor(stat["diagonal_variance"]),
                                            torch.tensor(stat["actual_variance"]))
                        entry={"boundary":depth,"center":branch_center,"method":name,"anchor_match_abs":match,
                               "wall_seconds":time.perf_counter()-started,"backend":"math_sdpa","diagonal":diag,**stat}
                        result["boundary_sweep"].append(entry)
                        result["matched_mc_fidelity"].append(entry)
                    if stage in {"all","precision_reference"} and depth>=total-cfg.get("fp32_max_suffix",0):
                        noise=torch.randn(hidden[depth].shape,device=device,generator=rng(device,seed))*variance_input.sqrt()
                        scales=cfg.get("scales",[.01,.03,.1])
                        modes=[("bf16",None,False),("fp32",torch.float32,False),("tf32",torch.float32,True)]
                        if stage=="precision_reference":
                            modes.append(("fp32_bf16_input",torch.float32,False))
                        for mode,dtype,tf32 in modes:
                            if job.get("precision_mode",mode)!=mode:
                                continue
                            if dtype is None:
                                fn_copy,ref=fn,center
                            else:
                                fn_copy=suffix_function(backbone,depth,positions,head_delta,dtype=dtype)
                                ref=center.float()
                            with math_backend(tf32):
                                for row in precision_sweep(fn_copy,ref,noise,scales,check=f.check_deadline,profile=f,
                                        input_round_dtype=torch.bfloat16 if mode=="fp32_bf16_input" else None):
                                    result["precision_audit"].append({"boundary":depth,"tf32":tf32,"backend":"math_sdpa",
                                          "precision_mode":mode,
                                          "weights":"stored BF16 values, converted where declared",**row})
                            del fn_copy
                    if stage in {"all","residual_diagnostics"} and cfg.get("residual",True):
                        noise=hidden[depth].float()-hidden[depth].float().mean(0)
                        result["residual_covariance"].extend({"boundary":depth,**r}
                            for r in residual_components(backbone.blocks[depth],center,noise,profile=f))
                except (RuntimeError,ValueError,TimeoutError) as exc:
                    if stage!="all":
                        raise
                    result["failures"].append({"boundary":depth,"method":"suffix","reason":type(exc).__name__,"message":str(exc)})
                    if isinstance(exc,torch.OutOfMemoryError):
                        torch.cuda.empty_cache()
                    if isinstance(exc,TimeoutError):
                        break
        if stage=="all" and cfg.get("weighted_reference") and job["diagnostic_index"]<2 and f.can_probe(cfg.get("diagnostic_k",4)):
            try:
                depth=total-1
                weighted=make_proposal(state,logits,protect,proposal_settings("future_confidence_weighted",cfg.get("diagnostic_k",4)))
                samples=weighted.draw(rng(device,seed+53))
                _,sample_hidden=f.capture(samples,(depth,),kind="candidate")
                if depth not in anchor_hidden:
                    _,near=f.capture(state.tokens[None],(depth,))
                else:
                    near=anchor_hidden
                ids=logits[positions].topk(2).indices
                weight=model.get_output_embeddings().weight.detach()
                delta=(weight[ids[:,0]]-weight[ids[:,1]]).float()[:,None]
                if getattr(model.model.config,"scale_logits",False):
                    delta*=model.model.config.d_model**-.5
                fn=suffix_function(backbone,depth,positions,delta)
                stats=matched_fidelity(fn,near[depth][0],sample_hidden[depth],check=f.check_deadline,profile=f)
                result["matched_mc_fidelity"].append({"method":"weighted_empirical_factors","boundary":depth,
                                                          "center":"anchor",**stats})
            except (RuntimeError,ValueError,TimeoutError) as exc:
                result["failures"].append({"method":"weighted_empirical_factors","reason":type(exc).__name__,"message":str(exc)})
                if isinstance(exc,torch.OutOfMemoryError):
                    torch.cuda.empty_cache()
        result["runtime_profile"].append({"method":"directional","scope":"analytical_and_MC",**f.record()})
    return result
