"""Protected future readouts using shared candidate forwards."""

from dataclasses import replace

import torch

from probllada.p4.probes import ProbeConfig, lexical_support, native_rollout, proposal
from probllada.p4.readouts import Readouts
from probllada.p4.generation import BudgetExceeded


ALPHAS = (0., .25, .5, .75, 1., 1.5, 2.)
BETAS = (0., .1, .25, .5, 1.)
SHUFFLE_SEEDS = (113, 191, 271)


class FutureBelief(Readouts):
    def result(self):
        result=super().result()
        p, margin, _, _ = torch.cat(self.summary,dim=1)
        result.update({"confidence":self.anchor_probability, "support_mean":p.mean(0),
                       "support_variance":p.var(0,unbiased=False),
                       "support_lower_quantile":torch.quantile(p,.10,dim=0),
                       "fixed_margin_mean":margin.mean(0),
                       "restricted_pairwise_flip":margin.lt(0).float().mean(0)})
        return result


def conditioned_shuffle(value,confidence,seed):
    """Within one state and one fixed confidence bin. Singleton bins stay unchanged."""
    mask=torch.floor(confidence.clamp(0,1)*10).clamp_max(9).long()
    gen=torch.Generator(device=value.device).manual_seed(seed)
    out=value.clone()
    for key in mask.unique():
        loc=(mask==key).nonzero().flatten()
        out[loc]=value[loc[torch.randperm(len(loc),device=value.device,generator=gen)]]
    return out


def ablations(result):
    p=result["confidence"]
    gain=result["future_support_gain"]
    spread=result["support_variance"].sqrt()
    base=1-p
    values={"confidence":base,"negative_mean_shift":-gain,"variance_only":spread,
            "future_anchor_risk":base-gain,"lower_support_quantile":1-result["support_lower_quantile"],
            "future_entropy":result["future_predictive_entropy"],"future_mi":result["future_mi"],
            "negative_fixed_margin_mean":-result["fixed_margin_mean"],
            "fixed_margin_variance":result["fixed_margin_variance"],
            "adaptation_value":result["adaptation_value"],"information_value":result["information_value"]}
    values.update({f"mean_alpha_{a:g}":base-a*gain for a in ALPHAS})
    values.update({f"mean_variance_beta_{b:g}":base-gain+b*spread for b in BETAS if b})
    values["mean_variance_alpha_0.5_beta_0.25"]=base-.5*gain+.25*spread
    values["confidence_variance_only"]=base+.25*spread
    values["constant_variance"]=base-gain+.25*spread.mean()
    for seed in SHUFFLE_SEEDS:
        values[f"shuffled_mean_{seed}"]=base-conditioned_shuffle(gain,p,seed)
        values[f"shuffled_variance_{seed}"]=base-gain+.25*conditioned_shuffle(spread,p,seed)
    return values


def make_proposal(state,logits,protected,config,*,deterministic=None,progress=0.):
    if deterministic is None:
        return proposal(state,logits,protected,config,progress=progress)
    if deterministic not in {"confidence","margin"}:
        raise ValueError("Expected deterministic confidence or margin lookahead")
    plan=proposal(state,logits,protected,replace(config,strength="fixed_count",selection="uniform",
                    lexical="greedy",candidate_count=1),progress=progress)
    active_logits=logits[plan.active].float()
    if deterministic=="confidence":
        values=active_logits.softmax(-1).amax(-1)
    else:
        values=-active_logits.topk(2).values.diff().flatten()
    rates=torch.zeros_like(plan.rates)
    if plan.count:
        picked=values.argsort(descending=True,stable=True)[:plan.count]
        rates[picked]=1
    return replace(plan,rates=rates,rule="deterministic_top")


def protected_probe(state,logits,positions,config,forward,*,generator,anchors=None,deterministic=None,
                    adaptive=False,progress=0.,cache=None,block=None):
    protected=torch.zeros_like(state.editable)
    protected[positions]=True
    plan=make_proposal(state,logits,protected,config,deterministic=deterministic,progress=progress)
    if not plan.active.any():
        return None, {"reason":"no_eligible_context","candidate_count":0}
    key=(state.tokens.tolist(), state.editable.tolist(), state.forbidden, protected.tolist(),
         repr(config), deterministic, adaptive, progress, generator.initial_seed(),
         None if anchors is None else anchors.tolist(),block)
    if cache is not None and (saved:=cache.get(key)) is not None:
        result, info=saved
        if not forward.reuse_probe(info["measured_probe_cost"]):
            return None,{"reason":"matched_standalone_probe_budget","candidate_count":0}
        return {k:logits.new_tensor(v,dtype=torch.float32) for k,v in result.items()},{**info,"cache_hit":True}
    before=(forward.probe_rows,forward.probe_calls,forward.probe_seconds)
    readout=FutureBelief(logits[positions],anchors)
    config_k=1 if deterministic else config.candidate_count
    if config.horizon>1:
        if not forward.can_probe(config_k*config.horizon):
            return None,{"reason":"proposal_budget","candidate_count":0}
        try:
            candidates=native_rollout(plan,logits,lambda x:forward(x,kind="candidate"),generator)
        except BudgetExceeded:
            return None,{"reason":"proposal_budget","candidate_count":0}
    else:
        first=min(config_k,2) if adaptive else config_k
        candidates=plan.draw(generator,count=first)
    examined=[]
    while True:
        if not forward.can_probe(len(candidates)):
            break
        if not candidates[:,protected].eq(state.mask_id).all() or (
            config.family=="future_completion" and not candidates[:,~state.masked].eq(state.tokens[~state.masked]).all()):
            raise RuntimeError("Protected target exposed in P5 proposal")
        try:
            output=forward(candidates,kind="candidate")
        except BudgetExceeded:
            break
        readout.update(output[:,positions])
        examined.append(candidates)
        result=readout.result()
        if (not adaptive or config.horizon>1 or readout.n>=config_k
            or not (result["support_variance"].sqrt().gt(.01)|result["variation_ratio"].gt(0)).any()):
            break
        candidates=plan.draw(generator,count=min(readout.n,config_k-readout.n))
    if not examined:
        return None,{"reason":"proposal_budget","candidate_count":0}
    selected=torch.cat(examined)
    result=readout.result()
    info={"candidate_count":readout.n, "candidate_groups":1, "cache_hit":False,
          "target_protected":True,"protected_positions":positions.tolist(),
          "eligible_positions":int(plan.active.sum()),"block":block,
          "proposal_rule":plan.rule, "actual_completion_mean":
          (selected.ne(state.mask_id)&state.masked).sum(-1).float().mean().item(),
          "changed_positions_mean":selected.ne(state.tokens).sum(-1).float().mean().item()}
    info["measured_probe_cost"]=[a-b for a,b in zip((forward.probe_rows,forward.probe_calls,forward.probe_seconds),before,strict=True)]
    if block is not None:
        info["later_block_completions"]=int((selected[:,block[1]:].ne(state.mask_id)
                                             &state.masked[block[1]:]).sum())
    if cache is not None:
        cache.put(key,({k:v.tolist() for k,v in result.items()},info))
    return result,info


def matched_remask_factorial(state,logits,targets,*,strength,count,generator):
    """Four modern cells share the same lexical support and same full-shaped random draws."""
    if not 0<=strength<=1 or count<1 or (targets&~state.masked).any():
        raise ValueError("Invalid factorial inputs")
    ids,_=lexical_support(logits,state.forbidden,"greedy",1.,1)
    greedy=ids.flatten()
    base=torch.where(state.masked,greedy,state.tokens)
    shared=torch.rand((count,len(base)),device=base.device,generator=generator)<strength
    result={}
    for replacement in (False,True):
        for protection in (False,True):
            current=torch.where(state.visible&replacement,greedy,base).expand(count,-1).clone()
            current.masked_fill_(shared&state.editable,state.mask_id)
            if protection:
                current[:,targets]=state.mask_id
            result[replacement,protection]=current
    return result
