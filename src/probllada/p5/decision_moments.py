"""Directional laws for protected future embedding completion."""

import itertools
import math
from dataclasses import dataclass

import torch

from probllada.p4.covariance import input_gradients

from .precision_reference import math_backend


class AnchorMarginMismatch(ValueError):
    def __init__(self, difference):
        super().__init__(f"Input VJP fixed margin differs from its anchor forward (max abs {difference:.6g})")
        self.difference=difference if math.isfinite(difference) else None


@dataclass
class DecisionMoments:
    anchor: torch.Tensor
    shift: torch.Tensor
    lexical: torch.Tensor
    completion: torch.Tensor
    contributions: torch.Tensor
    mean_contributions: torch.Tensor
    lexical_position_variance: torch.Tensor
    independent_position_variance: torch.Tensor

    @property
    def mean(self):
        return self.anchor + self.shift

    @property
    def covariance(self):
        return self.lexical + self.completion

    @property
    def variance(self):
        return self.covariance.diagonal().clamp_min(0)

    def details(self):
        return {"anchor_margin":self.anchor.tolist(),"mean_shift":self.shift.tolist(),"mean_margin":self.mean.tolist(),
                "variance":self.variance.tolist(),"joint_covariance":self.covariance.tolist(),
                "lexical_variance":self.lexical.diagonal().tolist(),
                "completion_variance":self.completion.diagonal().tolist(),
                "per_context_mean":self.mean_contributions.tolist(),
                "per_context_sensitivity":self.contributions.abs().tolist(),
                "per_context_lexical":self.lexical_position_variance.tolist(),
                "per_context_independent_completion":self.independent_position_variance.tolist(),
                "gaussian_flip": gaussian_flip(self.mean,self.variance).tolist()}


def _law(anchor, d, p, q, k):
    if d.ndim != 3 or p.shape != d.shape[:2] or anchor.shape != (d.shape[-1],):
        raise ValueError("Expected directional coordinates [position, lexical outcome, margin]")
    dtype = torch.float64 if any(x.dtype==torch.float64 for x in (anchor,d,p)) else torch.float32
    anchor,d,p = [x.to(dtype=dtype) for x in (anchor,d,p)]
    n = len(d)
    if k is not None:
        if type(k) is not int or not 0 <= k <= n:
            raise ValueError("Fixed count must be an integer in [0,n]")
        q = d.new_full((n,), k/n if n else 0.)
    else:
        q = torch.as_tensor(q, dtype=dtype, device=d.device).expand(n)
    if not all(x.isfinite().all() for x in (anchor,d,p,q)) or (q<0).any() or (q>1).any():
        raise ValueError("Nonfinite coordinates or invalid inclusion probabilities")
    if d.shape[1]<1 or (p<0).any() or not torch.allclose(p.sum(1),torch.ones_like(q),atol=1e-6):
        raise ValueError("Expected normalized lexical probabilities")
    return anchor,d,p,q


def moments(anchor,d,p,q=0.,*,k=None):
    anchor,d,p,q = _law(anchor,d,p,q,k)
    lexical_mean = (d * p.unsqueeze(-1)).sum(1)
    residual = d - lexical_mean[:,None,:]
    lexical = torch.einsum("n,nw,nwi,nwj->ij",q,p,residual,residual)
    local_var = (q[:,None,None] * p[:,:,None] * residual.square()).sum(1)
    if k is None:
        completion = torch.einsum("n,ni,nj->ij",q*(1-q),lexical_mean,lexical_mean)
    elif len(q)>1:
        centered = lexical_mean - lexical_mean.mean(0)
        completion = centered.T @ centered * (len(q)*q[0]*(1-q[0])/(len(q)-1))
    else:
        completion = torch.zeros_like(lexical)
    return DecisionMoments(anchor,(q[:,None]*lexical_mean).sum(0),lexical,completion,lexical_mean,
                           q[:,None]*lexical_mean, local_var, q[:,None]*(1-q[:,None])*lexical_mean.square())


def gaussian_flip(mean,variance):
    if (variance<0).any():
        raise ValueError("Negative directional variance")
    spread = torch.where(variance>0,variance.sqrt(),torch.ones_like(variance))
    return torch.where(variance>0,torch.special.ndtr(-mean/spread),mean.lt(0).to(mean.dtype))


def scalar_draw(anchor,d,p,q=0.,*,k=None,count=512,generator):
    anchor,d,p,q = _law(anchor,d,p,q,k)
    if count < 1:
        raise ValueError("A positive scalar sample count is required")
    n=len(d)
    if not n or k==0:
        return anchor.expand(count,-1)
    if k is None:
        on = torch.rand((count,n),device=d.device,dtype=d.dtype,generator=generator)<q
    elif k==n:
        on=torch.ones((count,n),dtype=torch.bool,device=d.device)
    else:
        indices=torch.rand((count,n),device=d.device,dtype=d.dtype,generator=generator).topk(k).indices
        on=torch.zeros((count,n),dtype=torch.bool,device=d.device).scatter_(1,indices,True)
    choices=torch.multinomial(p,count,replacement=True,generator=generator).T
    contribution=d[torch.arange(n,device=d.device),choices]
    return anchor+(contribution*on[...,None]).sum(1)


def exact_distribution(anchor,d,p,q=0.,*,k=None,limit=100_000):
    anchor,d,p,q=_law(anchor,d,p,q,k)
    n,w,_=d.shape
    bound=(w+1)**n if k is None else math.comb(n,k)*w**k
    if bound>limit:
        raise ValueError("Exact enumeration is limited to tiny supports")
    values,probs=[],[]
    if k is None:
        for pattern in itertools.product(range(-1,w),repeat=n):
            v=anchor.clone()
            weight=1.
            for i,j in enumerate(pattern):
                if j<0:
                    weight*=float(1-q[i])
                else:
                    weight*=float(q[i]*p[i,j])
                    v+=d[i,j]
            if weight:
                values.append(v)
                probs.append(weight)
    else:
        for positions in itertools.combinations(range(n),k):
            for words in itertools.product(range(w),repeat=k):
                v=anchor.clone()
                weight=1./math.comb(n,k)
                for i,j in zip(positions,words,strict=True):
                    v+=d[i,j]
                    weight*=float(p[i,j])
                if weight:
                    values.append(v)
                    probs.append(weight)
    return torch.stack(values),d.new_tensor(probs)


def joint_gaussian(distribution,count,*,generator):
    covariance=distribution.covariance
    eig,rotation=torch.linalg.eigh(covariance)
    scale=covariance.abs().amax().clamp_min(torch.finfo(covariance.dtype).tiny)
    if (eig < -32*torch.finfo(covariance.dtype).eps*scale).any():
        raise ValueError("Joint directional covariance is not positive semidefinite")
    eps=torch.randn((count,len(eig)),generator=generator,dtype=eig.dtype,device=eig.device)
    return distribution.mean+(eps*eig.clamp_min(0).sqrt())@rotation.T


def empirical_projection(anchor, gradient, inputs, actual_anchor):
    x=inputs.to(dtype=gradient.dtype)
    centered=x-x.mean(0)
    factor=torch.einsum("knd,mnd->km",centered,gradient)/math.sqrt(len(x))
    shift=torch.einsum("nd,mnd->m",x.mean(0)-actual_anchor,gradient)
    return anchor+shift,factor.T@factor


def lexical_directions(gradient, embedding, active, support, base):
    """Compute relative logit-margin effects directly, without a token covariance matrix."""
    g=gradient[:,active]
    dtype=torch.float64 if g.dtype==torch.float64 else torch.float32
    if support.shape[-1]>128:
        if len(support)>2:
            raise ValueError("Full-vocabulary reference is limited to two context positions")
        origin=torch.einsum("mnd,nd->nm",g.to(dtype),embedding[base[active]].to(dtype))
        return torch.cat([torch.einsum("mnd,nwd->nwm",g.to(dtype),embedding[ids].to(dtype))-origin[:,None]
                          for ids in support.split(256,dim=-1)],dim=1)
    deltas=embedding[support].to(dtype)-embedding[base[active]].to(dtype)[:,None,:]
    return torch.einsum("mnd,nwd->nwm",g.to(dtype),deltas)


def competitors(logits, positions, size, anchors=None):
    if size not in {2,4,8} or logits.shape[-1]<size:
        raise ValueError("Top competitor set must use 2, 4 or 8 available vocabulary entries")
    selected=logits[positions]
    a=selected.argmax(-1) if anchors is None else anchors
    rivals=selected.clone().scatter_(-1,a[:,None],-torch.inf).topk(size-1).indices
    return a,rivals


def fixed_margins(logits,positions,anchors,rivals):
    selected=logits[...,positions,:]
    base=selected.gather(-1,anchors.expand(*selected.shape[:-1]).unsqueeze(-1))
    others=selected.gather(-1,rivals.expand(*selected.shape[:-1],rivals.shape[-1]))
    return base-others


def margin_vjp(model, state, logits, positions, *, size=2, anchors=None, forward=None, **model_kwargs):
    """At most one additional primal model call. There are no candidate transformer calls."""
    embedding=model.get_input_embeddings().weight.detach()
    current=embedding[state.tokens].detach()
    # Indices participate in autograd gathers and must not be inference tensors.
    with torch.inference_mode(False):
        positions=positions.clone()
        a,b=competitors(logits,positions,size,anchors)
        a,b=a.clone(),b.clone()
    actual=[]
    def fixed(x):
        extra={"inputs_embeds":x[None],"use_cache":False,**model_kwargs}
        output=(forward.embeddings(extra, backs=a.numel()*(size-1)) if forward is not None
                else model(**extra).logits)
        value=fixed_margins(output[0],positions,a,b).flatten()
        actual.append(value.detach())
        return value
    gradient=input_gradients(fixed,current,parameters=model.parameters())
    anchor=fixed_margins(logits,positions,a,b).flatten()
    if not torch.allclose(actual[0].float(),anchor.float(),atol=.15,rtol=.01):
        raise AnchorMarginMismatch(float((actual[0].float()-anchor.float()).abs().amax()))
    return anchor,gradient,a,b


def apply_margin_vjp(model,state,plan,projection):
    if plan.rule not in {"independent_bernoulli","uniform_without_replacement","deterministic_top"}:
        raise ValueError("Use matched empirical factors for this proposal law")
    anchor,gradient,a,b=projection
    embedding=model.get_input_embeddings().weight.detach()
    # Only active inputs may be modified for protected completion.
    d=lexical_directions(gradient,embedding,plan.active,plan.ids,state.tokens)
    fixed_count=plan.count if plan.rule=="uniform_without_replacement" else None
    result=moments(anchor,d,plan.probs,plan.rates,k=fixed_count)
    return result,gradient,d,a,b


def input_vjp(model, state, logits, positions, plan, *, size=2, anchors=None, forward=None, **model_kwargs):
    projection=margin_vjp(model,state,logits,positions,size=size,anchors=anchors,forward=forward,**model_kwargs)
    return apply_margin_vjp(model,state,plan,projection)


def profiled_vjp(forward,state,logits,positions,plan,*,anchors=None):
    if not plan.active.any() or not forward.can_probe(1,vjp=len(positions)):
        return None,{"reason":"no_context_or_derivative_budget"}
    try:
        with math_backend(),forward.derivatives(vjp=len(positions),rows=1):
            result,*_=input_vjp(forward.model,state,logits,positions,plan,anchors=anchors,forward=forward)
    except AnchorMarginMismatch as exc:
        return None,{"reason":"anchor_margin_mismatch","max_absolute_margin_difference":exc.difference}
    return result,{}
