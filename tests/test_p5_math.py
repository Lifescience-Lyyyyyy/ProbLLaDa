import pytest
import torch
from torch import nn

from probllada.p4.probes import ProbeConfig, layout, rng
from probllada.p5.decision_moments import (exact_distribution, fixed_margins, gaussian_flip, input_vjp,
                                          joint_gaussian, moments, scalar_draw)
from probllada.p5.future_belief import FutureBelief, ablations, make_proposal, matched_remask_factorial
from probllada.p5.interventions import covariance_direction, diversity, perturbations
from probllada.p5.precision_reference import matched_fidelity, precision_sweep, residual_components


@pytest.mark.parametrize("k",[None,0,1,2,3])
def test_directional_joint_moments_agree_with_tiny_enumeration(k):
    d=torch.tensor([[[-1.,3.],[1.,-3.]],[[2.,4.],[2.,5.]],[[3.,1.],[4.,6.]]],dtype=torch.float64)
    p=torch.tensor([[.5,.5],[.2,.8],[.9,.1]],dtype=d.dtype)
    anchor=torch.tensor([.25,-.2],dtype=d.dtype)
    q=torch.tensor([.2,.6,.7],dtype=d.dtype)
    est=moments(anchor,d,p,q,k=k)
    values,weights=exact_distribution(anchor,d,p,q,k=k)
    mean=(values*weights[:,None]).sum(0)
    delta=values-mean
    cov=delta.T@(delta*weights[:,None])
    torch.testing.assert_close(est.mean,mean)
    torch.testing.assert_close(est.covariance,cov)
    cols=scalar_draw(anchor,d,p,q,k=k,count=2048,generator=rng("cpu",14))
    torch.testing.assert_close(cols.mean(0),mean,atol=.17,rtol=0)
    assert joint_gaussian(est,4,generator=rng("cpu",8)).shape==(4,2)


def test_fixed_count_degeneracy_singular_projection_and_flip():
    empty=torch.empty((0,1,2),dtype=torch.float64)
    anchor=torch.tensor([-1.,0.],dtype=empty.dtype)
    est=moments(anchor,empty,empty[:,:,0],k=0)
    torch.testing.assert_close(est.mean,anchor)
    torch.testing.assert_close(gaussian_flip(est.mean,est.variance),torch.tensor([1.,0.],dtype=anchor.dtype))
    for n in (1,3):
        d=torch.ones((n,1,2),dtype=empty.dtype)
        fixed=moments(anchor,d,d[:,:,0],k=1)
        assert torch.count_nonzero(fixed.covariance)==0
        torch.testing.assert_close(joint_gaussian(fixed,2,generator=rng("cpu",2)),fixed.mean.expand(2,-1))
    lexical=torch.tensor([[[-1.,0.],[1.,0.]]],dtype=anchor.dtype)
    assert moments(anchor,lexical,torch.tensor([[.5,.5]],dtype=anchor.dtype),k=1).variance[0]==1


def test_belief_decomposition_k1_and_variance_ablation():
    logits=torch.tensor([[2.,1.,0.],[1.,1.,2.]],dtype=torch.float64)
    score=FutureBelief(logits)
    score.update(logits[None])
    one=score.result()
    assert one["support_variance"].eq(0).all()
    assert one["adaptation_value"].eq(0).all()
    score.update((logits.flip(-1)+.5)[None])
    result=score.result()
    controls=ablations(result)
    torch.testing.assert_close(controls["confidence"]-result["future_support_gain"],result["future_anchor_risk"])
    torch.testing.assert_close(controls["mean_alpha_0"],controls["confidence"])
    assert result["future_mi"].ge(0).all() and result["information_value"].ge(0).all()


class Toy(nn.Module):
    device=torch.device("cpu")
    def __init__(self):
        super().__init__()
        self.embed=nn.Embedding(6,3,dtype=torch.float64)
        weights=torch.arange(18,dtype=torch.float64).reshape(6,3)/11
        with torch.no_grad():
            self.embed.weight.copy_(weights)
        self.requires_grad_(False)

    def get_input_embeddings(self):
        return self.embed

    def forward(self,tokens=None,*,inputs_embeds=None,**kwargs):
        from types import SimpleNamespace
        h=self.embed(tokens) if inputs_embeds is None else inputs_embeds
        logits=(h+h.sum(-2,keepdim=True)/2) @ self.embed.weight.T
        return SimpleNamespace(logits=logits)


def test_sample_free_vjp_joint_contraction_and_fixed_anchors():
    model=Toy()
    tokens=torch.tensor([1,0,0,0,2])
    mask=torch.arange(len(tokens)).eq(1)
    state=layout(tokens,0,prompt=torch.arange(len(tokens)).eq(0),special_ids=(0,5))
    logits=model(tokens[None]).logits[0]
    law=make_proposal(state,logits,mask,ProbeConfig(strength="fixed_count",affected_count=1,lexical="top_k",top_k=2))
    positions=mask.nonzero().flatten()
    anchor=torch.tensor([2])
    with torch.inference_mode():
        estimate,gradient,d,ids,rivals=input_vjp(model,state,logits,positions,law,size=4,anchors=anchor)
    assert torch.equal(ids,anchor)
    options,weight=exact_distribution(estimate.anchor,d,law.probs,k=1)
    torch.testing.assert_close(estimate.mean,(options*weight[:,None]).sum(0))
    inputs=model.get_input_embeddings()(tokens)
    def fun(x):
        return fixed_margins(model(inputs_embeds=x[None]).logits[0],positions,ids,rivals).reshape(-1)
    exact=torch.func.jacrev(fun)(inputs)
    torch.testing.assert_close(gradient,exact)
    assert all(v.grad is None for v in model.parameters())


def test_deterministic_margin_and_matched_factorial():
    model=Toy()
    tokens=torch.tensor([1,0,0,0,2,5])
    state=layout(tokens,0,prompt=torch.arange(len(tokens)).eq(0),special_ids=(0,5))
    logits=model(tokens[None]).logits[0]
    targets=torch.arange(len(tokens)).eq(1)
    plan=make_proposal(state,logits,targets,ProbeConfig(completion_rate=.5),deterministic="margin")
    draws=plan.draw(rng("cpu",3))
    assert len(draws)==1 and draws[0,1]==0 and (draws[0].ne(tokens)).sum()==1
    cells=matched_remask_factorial(state,logits,targets,strength=0,count=4,generator=rng("cpu",42))
    assert len(cells)==4
    for (replacement,protection),x in cells.items():
        assert torch.equal(x[:,0],tokens[0].expand(4)) and x[:,5].eq(5).all()
        assert bool(x[:,1].eq(0).all())==protection
        assert bool(x[:,4].ne(2).all())==replacement


def test_precision_casts_and_equal_directional_draws():
    x=torch.ones((2,2),dtype=torch.float64)
    noise=torch.tensor([[[1.,-1.],[2.,0.]],[[-1.,1.],[-2.,0.]],[[2.,1.],[1.,1.]]],dtype=x.dtype)
    fun=lambda a:torch.stack((a.sum(),(a[0]-a[1]).sum()))
    diagnostic=matched_fidelity(fun,x,x+noise*.01,center="candidate_mean")
    assert diagnostic["jvp_vjp_max_abs"]<=1e-12
    assert diagnostic["jvp"]["relative_l2"]<1e-5
    scales=list(precision_sweep(fun,x,noise,(.001,.03,.1)))
    assert all(row["jvp_vjp_max_abs"]<=1e-12 for row in scales)
    rounded=list(precision_sweep(fun,x.bfloat16(),noise,(.001,.1)))
    assert rounded[0]["vanished_fraction"]>rounded[1]["vanished_fraction"]
    assert rounded[0]["actual_cast_input_variance"]<rounded[0]["intended_input_variance"]


def test_covariance_aligned_noise_and_selection_never_reads_labels():
    factors=torch.tensor([[[1.,0.],[0.,0.]],[[0.,2.],[0.,0.]]],dtype=torch.float64)
    gradient=torch.tensor([[3.,4.],[0.,0.]],dtype=factors.dtype)
    flat=factors.flatten(1)
    cov=flat.T@flat
    g=gradient.flatten()
    direction=covariance_direction(factors,gradient,2.)
    torch.testing.assert_close(direction.flatten(),2*cov@g/torch.sqrt(g@cov@g))
    assert covariance_direction(factors,torch.zeros_like(gradient),1.).eq(0).all()
    branches=perturbations(gradient,factors,gradient,.2,generator=rng("cpu",12))
    for v in branches.values():
        torch.testing.assert_close(v.square().mean().sqrt(),torch.tensor(.2,dtype=v.dtype))
    rows=[{"text":"Answer: 2","confidence":.9,"future_support":.9,"correct":False,"answer":"2",
           "perturbation_rms":0.,"forward_rows":1,"wall_seconds":1.} for _ in range(4)]
    rows[-1].update(text="Answer: 3",correct=True,answer="3")
    got=diversity(rows)
    assert got["pass_at_1"]==.25 and got["pass_at_4"]==1 and not got["majority_selected_correct"]
