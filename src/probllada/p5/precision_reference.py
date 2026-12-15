"""Short copied suffix reference and per-boundary matched directional fidelity."""

import contextlib
import copy
import math
from fractions import Fraction

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from probllada.p4.covariance import directional, input_gradients, residual_diagnostics, residual_hutchinson
from probllada.p2fix.propagation import fidelity


SCALES=(.001,.003,.01,.03,.1,.3)
BOUNDARIES=(31,30,28,24,16,8,0)


@contextlib.contextmanager
def math_backend(tf32=False):
    previous=(torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32=tf32
    torch.backends.cudnn.allow_tf32=tf32
    try:
        with sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32=previous


def suffix_function(backbone, boundary, positions, head_difference, *, attention_bias=None, dtype=None):
    """Future GPU adapter. FP32 copies only the selected final blocks, norm and selected head rows."""
    blocks=list(backbone.blocks[boundary:])
    norm=backbone.ln_f
    if dtype is not None:
        blocks,norm=copy.deepcopy((blocks,norm))
        for module in [*blocks,norm]:
            module.to(dtype=dtype).eval().requires_grad_(False)
        head_difference=head_difference.to(dtype)
        if attention_bias is not None and attention_bias.is_floating_point():
            attention_bias=attention_bias.to(dtype)

    def apply(x):
        y=x[None]
        for block in blocks:
            y=block(y,attention_bias=attention_bias,use_cache=False)[0]
        selected=norm(y)[0,positions]
        return (selected[:,None,:].to(head_difference)*head_difference).sum(-1).flatten()

    return apply


def _safe_fidelity(a,b):
    a,b=a.float().reshape(1,-1),b.float().reshape(1,-1)
    if b.abs().amax()<=1e-12:
        return {"relative_l2":None,"relative_l2_defined":False,
                "absolute_l2":float((a-b).norm()),"scale_ratio":None,
                "coordinate_pearson":None,"coordinate_spearman":None}
    return {**fidelity(a,b),"relative_l2_defined":True,"absolute_l2":float((a-b).norm())}


def matched_fidelity(function,anchor,actual_inputs,*,center="anchor",randomized=0,check=None,profile=None):
    if len(actual_inputs)<2:
        raise ValueError("Need at least two candidates for matched fidelity")
    work_dtype=torch.float64 if anchor.dtype==torch.float64 else torch.float32
    x=actual_inputs.to(work_dtype)
    xbar=x.mean(0)
    at=anchor if center=="anchor" else xbar.to(anchor)
    factors=(x-xbar)/math.sqrt(len(x))
    # Both contractions intentionally consume the same cast factors.
    actual=vjp_factors=factors.to(at)
    def checked(call,x,*,jvp=0,vjp=0):
        if check is not None:
            check()
        value=call(x) if profile is None else profile.partial(lambda:call(x),jvp=jvp,vjp=vjp)
        return value.to(work_dtype)
    primal=torch.stack([checked(function,s) for s in actual_inputs])
    expected=primal.var(0,unbiased=False)
    jv=torch.stack([checked(lambda x:directional(function,at,x),f,jvp=1) for f in actual])
    grads=checked(lambda x:input_gradients(function,x),at,vjp=primal.shape[-1])
    vv=torch.einsum("mnd,knd->km",grads,vjp_factors.to(work_dtype))
    shift=checked(lambda x:directional(function,anchor,x),(xbar-anchor.to(work_dtype)).to(anchor),jvp=1)
    predicted=checked(function,anchor)+shift
    rounded=primal.to(torch.bfloat16).to(work_dtype)
    result={"jvp":_safe_fidelity(jv.square().sum(0),expected),
            "vjp":_safe_fidelity(vv.square().sum(0),expected),
            "jvp_vjp_max_abs":float((jv-vv).abs().amax()),
            "jvp_vjp_allclose":bool(torch.allclose(jv,vv,atol=1e-4,rtol=1e-3)),
            "jvp_vjp_atol":1e-4,"jvp_vjp_rtol":1e-3,
            "jvp_vjp_scale":float(vv.abs().amax()),
            "mean_margin_mae":float((predicted-primal.mean(0)).abs().mean()),
            "actual_variance":expected.tolist(),"jvp_variance":jv.square().sum(0).tolist(),
            "bf16_margin_rounding_mae":float((rounded-primal).abs().mean()),
            "rounded_margin_variance":rounded.var(0,unbiased=False).tolist(),
            "vjp_variance":vv.square().sum(0).tolist(),
            "diagonal_variance":torch.einsum("mnd,nd->m",grads.square(),factors.to(at).to(work_dtype).square().sum(0)).tolist(),
            "pairwise_flip":primal.lt(0).float().mean(0).tolist(),
            "input_central_variance_trace":float(factors.square().sum()),
            "input_anchor_relative_second_moment_trace":float((x-anchor.to(work_dtype)).square().mean(0).sum()),
            "nonlinear_rows":len(x),"jvp_calls":len(x)+1,"vjp_calls":len(grads)}
    if randomized:
        rng=torch.Generator(device=at.device).manual_seed(147)
        signs=torch.randint(2,(randomized,len(factors)),generator=rng,device=at.device).to(work_dtype)*2-1
        vec=(signs@factors.flatten(1)).reshape(randomized,*anchor.shape).to(at)
        jv_random=torch.stack([checked(lambda x:directional(function,at,x),v,jvp=1) for v in vec])
        result["randomized_jvp"]=_safe_fidelity(jv_random.square().mean(0),expected)
        result["jvp_calls"]+=randomized
    return result


def precision_sweep(function,anchor,noise,scales=SCALES,*,high_precision_anchor=None,check=None,profile=None,
                    input_round_dtype=None):
    base=anchor if high_precision_anchor is None else high_precision_anchor
    before=base.to(torch.float64 if base.dtype==torch.float64 else torch.float32)
    for scale in scales:
        intended=noise*scale
        values=(before+intended).to(input_round_dtype or anchor.dtype).to(anchor.dtype)
        residual=values.to(before)-before
        observed=matched_fidelity(function,anchor,values,check=check,profile=profile)
        yield {"scale":scale,"dtype":str(anchor.dtype),"intended_input_variance":float(intended.var(0,unbiased=False).mean()),
               "actual_cast_input_variance":float(residual.var(0,unbiased=False).mean()),
               "vanished_fraction":float(residual.eq(0).float().mean()),
               "output_variation_rms":math.sqrt(sum(observed["actual_variance"])/len(observed["actual_variance"])),
               **observed}


def residual_components(block, x, noise, *, attention_bias=None,profile=None):
    """Compare residuals on matched inputs and their actual pre-MLP activations."""
    def branch(y):
        return block(y[None], attention_bias=attention_bias,use_cache=False)[0][0]-y

    def audit(name, function, anchor, directions):
        def measured(task,*,calls,jvp=0):
            return task() if profile is None else profile.partial(task,calls=calls,jvp=jvp)
        n=len(directions)
        single,cross,joint=measured(lambda:residual_diagnostics(function,anchor,directions),calls=n,jvp=n)
        simulated=measured(lambda:torch.stack([function((anchor+v).to(anchor)).float() for v in directions]),calls=n)
        delta=simulated-simulated.mean(0)
        centered=directions.float()-directions.float().mean(0)
        empirical=(2*centered*delta).mean(0)
        jacdiag, hutch=measured(lambda:residual_hutchinson(function,anchor,centered.var(0,unbiased=False),2,
                                      torch.Generator(device=anchor.device).manual_seed(53)),calls=4,jvp=4)
        return {"component":name,"independent_mean":float(single.mean()),"joint_mean":float(joint.mean()),
                "cross_norm":float(cross.norm()),"negative_fraction":float(cross.lt(0).float().mean()),
                "empirical_cross_norm":float(empirical.norm()),
                "empirical_negative_fraction":float(empirical.lt(0).float().mean()),
                "hutchinson_mean":float(hutch.mean()),"hutchinson_diag_mean":float(jacdiag.mean())}

    rows=[audit("whole_block",branch,x,noise)]
    if hasattr(block,"ff_norm") and all(hasattr(block,j) for j in ("up_proj","ff_proj","act","ff_out")):
        def pre_mlp(y):
            observed=[]
            hook=block.ff_norm.register_forward_pre_hook(lambda module,args:observed.append(args[0]))
            try:
                block(y[None],attention_bias=attention_bias,use_cache=False)
            finally:
                hook.remove()
            return observed[0][0]

        def mlp(y):
            norm=block.ff_norm(y)
            return block.dropout(block.ff_out(block.act(block.ff_proj(norm))*block.up_proj(norm)))

        rows.append(audit("attention",lambda y:pre_mlp(y)-y,x,noise))
        account=(lambda fn:fn()) if profile is None else profile.partial
        centered=account(lambda:pre_mlp(x))
        delta=torch.stack([account(lambda:pre_mlp((x+v).to(x))).float()-centered.float() for v in noise])
        rows.append(audit("mlp",mlp,centered,delta))
    return rows
