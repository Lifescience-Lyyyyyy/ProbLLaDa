"""Measured forward and derivative budgets and raw-score commitment control."""

import contextlib
import math
import time
from dataclasses import replace

import torch

from probllada.p2fix.data import stable_seed
from probllada.p4.generation import BudgetExceeded, Forward, rank_fusion, select
from probllada.p4.probes import layout, rng

from .decision_moments import gaussian_flip, profiled_vjp
from .future_belief import conditioned_shuffle, make_proposal, protected_probe


class ProfiledForward(Forward):
    def __init__(self, model, *, batch=4, deadline=None, budget=None):
        super().__init__(model,batch=batch,deadline=deadline)
        self.budget=budget or {}
        self.probe_calls=self.device_seconds=self.cpu_seconds=self.vjp_seconds=self.jvp_seconds=0
        self.cache_hits=0
        self.partial_calls=self.gradient_reuses=0
        self.partial_seconds=0.
        self.cached_rows=self.cached_calls=0
        self.cached_seconds=0.
        self.device=torch.device(model.device)
        if self.device.type=="cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)

    def can_probe(self, rows, *, vjp=0, jvp=0, calls=None):
        return (self.probe_rows+self.cached_rows+rows<=self.budget.get("extra_forward_rows",math.inf)
                and self.probe_calls+self.cached_calls+(math.ceil(rows/self.batch) if calls is None else calls)<=self.budget.get("extra_model_calls",math.inf)
                and self.vjp+vjp<=self.budget.get("extra_vjp_count",math.inf)
                and self.jvp+jvp<=self.budget.get("extra_jvp_count",math.inf)
                and self.probe_seconds+self.cached_seconds<self.budget.get("extra_wall_seconds",math.inf))

    def reuse_probe(self,cost):
        rows,calls,seconds=cost
        if not self.can_probe(rows,calls=calls) or self.probe_seconds+self.cached_seconds+seconds>self.budget.get(
                "extra_wall_seconds",math.inf):
            return False
        self.cached_rows+=rows
        self.cached_calls+=calls
        self.cached_seconds+=seconds
        return True

    def partial(self, function, *, vjp=0, jvp=0,calls=1):
        if not self.can_probe(0,vjp=vjp,jvp=jvp,calls=calls):
            raise BudgetExceeded("P5 partial suffix budget")
        with self.measure() as timing:
            self.partial_calls+=calls
            self.probe_calls+=calls
            result=function()
        self.vjp+=vjp
        self.jvp+=jvp
        self.probe_seconds+=timing["wall"]
        self.partial_seconds+=timing["wall"]
        self.vjp_seconds+=timing["wall"] if vjp else 0
        self.jvp_seconds+=timing["wall"] if jvp else 0
        return result

    def check_deadline(self):
        if self.deadline is not None and time.monotonic()>=self.deadline:
            raise TimeoutError("P5 safe-boundary deadline")

    @contextlib.contextmanager
    def measure(self):
        self.check_deadline()
        cuda=self.device.type=="cuda"
        if cuda:
            torch.cuda.synchronize(self.device)
            start_event,end_event=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start_event.record()
        start,cpu=time.perf_counter(),time.process_time()
        delta={}
        try:
            yield delta
        finally:
            if cuda:
                end_event.record()
                end_event.synchronize()
            wall=time.perf_counter()-start
            delta.update(wall=wall,cuda=start_event.elapsed_time(end_event)/1000 if cuda else 0.,
                         cpu=time.process_time()-cpu)
            self.device_seconds+=delta["cuda"]
            self.cpu_seconds+=delta["cpu"]

    def stream(self,tokens,*,kind="base"):
        extra=kind!="base"
        if extra and not self.can_probe(len(tokens)):
            raise BudgetExceeded("P5 proposal budget")
        for batch in tokens.split(self.batch):
            if extra and not self.can_probe(len(batch)):
                raise BudgetExceeded("P5 proposal wall-time budget")
            with self.measure() as t:
                self.calls+=1
                self.rows+=len(batch)
                if extra:
                    self.probe_calls+=1
                    self.probe_rows+=len(batch)
                if kind=="candidate":
                    self.candidate_rows+=len(batch)
                output=self.model(batch,use_cache=False).logits
            self.seconds+=t["wall"]
            if extra:
                self.probe_seconds+=t["wall"]
            yield output

    @contextlib.contextmanager
    def derivatives(self, *, vjp=0, jvp=0, rows=0):
        if not self.can_probe(rows,vjp=vjp,jvp=jvp):
            raise BudgetExceeded("P5 derivative budget")
        timing=None
        try:
            with self.measure() as timing:
                self.vjp+=vjp
                self.jvp+=jvp
                if rows:
                    self.calls+=rows
                    self.rows+=rows
                    self.probe_rows+=rows
                    self.probe_calls+=rows
                yield
        finally:
            if timing is not None and "wall" in timing:
                self.probe_seconds+=timing["wall"]
                self.vjp_seconds+=timing["wall"] if vjp else 0
                self.jvp_seconds+=timing["wall"] if jvp else 0

    def embeddings(self, kwargs, *, backs):
        return self.model(**kwargs).logits

    def capture(self,tokens,depths,*,kind="base"):
        """Measured shared forward with small boundary samples from the existing hooks."""
        from probllada.p2fix.probes import forward_hidden
        extra=kind!="base"
        if extra and not self.can_probe(len(tokens)):
            raise BudgetExceeded("P5 shared reference budget")
        products,hidden=[],{}
        for chunk in tokens.split(self.batch):
            if extra and not self.can_probe(len(chunk)):
                raise BudgetExceeded("P5 reference wall-time budget")
            with self.measure() as t:
                self.calls+=1
                self.rows+=len(chunk)
                if extra:
                    self.probe_calls+=1
                    self.probe_rows+=len(chunk)
                    self.candidate_rows+=len(chunk)
                logits,captured=forward_hidden(self.model,chunk,depths)
            self.seconds+=t["wall"]
            if extra:
                self.probe_seconds+=t["wall"]
            products.append(logits)
            for depth in depths:
                hidden.setdefault(depth,[]).append(captured[depth])
        return torch.cat(products),{depth:torch.cat(values) for depth,values in hidden.items()}

    def record(self):
        return {**super().record(),"extra_calls":self.probe_calls,"cuda_event_seconds":self.device_seconds,
                "partial_suffix_calls":self.partial_calls,"gradient_reuse_count":self.gradient_reuses,
                "partial_suffix_wall_seconds":self.partial_seconds,
                "native_forward_calls":self.calls,"native_forward_rows":self.rows,
                "host_process_cpu_seconds":self.cpu_seconds,"vjp_wall_seconds":self.vjp_seconds,
                "jvp_wall_seconds":self.jvp_seconds,"cache_hits":self.cache_hits,
                "cache_reused_rows":self.cached_rows,"cache_reused_wall_seconds":self.cached_seconds,
                "deployment_forward_rows":self.rows+self.cached_rows,
                "peak_allocated_bytes":torch.cuda.max_memory_allocated(self.device) if self.device.type=="cuda" else None,
                "peak_reserved_bytes":torch.cuda.max_memory_reserved(self.device) if self.device.type=="cuda" else None}


def scores(base,belief,mode,*,alpha=0.,beta=0.,weight=0.,threshold=.01):
    if min(alpha,beta,weight,threshold)<0:
        raise ValueError("Negative controller coefficient")
    if belief is None or alpha==beta==weight==0:
        return base,"disabled_or_degenerate"
    if mode=="mean":
        delta=alpha*belief["future_support_gain"]
    elif mode=="mean_variance":
        delta=alpha*belief["future_support_gain"]-beta*belief["support_variance"].sqrt()
    elif mode=="adaptation":
        delta=-weight*belief["adaptation_value"]
    elif mode=="mi":
        delta=-weight*belief["future_mi"]
    elif mode=="margin":
        delta=alpha*belief["expected_margin_shift"]
    elif mode=="risk":
        risk=belief["directional_risk"]
        delta=-weight*(risk-risk.mean())
    elif mode=="rank":
        delta=-weight*belief["future_anchor_risk"]
    else:
        raise ValueError(f"Unknown controller mode {mode}")
    if not delta.isfinite().all():
        return base,"nonfinite"
    if float(delta.abs().amax()) < threshold or float(delta.max()-delta.min()) <= threshold:
        return base,"insufficient_absolute_change"
    if mode=="rank":
        fused=-rank_fusion(-base,belief["future_anchor_risk"],weight)
        return base.min()+fused * (base.max()-base.min())+(base.max()-base.min()),"scored"
    return base+delta.to(base),"scored"


def policy(spec,mask_id,prompt_length,special_ids,config,seed,*,cache=None,schedule=None):
    """A small threshold window shares one protected proposal; costs aggregate across steps."""
    def call(tokens,logits,eligible,baseline,confidence,margin,step,count,forward):
        values=baseline.clone()
        positions=eligible.nonzero().flatten()
        if not 0<count<len(positions):
            return baseline,[{"reason":"no_competition","reordered":False}]
        if not any(spec.get(k,0.) for k in ("alpha","beta","weight")):
            return baseline,[{"reason":"zero_coefficients","reordered":False}]
        strategy=spec.get("trigger","frequency")
        every=spec.get("frequency",4)
        if every<1:
            raise ValueError("Probe frequency must be positive")
        if step % every:
            return baseline,[]
        ordered=positions[baseline[positions].argsort(descending=True,stable=True)]
        before=select(baseline,eligible,count)
        gap=float(baseline[ordered[count-1]]-baseline[ordered[count]])
        if strategy=="threshold" and gap>spec.get("trigger_gap",.05):
            return baseline,[{"reason":"wide_commitment_gap","reordered":False}]
        window=spec.get("window",2)
        selected=ordered[max(0,count-window):min(len(ordered),count+window)]
        prompt=torch.arange(len(tokens),device=tokens.device)<prompt_length
        state=layout(tokens,mask_id,prompt=prompt,special_ids=special_ids)
        block=None if schedule is None else schedule.block_bounds(step)
        if block is not None and spec.get("context")=="block_local":
            indices=torch.arange(len(tokens),device=tokens.device)
            state=replace(state,editable=state.editable&(indices>=block[0])&(indices<block[1]))
        generator=rng(tokens.device,stable_seed(seed,step))
        mode=spec["mode"]
        if mode=="risk":
            keep=torch.zeros_like(state.editable)
            keep[selected]=True
            law=make_proposal(state,logits,keep,config)
            dm,diagnostic=profiled_vjp(forward,state,logits,selected,law)
            if dm is None:
                return baseline,[{**diagnostic,"triggered":diagnostic["reason"]=="anchor_margin_mismatch","reordered":False}]
            belief={"directional_risk":gaussian_flip(dm.mean,dm.variance)}
            info={"candidate_count":0,"candidate_groups":0}
        else:
            belief,info=protected_probe(state,logits,selected,config,forward,generator=generator,
                                        deterministic=spec.get("deterministic"),adaptive=spec.get("adaptive",False),
                                        cache=cache,block=block)
            forward.cache_hits+=bool(info.get("cache_hit"))
            if belief is not None and spec.get("variance_control") in {"shuffled_variance","constant_variance"}:
                spread=belief["support_variance"].sqrt()
                if spec["variance_control"]=="shuffled_variance":
                    control=conditioned_shuffle(spread,belief["confidence"],stable_seed(seed,step,113))
                else:
                    control=spread.mean().expand_as(spread)
                info["variance_control_nontrivial"]=bool(control.ne(spread).any())
                belief={**belief,"support_variance":control.square()}
        adjusted,status=scores(baseline[selected],belief,mode,alpha=spec.get("alpha",0.),beta=spec.get("beta",0.),
                              weight=spec.get("weight",0.),threshold=spec.get("threshold",.01))
        values[selected]=adjusted
        after=select(values,eligible,count)
        reorder=not torch.equal(before.sort().values,after.sort().values)
        return values if reorder else baseline,[{**info,"status":status,"triggered":True,"reordered":reorder}]
    return call
