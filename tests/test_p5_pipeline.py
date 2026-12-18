import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from probllada.assets import write_json
from probllada.p4.generation import Schedule, generate, initial_tokens
from probllada.p4.probes import ProbeConfig, layout, rng
from probllada.p4.scheduler import Cache, lock
from probllada.p5.controller import ProfiledForward, policy, scores
from probllada.p5.experiments import generation_job, masked_support
from probllada.p5.future_belief import protected_probe
from probllada.p5.interventions import committed_scores, diversity, match_swaps, remask_positions, swap_branches
from probllada.p5.output import export_run, fixed_action_summary
from probllada.p5.protocol import PROFILES, SCHEDULES, plan, prompt, settings
from probllada.p5.runner import Run


class Tiny(nn.Module):
    device=torch.device("cpu")
    config=SimpleNamespace(mask_token_id=0,eos_token_id=7)
    def __init__(self):
        super().__init__()
        self.register_parameter("fixed",nn.Parameter(torch.zeros(1),requires_grad=False))
        self.seen=[]

    def forward(self,tokens,**kwargs):
        self.seen.append(tokens.clone())
        scores=torch.zeros((*tokens.shape,8))
        scores[...,2]=2+torch.arange(tokens.shape[-1])/tokens.shape[-1]
        scores[...,3]=tokens.eq(1).cumsum(-1)*.2
        scores[...,5]=-.5
        return SimpleNamespace(logits=scores)


def test_matched_generation_uses_new_questions_and_replays_probe_batches(monkeypatch):
    cfg=settings("generation_matched")
    jobs=list(plan("generation_matched",cfg,{"folds":{"exploration":list(range(128))}}))
    assert {job["sample_id"] for job in jobs}==set(range(64,128))
    assert len(jobs)==128
    cfg["eligibility"]={"empirical":{"eligible":True}}
    monkeypatch.setattr("probllada.p5.experiments.prompt_ids",lambda *_:torch.tensor([[6,4]]))
    tokenizer=SimpleNamespace(all_special_ids=(0,6,7),convert_tokens_to_ids=lambda _:7,
                              decode=lambda *_args,**_kw:"#### 2")
    question={"question":"What is one plus one?","answer":"#### 2"}
    model=Tiny()
    result=generation_job(jobs[0],question,model,tokenizer,cfg,None)
    rows={row["strategy"]:row for row in result["generation_results"]}
    assert set(rows)=={"confidence","mean_b","mean_var_b","confidence_replay_placebo"}
    baseline,active,replay=(rows[key] for key in ("confidence","mean_var_b","confidence_replay_placebo"))
    assert replay["generated_ids"]==baseline["generated_ids"]
    assert replay["forward_rows"]==active["forward_rows"]==64
    assert replay["extra_calls"]==active["extra_calls"]==8
    active_batches=model.seen[72:112]
    replay_batches=model.seen[112:]
    assert [len(batch) for batch in active_batches]==[len(batch) for batch in replay_batches]
    assert [i for i,batch in enumerate(replay_batches) if len(batch)==4]==list(range(1,40,5))
    margin=generation_job(jobs[1],question,model,tokenizer,cfg,None)["generation_results"]
    assert [(row["strategy"],row["forward_rows"]) for row in margin]==[("margin",64)]


def test_controller_noop_and_budget():
    base=torch.tensor([.25,.75])
    belief={"future_support_gain":torch.zeros(2),"support_variance":torch.ones(2)}
    torch.testing.assert_close(scores(base,belief,"mean_variance",alpha=1,beta=1)[0],base)
    assert scores(base,None,"mean",alpha=1)[1]=="disabled_or_degenerate"
    model=Tiny()
    schedule=Schedule(2,8,4,8)
    x=initial_tokens(torch.tensor([6,4]),8,0)
    a=generate(ProfiledForward(model),x,schedule,0)
    cfg=ProbeConfig(completion_rate=.5)
    ctrl=policy({"mode":"adaptation","weight":0},0,2,(6,),cfg,2)
    b=generate(ProfiledForward(model),x,schedule,0,policy=ctrl)
    torch.testing.assert_close(a.tokens,b.tokens)
    assert b.accounting["probe_rows"]==b.accounting["extra_calls"]==0
    cb=policy({"mode":"mean","alpha":1.,"frequency":1},0,2,(6,),cfg,2)
    d=generate(ProfiledForward(model,budget={"extra_forward_rows":2}),x,schedule,0,policy=cb)
    assert d.accounting["probe_rows"]<=2 and d.tokens[:2].tolist()==[6,4]
    assert not d.tokens[2:].eq(0).any()


def test_fixed_action_scores_identical_margin_branches(monkeypatch,tmp_path):
    cfg=settings("intervention_fixed_action")
    jobs=list(plan("intervention_fixed_action",cfg,{"folds":{"exploration":list(range(128))}}))
    assert len(jobs)==64 and jobs[0]["sample_id"]==64
    monkeypatch.setattr("probllada.p5.experiments.prompt_ids",lambda *_:torch.tensor([[6,4]]))
    tokenizer=SimpleNamespace(all_special_ids=(0,6,7),convert_tokens_to_ids=lambda _:7,
                              decode=lambda *_args,**_kw:"#### 2")
    rows=generation_job(jobs[0],{"question":"One plus one?","answer":"#### 2"},
                        Tiny(),tokenizer,cfg,None)
    actions=rows["intervention_fixed_action_results"]
    assert [row["step"] for row in actions]==[8,40]
    for action in actions:
        assert set(action["scores"])=={"confidence","margin","future_anchor_risk"}
        assert action["probe"]["protected_positions"]==action["targets"]
        assert action["probe"]["candidate_count"]==4
        assert not action["actual_delay_shorter"]
        assert action["commit_cost"]["forward_rows"]==action["defer_cost"]["forward_rows"]==64-action["step"]
    margin,*branches=rows["generation_results"]
    assert all(branch["generated_ids"]==margin["generated_ids"] for branch in branches[::2])
    path=tmp_path/"intervention_fixed_action_results.jsonl"
    path.write_text("\n".join(json.dumps({**row,"cluster":"gsm8k:64","state_id":"qid:64"}) for row in actions))
    fixed_action_summary(tmp_path,seed=55071,resamples=16)
    report=json.loads((tmp_path/"intervention_fixed_action_summary.json").read_text())
    assert report["actions"]==2 and report["beneficial_questions"]==0
    assert report["scores"][0]["auprc"] is None and "mcnemar_exact_p" not in report["utility"]


def test_margin_screen_pairs_ordered_targets_in_a_shared_state(monkeypatch,tmp_path):
    audit={"folds":{"exploration":list(range(128))}}
    cfg=settings("intervention_margin_screen")
    jobs=list(plan("intervention_margin_screen",cfg,audit))
    expansion=list(plan("intervention_margin_expand",settings("intervention_margin_expand"),audit))
    assert {job["sample_id"] for job in jobs}==set(range(64,96))
    assert {job["sample_id"] for job in expansion}==set(range(96,128))
    monkeypatch.setattr("probllada.p5.experiments.prompt_ids",lambda *_:torch.tensor([[6,4]]))
    tokenizer=SimpleNamespace(all_special_ids=(0,6,7),convert_tokens_to_ids=lambda _:7,decode=lambda *_args,**_kw:"#### 2")
    data=generation_job(jobs[1],{"question":"One plus one?","answer":"#### 2"},Tiny(),tokenizer,cfg,None)
    low,high=data["intervention_fixed_action_results"]
    assert (low["stratum"],high["stratum"],low["step"],high["step"])==("low_gap","high_gap",40,40)
    assert low["targets"]!=high["targets"] and low["replacements"]==high["replacements"]
    assert 0<=low["margin_gap"]<=high["margin_gap"]
    assert all(row["probe"]["protected_positions"]==row["targets"] for row in (low,high))
    assert low["state_anchor_cost"]["forward_rows"]==1 and high["state_anchor_cost"] is None
    assert all(row["shared_cost"]["candidate_rows"]==4 for row in (low,high))
    path=tmp_path/"intervention_fixed_action_results.jsonl"
    path.write_text("\n".join(json.dumps({**row,"cluster":"gsm8k:65","state_id":"qid:65"}) for row in (low,high)))
    fixed_action_summary(tmp_path,seed=55071,resamples=16)
    report=json.loads((tmp_path/"intervention_fixed_action_summary.json").read_text())
    assert {key:value["actions"] for key,value in report["by_stratum"].items()}=={"low_gap":1,"high_gap":1}


def test_vjp_controller_preserves_native_commitment_on_backend_mismatch():
    class ShiftedEmbeddingBackend(Tiny):
        def __init__(self):
            super().__init__()
            self.embedding=nn.Embedding(8,2).requires_grad_(False)

        def get_input_embeddings(self):
            return self.embedding

        def forward(self,tokens=None,*,inputs_embeds=None,**kwargs):
            if inputs_embeds is None:
                return super().forward(tokens,**kwargs)
            logits=(inputs_embeds[...,0]*0)[...,None].expand(-1,-1,8).clone()
            logits[...,2]+=8
            return SimpleNamespace(logits=logits)

    model=ShiftedEmbeddingBackend()
    schedule=Schedule(2,8,4,8)
    initial=initial_tokens(torch.tensor([6,4]),8,0)
    baseline=generate(ProfiledForward(model),initial,schedule,0)
    ctrl=policy({"mode":"risk","frequency":1,"window":1,"weight":.15},0,2,(6,),ProbeConfig(),2)
    actual=generate(ProfiledForward(model),initial,schedule,0,policy=ctrl)
    torch.testing.assert_close(actual.tokens,baseline.tokens)
    misses=[item for row in actual.trace for item in row["probe"] if item.get("reason")=="anchor_margin_mismatch"]
    assert misses and all(not item["reordered"] and item["max_absolute_margin_difference"]>.15 for item in misses)
    assert actual.accounting["vjp_count"]>0
    assert actual.accounting["vjp_wall_seconds"]>0 and actual.accounting["probe_seconds"]>0


def test_multi_target_swap_retains_budget_and_reports_short_release():
    model=Tiny()
    schedule=Schedule(2,16,8,8)
    x=initial_tokens(torch.tensor([6,4]),16,0)
    make=lambda:ProfiledForward(model)
    baseline=generate(make(),x,schedule,0)
    step=1
    start=baseline.states[step]
    p=model(start[None]).logits[0].softmax(-1).amax(-1)
    swap=match_swaps(start,schedule,step,0,p,risk=-p,matching=p,count=2)
    a,b,info=swap_branches(make,start,schedule,step,0,swap,delay=8,seed=2)
    assert info["count"]==2 and info["actual_delay_shorter"]
    assert set(a.trace[0]["committed"])-set(b.trace[0]["committed"])==set(info["targets"])
    assert len(a.trace)==len(b.trace) and a.accounting["forward_rows"]==b.accounting["forward_rows"]
    assert all(len(r["committed"])==2 for r in b.trace)
    assert not b.tokens[2:].eq(0).any() and b.tokens[:2].tolist()==[6,4]


def test_cache_hits_and_remask_uses_original_anchor(tmp_path):
    model=Tiny()
    tokens=torch.tensor([6,1,0,0,0,2])
    s=layout(tokens,0,prompt=torch.arange(len(tokens)).eq(0),special_ids=(0,6))
    logits=model(tokens[None]).logits[0]
    cache=Cache(tmp_path,"bf16/math")
    config=ProbeConfig(completion_rate=1,strength="fixed_count",candidate_count=2)
    a=ProfiledForward(model)
    _,first=protected_probe(s,logits,torch.tensor([2]),config,a,generator=rng("cpu",42),cache=cache)
    b=ProfiledForward(model)
    _,second=protected_probe(s,logits,torch.tensor([2]),config,b,generator=rng("cpu",42),cache=cache)
    assert first["candidate_count"]==2 and a.rows==2 and second["cache_hit"] and b.rows==0
    local,_=remask_positions(tokens,0,1,(1,6),special_ids=(0,6))
    f=ProfiledForward(model)
    r,_=committed_scores(f,local,torch.tensor([1]),config,seed=2,method="future_anchor_risk",groups=1)
    assert r[1]>.9 and all(x[:,1].eq(0).all() for x in model.seen[-2:])


def test_branch_selection_charges_support_and_accepts_ordinary_sampling():
    model=Tiny()
    forward=ProfiledForward(model)
    tokens=torch.tensor([6,2,2,2])
    support=masked_support(tokens,torch.tensor([1,3]),0,forward)
    assert 0<support<1 and forward.probe_rows==1 and model.seen[-1].tolist()==[[6,0,2,0]]
    right={"text":"#### 5","answer":"5","correct":True,"confidence":.5,"forward_rows":4,"wall_seconds":.2}
    wrong={**right,"text":"#### 4","answer":"4","correct":False,"confidence":.8}
    ordinary=diversity([right,wrong])
    assert not ordinary["confidence_selected_correct"] and "future_support_selected_correct" not in ordinary
    checked=diversity([{**right,"future_support":support,"selection_forward_rows":1},
                       {**wrong,"future_support":0.,"selection_forward_rows":1}])
    assert checked["future_support_selected_correct"] and checked["selection_forward_rows"]==2


def test_frozen_schedules_safe_resume_failure_and_output(tmp_path):
    assert {"legacy_short","legacy_medium","standard","standard_efficient","long_reasoning"}<=set(SCHEDULES)
    audit={"folds":{"diagnostic":list(range(32)),"exploration":list(range(32,160)),"confirmation":list(range(160,416))}}
    for profile in PROFILES:
        jobs=list(plan(profile,settings(profile),audit))
        assert jobs and len({r["key"] for r in jobs})==len(jobs)
        assert all(r["split"]=="train" for r in jobs)
    assert prompt("A?", "numerical_final_line").endswith("#### <number>.\n\nA?")
    assert prompt("A?","legacy")=="A?"
    root=tmp_path/"ledger"
    cfg={"commit":"testing","profile":"smoke"}
    with lock(root):
        run=Run(root,cfg,.5,False)
        job=list(plan("smoke",settings("smoke"),audit))[0]
        write_json(run.path/"samples"/(job["key"]+".json"),{"job":job,"tables":{}})
        run.update(run.terminal_state([job]),total=1)
        export_run(run.path,[job])
        assert (run.results/"token_metrics.parquet").is_file()
        assert json.loads((run.results/"status.json").read_text())["state"]=="completed"
        resumed=Run(root,cfg,.5,True)
        assert resumed.path==run.path and not list(resumed.pending([job]))
        second=Run(root,{"commit":"testing","profile":"core"},2.,False)
        assert second.prior>0 and second.deadline>second.begin
        assert "P5 cumulative" in (run.results/"budget.json").read_text()

def test_matched_boundary_worker_executes_without_a_checkpoint(monkeypatch):
    from probllada.p5 import diagnostics
    import time

    class Block(nn.Module):
        def forward(self,x,**kwargs):
            return (x + .1*x.tanh(), None)

    class Adapter(nn.Module):
        device=torch.device("cpu")
        def __init__(self):
            super().__init__()
            self.embedding=nn.Embedding(7,3)
            self.blocks=nn.ModuleList([Block(),Block()])
            self.norm=nn.Identity()
            self.head=nn.Linear(3,7,bias=False)
            self.model=SimpleNamespace(transformer=SimpleNamespace(blocks=self.blocks,ln_f=self.norm),
                                       config=SimpleNamespace(scale_logits=False))
            self.requires_grad_(False)
        def get_input_embeddings(self):
            return self.embedding
        def get_output_embeddings(self):
            return self.head
        def forward(self,tokens=None,*,inputs_embeds=None,**kwargs):
            x=self.embedding(tokens) if inputs_embeds is None else inputs_embeds
            for b in self.blocks:
                x=b(x)[0]
            return SimpleNamespace(logits=self.head(self.norm(x)))

    model=Adapter()
    tokens=torch.tensor([1,0,0,0,3])
    state=layout(tokens,0,special_ids=(0,6))
    monkeypatch.setattr(diagnostics,"recovery",lambda *args:(state,tokens))
    cfg=settings("smoke")|{"boundaries":[1,0],"weighted_reference":True,"residual":False,
                           "fp32_max_suffix":1,"scales":[.03],"scalar_k":[16],
                           "directional_laws":["future_fixed_count","future_random"],
                           "budget":{"extra_model_calls":200,"extra_vjp_count":24}}
    job={"sample_id":1,"diagnostic_index":0}
    data=diagnostics.decision_screen(job,{},model,None,cfg,time.monotonic()+30)
    assert data["analytical_vjp_results"][0]["candidate_rows"]==0
    assert data["analytical_vjp_results"][1]["vjp_count"]==0 and data["gradient_reuse"][1]["avoided_vjp_count"]==1
    assert {r["boundary"] for r in data["boundary_sweep"]}=={0,1}
    assert len(data["precision_audit"])==3
    assert any(r["method"]=="weighted_empirical_factors" for r in data["matched_mc_fidelity"])
    assert not data["failures"]
