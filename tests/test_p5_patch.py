import os
import signal
import time

import pytest
import torch

from probllada.assets import MODEL_REVISION, write_json
from probllada.p4.evaluation import compare_scores, paired
from probllada.p4.generation import BudgetExceeded
from probllada.p4.probes import layout
from probllada.p4.scheduler import digest, read
from probllada.p5 import answer_v2, answer_v3
from probllada.p5.confirmation import cohort, evaluator_identity, freeze_track, validate
from probllada.p5.controller import ProfiledForward
from probllada.p5.future_belief import ablations
from probllada.p5.interventions import candidate_signature, latent_direction
from probllada.p5.output import export_run, holm, json_rows, paired_metric
from probllada.p5.protocol import plan, settings
from probllada.p5.runner import Run, budget_status, describe_plan, execute_task
from probllada.p5.screening import target_groups, trajectory_observation
from probllada.p5.validation import controller_class, evidence, summarize
from test_p5_pipeline import Tiny


@pytest.mark.parametrize(("text","expected"),[
    ("The shortest tree is 100 / 2 = 50 feet tall.","50"),
    ("After paying taxes, she has 60000 - 10800 = 49200 dollars left.","49200"),
    ("Therefore, she needs 33 bananas.","33"),
    ("Therefore: 33","33"),
    ("The answer is 40.\nCorrection: the answer is 45.\n#### 45","45"),
    ("The answer is 40. Correction: the answer is 45.","45"),
    ("The answer is 40. The answer is 45.",None),
    ("The shortest tree is 100 / 2 = 51 feet tall.",None),
    ("We bought 2 apples. Maybe 42.",None),
    ("#### $49,200 dollars","49200"),
    ("She has 12 apples or 24 bananas.",None),
])
def test_patch_parser_preserves_conclusions_and_validates_arithmetic(text,expected):
    result,conflict=answer_v2.extract(text,contextual=True)
    assert result.answer==expected
    if "40" in text:
        assert conflict
    if expected is not None:
        assert result.source_span in text


def test_patch_reference_and_truncation():
    great=answer_v2.reference("5+3 = 8.\n#### 8")
    assert great["canonical_reference"]=="8" and great["reference_valid"]
    for invalid in ("The answer is 8.","#### 4\nNothing final.", "#### 8 bananas"):
        assert not answer_v2.reference(invalid)["reference_valid"]
    assert answer_v2.extract("The tree is 100 / 2 = 5",contextual=True,truncated=True)[0].answer is None
    assert answer_v2.extract("The tree is 100 / 2 = 50",contextual=True,truncated=True)[0].answer is None


@pytest.mark.parametrize(("text","truncated","expected"),[
    ("Therefore, she needs #### 8 boxes.",False,"8"),
    ("#### Final Answer:: 50",False,"50"),
    ("#### Final numerical answer:\n####{99000}\\]",False,"99000"),
    ("Therefore, she had **2500 kg** ready for sale on Tuesday.",False,"2500"),
    ("50 hours/week * 4 weeks = 200 hours",False,"200"),
    ("50 hours/week * 4 weeks = 201 hours",False,None),
    ("Therefore, she had 15 apples.\n#### broken",False,"15"),
    ("Therefore, she had 15 apples.\n#### broken 14",False,None),
    ("#### 40\n#### Final Answer:: 45",False,None),
    ("#### 40\n#### 45",False,None),
    ("Therefore, she had 15 kg ready for sale",True,None),
])
def test_v3_terminal_fallback_keeps_conflicts_and_unfinished_outputs_unparsed(text,truncated,expected):
    result,_=answer_v3.extract(text,truncated=truncated)
    assert result.answer==expected
    if expected is not None:
        assert result.source_span in text


def test_gates_count_all_rows_and_keep_boundaries_separate(tmp_path):
    records=[]
    for sample in range(2):
        precision=[{"dtype":"torch.float32","tf32":False,"scale":scale,"boundary":boundary,
                    "jvp_vjp_max_abs":0.,"jvp_vjp_allclose":not (boundary==30 and sample==1),
                    "vjp":{"relative_l2":.9,"absolute_l2":.1},"output_variation_rms":.01,
                    "mean_margin_mae":.01} for boundary in (31,30) for scale in (.01,.03)]
        records.extend(evidence({"precision_audit":precision},{"key":f"k{sample}","sample_id":sample},tmp_path,{}))
    result=summarize(records)
    pass_expect={"boundary:31":(4,0,True),"boundary:30":(2,2,False)}
    for row in result["checks"]:
        if row["gate"]=="local_agreement":
            assert (row["passed"],row["failed"],row["supported"])==pass_expect[row["scope"]]
    assert not result["local_fidelity_supported"] and not result["embedding_vjp_runnable"]
    assert not result["discrete_fidelity_supported"]


def test_empirical_gate_only_depends_on_engineering_and_probe():
    rows=[{"gate":key,"scope":"global","passed":True,"sample_id":i,"evidence_path":f"{key}/{i}"}
          for key in ("engineering","probe") for i in (1,2)]
    result=summarize(rows)["eligibility"]
    assert result[controller_class({"mode":"mean_variance"})]["eligible"]
    assert result[controller_class({"mode":"adaptation","adaptive":True})]["eligible"]
    assert not result["analytical"]["eligible"]


def test_faults_preserve_success_budget_resume_and_no_duplicate_exports(tmp_path):
    run=Run(tmp_path,{"profile":"core","commit":"test"},.01,False)
    templates=list(plan("core",settings("core"),{"folds":{"diagnostic":list(range(32))}}))
    belief,_,first,second,third=templates[:5]
    def fail(error):
        raise error
    assert execute_task(run,belief,lambda:{"future_belief_screen":[{"method":"test","candidate_count":1}]})=="completed"
    assert execute_task(run,first,lambda:{"boundary_sweep":[{"boundary":31}]})=="completed"
    assert execute_task(run,second,lambda:{"boundary_sweep":[{"boundary":30}]})=="completed"
    assert execute_task(run,third,lambda:fail(torch.OutOfMemoryError("third boundary test")))=="failed"
    budget={**third,"key":"budget-check"}
    assert execute_task(run,budget,lambda:fail(BudgetExceeded("need 56 VJPs")))=="skipped_budget"
    with run.signals():
        os.kill(os.getpid(),signal.SIGTERM)
        assert run.stopping and not list(run.pending([belief,budget]))
    run.update("interrupted",total=5)
    resumed=Run(tmp_path,{"profile":"core","commit":"test"},.01,True)
    assert list(resumed.pending([belief,first,second,third,budget]))==[budget]
    done_before=(run.path/"samples"/f"{belief['key']}.json").read_bytes()
    assert execute_task(resumed,belief,lambda:fail(RuntimeError("already completed")))=="completed"
    assert (run.path/"samples"/f"{belief['key']}.json").read_bytes()==done_before
    execute_task(resumed,budget,lambda:{"boundary_sweep":[{"boundary":28}]})
    for _ in range(2):
        export_run(run.path,[belief,first,second,third,budget])
    manifest=list(json_rows(run.results/"partial_job_manifest.jsonl"))
    assert len(manifest)==5 and len({row["key"] for row in manifest})==5
    assert sum(row["state"]=="failed" for row in manifest)==1
    assert budget_status(tmp_path)["recorded_elapsed_seconds"]>0


def test_derivative_budget_and_partial_profile():
    forward=ProfiledForward(Tiny(),budget={"extra_vjp_count":48,"extra_model_calls":5})
    required=2*(8-1)
    for _ in range(3):
        with forward.derivatives(vjp=required,rows=1):
            pass
    assert forward.vjp==42 and not forward.can_probe(1,vjp=required)
    with pytest.raises(BudgetExceeded):
        with forward.derivatives(vjp=required,rows=1):
            pass
    forward.partial(lambda:0,jvp=2,calls=2)
    assert forward.record()["partial_suffix_calls"]==2 and forward.jvp==2
    assert not forward.can_probe(1)


def test_smoke_can_be_revalidated_inside_global_budget(tmp_path):
    explored=Run(tmp_path,{"profile":"belief_screen","commit":"prior"},4,False)
    explored.used=2400.
    explored.update("completed",total=1)
    smoke=Run(tmp_path,{"profile":"smoke","commit":"changed"},4,False,profile_limit=.5)
    assert smoke.prior>=2400.
    assert smoke.profile_prior==0.
    assert smoke.deadline-smoke.begin==pytest.approx(1800.)


def test_uniform_groups_and_natural_trajectory():
    masked=torch.tensor([True]*16)
    groups=target_groups(masked,12,6,torch.Generator().manual_seed(66))
    assert [len(g) for g in groups]==[6,6]
    assert torch.cat(groups).unique().numel()==12 and int(torch.cat(groups).max())>11
    assert not target_groups(masked[:1],2,5,torch.Generator().manual_seed(2))
    trace=[{"step":0,"positions":[1,2],"top1":[1,2],"committed":[2]},
           {"step":1,"positions":[1],"top1":[3],"committed":[1]},
           {"step":2,"positions":[],"top1":[],"committed":[]}]
    assert trajectory_observation(trace,1,0,torch.tensor([0,3,2]))=={
        "natural_prediction_changes":1,"observable_steps":2,"commit_step":1,"final_token":3,"later_top1":[3]}


def test_grouped_belief_worker_leaves_targets_and_prompt_intact(monkeypatch):
    from probllada.p5 import screening

    tokens=torch.tensor([6,0,0,0,0,0,0,1])
    masked=layout(tokens,0,prompt=torch.arange(len(tokens)).eq(0),special_ids=(0,6))
    reference=torch.tensor([6,1,2,3,2,2,2,1])
    monkeypatch.setattr(screening,"recovery",lambda *_,**__:(
        masked,reference,["prompt","numerical","operator","reasoning","final_answer","reasoning","reasoning","reasoning"]))
    cfg=settings("belief_screen")|{"targets":3,"protected_group":2,"stochastic_k":[4],"screen":["future_random"]}
    job={"sample_id":2,"task":"belief_screen","state_index":1}
    data=screening.screen(job,{},Tiny(),None,cfg,time.monotonic()+10,None)
    assert {r["sampling"] for r in data["token_metrics"]}=={"uniform","strata_boost"}
    assert all(r["target_protected"] and len(r["protected_positions"])<=2
               for r in data["future_belief_screen"] if r["candidate_count"])
    assert all(r["estimand"]=="reference_recovery" for r in data["token_metrics"])


def test_mean_variance_ablation_is_aligned():
    belief={"confidence":torch.tensor([.8,.75]),"future_support_gain":torch.tensor([.2,.1]),
            "support_variance":torch.tensor([.04,.16]),"support_lower_quantile":torch.ones(2),
            **{key:torch.ones(2) for key in ("future_predictive_entropy","future_mi","fixed_margin_mean",
                    "fixed_margin_variance","adaptation_value","information_value")}}
    values=ablations(belief)
    expected=.25*belief["support_variance"].sqrt()
    for mean,joint in (("mean_alpha_0.5","mean_variance_alpha_0.5_beta_0.25"),
                       ("mean_alpha_1","mean_variance_beta_0.25")):
        torch.testing.assert_close(values[joint]-values[mean],expected)


def test_latent_signatures_and_radius_degeneracy():
    f=torch.tensor([[2.,0.]])
    g=torch.tensor([1.,2.])
    def noise(mode,index,rms):
        return latent_direction(mode,f,g,index,rms,generator=torch.Generator().manual_seed(index))
    a,b,c=noise("signed_radius",0,.01),noise("signed_radius",1,.01),noise("signed_radius",2,.03)
    torch.testing.assert_close(a,-b)
    torch.testing.assert_close(c,3*a)
    assert not torch.allclose(a,noise("gradient_directed",0,.01))
    torch.testing.assert_close(noise("orthogonal_directed",0,.01),a)
    assert latent_direction("orthogonal_directed",f,torch.tensor([0.,1.]),0,.03,
                           generator=torch.Generator().manual_seed(1)).eq(0).all()
    def key(delta,seed):
        return candidate_signature("abc",31,.5,2,delta,.01,seed,0.,seed)["evaluation_key"]
    assert key(a,3)==key(a,4) and len({key(a,3),key(b,3),key(c,3)})==3


def test_cluster_resample_missing_pairs_and_no_errors():
    scores=[{"state_id":name,"position":0,"cluster":cluster,"uncertainty_score":score,"is_error":False}
            for name,cluster,score in (("a","q1",.4),("b","q1",.3),("c","q2",.2))]
    result=compare_scores(scores,{("a",0):.4,("b",0):.2},seed=42,resamples=16)
    assert result["auroc"] is None and result["clusters"]==1 and result["scored_tokens"]==3 and result["error_count"]==0
    values=[{"cluster":"q1","baseline_correct":True,"method_correct":False},
            {"cluster":"q2","baseline_correct":None,"method_correct":True}]
    stat=paired(values,resamples=16)
    assert (stat["pairs"],stat["missing_pairs"],stat["paired_difference"])==(1,1,-1.)
    metric=paired_metric({"q1":.8,"q2":.2},{"q1":.3},seed=42,resamples=16)
    assert (metric["pairs"],metric["missing_pairs"],metric["delta"])==(1,1,.5)
    assert [r["holm_p"] for r in holm([{"p":.01},{"p":.04},{"p":.03}],"p")]==[.03,.06,.06]


def test_independent_confirmation_and_multischedule_fit(tmp_path):
    audit={"hashes":{"confirmation":"parent"},"folds":{"confirmation":list(range(256)),
                      "exploration":list(range(128)),"diagnostic":list(range(32))}}
    ids=[set(cohort(audit,track)) for track in ("belief","math","generation","diversification")]
    assert len(set.union(*ids))==256 and all(len(x)==64 for x in ids)
    source=tmp_path/"pilot"
    report=source/"results/p5"
    method={"name":"good","mode":"mean","proposal":"future_random"}
    pin={"profile":"generation_lowstep","cfg":{"questions":32,"controllers":[method]},
         "commit":"fixture","model":MODEL_REVISION,"evaluator":evaluator_identity()}
    write_json(source/"config.json",pin)
    write_json(report/"status.json",{"state":"completed","run_id":"pilot"})
    write_json(report/"protocol_audit.json",audit)
    write_json(report/"environment.json",{"cfg":{"eligibility":{"empirical":{"eligible":True}}}})
    cfg=settings("confirmation_generation")
    dst=tmp_path/"registrations"
    sample=[{"strategy":"good","length":256,"steps":s,"baseline_steps":s,"baseline":b,
             "partition":"exploration","missing_pairs":0,"pairs":32,"paired_difference":.03}
            for s in (16,32,64) for b in ("confidence","margin")]
    with pytest.raises(ValueError,match="No measured"):
        freeze_track(report,dst,"generation",[],sample[:-1],cfg)
    selection=freeze_track(report,dst,"generation",[],sample,cfg)
    assert selection["methods"]==[method]
    validate(selection,"generation","fixture",audit,cfg,tmp_path)
    with pytest.raises(ValueError,match="evaluator"):
        validate({**selection,"evaluator":{"sha256":"changed"}},"generation","fixture",audit,cfg,tmp_path)
    with pytest.raises(ValueError,match="own frozen"):
        validate(selection,"belief","fixture",audit,cfg,tmp_path)
    write_json(report/"environment.json",{"cfg":{"eligibility":{"empirical":{"eligible":False}}}})
    with pytest.raises(ValueError,match="No measured"):
        freeze_track(report,tmp_path/"unavailable","generation",[],sample,cfg)
    low=describe_plan("generation_lowstep",settings("generation_lowstep"),
                      list(plan("generation_lowstep",settings("generation_lowstep"),audit)))
    assert low["jobs"]==128 and low["samples"]==32 and low["model_loaded"] is False
