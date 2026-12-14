import json
from types import SimpleNamespace

import pytest
import torch

from probllada.llada import official_generate
from probllada.p4.evaluation import answer_extractors, exact_mcnemar, paired, split_pool, utility_summary
from probllada.p4.generation import (Forward, Schedule, baseline_match, counterfactual, generate, initial_tokens,
                                     rank_fusion, score_remasking)
from probllada.p4.output import export, summarize_run
from probllada.p4.probes import ProbeConfig, layout
from probllada.p4.runner import PROFILE_CAPS, plan_jobs, profile
from probllada.p4.scheduler import Cache, Run, lock
from probllada.p2fix.statistics import summarize


class Tiny:
    device = torch.device("cpu")
    config = SimpleNamespace(mask_token_id=0, eos_token_id=6)
    def __init__(self):
        self.inputs = []

    def __call__(self, tokens, **kwargs):
        self.inputs.append(tokens.clone())
        length = tokens.shape[-1]
        scores = torch.zeros((*tokens.shape, 9))
        scores[..., 1] = 1. + torch.arange(length) / length
        scores[..., 2] = (tokens.eq(1).cumsum(-1) % 3) * .1
        scores[..., 7] = .1
        return SimpleNamespace(logits=scores)

    def parameters(self):
        yield torch.zeros(1)


class TinyTokenizer:
    all_special_ids = (0, 6, 7, 8)
    unk_token_id = -1

    def apply_chat_template(self, *_args, **_kwargs):
        return torch.tensor([[7, 8]])

    def convert_tokens_to_ids(self, _name):
        return 6

    def decode(self, _ids, **_kwargs):
        return "Final answer: 1"


def test_all_schedules_and_official_tiny_cpu_equivalence():
    model = Tiny()
    prompt = torch.tensor([7, 8])
    schedule = Schedule(len(prompt), 8, 4, 4)
    initial = initial_tokens(prompt, 8, mask_id=0)
    actual = generate(Forward(model), initial, schedule, 0)
    expected = official_generate()(Tiny(), prompt[None], gen_length=8, steps=4, block_length=4,
                                   mask_id=0, temperature=0.)
    torch.testing.assert_close(actual.tokens, expected[0])
    assert actual.accounting["forward_rows"] == 4 and actual.accounting["probe_rows"] == 0
    assert all(len(row["committed"]) == 2 for row in actual.trace)
    assert actual.trace[0]["positions"] == list(range(2, 10))
    same = generate(Forward(Tiny()), initial, schedule, 0, policy=lambda x,l,p,s,c,m,i,k,f:
                    (-rank_fusion(-s, torch.full_like(s, float("nan")), 0), []))
    torch.testing.assert_close(same.tokens, expected[0])
    with pytest.raises(ValueError, match="divisible"):
        Schedule(2, 8, 3, 4).counts()


def test_paired_commitment_common_positions_and_delay_release():
    prompt = torch.tensor([7, 8])
    schedule = Schedule(2, 8, 4, 8)
    initial = initial_tokens(prompt, 8, 0)
    model = Tiny()
    baseline = generate(Forward(model), initial, schedule, 0)
    step = 1
    current = baseline.states[step]
    score = model(current[None]).logits[0].softmax(-1).amax(-1)
    matched = baseline_match(current, schedule, step, 0, score)
    target, replacement, common = matched
    runs = counterfactual(lambda: Forward(Tiny()), current, schedule, 0, step, matched, delay=2)
    now, defer = runs["commit_now"], runs["defer"]
    assert set(now.trace[0]["committed"]) == {*common, target}
    assert set(defer.trace[0]["committed"]) == {*common, replacement}
    assert target not in defer.trace[0]["committed"] and target not in defer.trace[1]["committed"]
    assert target in defer.trace[-1]["committed"]
    assert now.accounting["forward_rows"] == defer.accounting["forward_rows"] == 3
    for result in runs.values():
        torch.testing.assert_close(result.tokens[:2], prompt)
        assert not result.tokens[2:].eq(0).any()


def test_remasking_spends_shared_rows_and_recomputes_selected_inputs():
    model = Tiny()
    schedule = Schedule(2, 8, 4, 8)
    initial = initial_tokens(torch.tensor([7, 8]), 8, 0)
    base = generate(Forward(model), initial, schedule, 0)
    current = base.states[2]
    s = layout(current, 0, prompt=torch.arange(len(current)) < 2)
    targets = s.visible.nonzero().flatten()[:2]
    call = Forward(model)
    values, _ = score_remasking(s, lambda x: call(x, kind="probe"),
                                ProbeConfig(completion_rate=1., group_count=1),
                                call, targets, 21, method="future_anchor_risk")
    assert call.probe_rows > 2 and set(values) == set(targets.tolist())
    forward = Forward(model)
    generate(forward, current, schedule, 0, start=2, remask=targets)
    assert model.inputs[-2][:, targets].eq(0).all()
    assert forward.rows == 2


def test_answer_parsing_and_paired_statistics():
    assert answer_extractors("step 23\n#### 1,200.50")["official_compatible"] == "1200.50"
    assert answer_extractors("step 23\n#### 1,200.50")["explicit_final"] == "2401/2"
    assert answer_extractors("Final answer: -3/2")["explicit_final"] == "-3/2"
    assert answer_extractors("Intermediate result: 17.\nThe answer is: 33")["explicit_final"] == "33"
    assert answer_extractors("Therefore: 21")["explicit_final"] == "21"
    assert answer_extractors("Upon calculation, we find: 72")["explicit_final"] == "72"
    assert answer_extractors(r"A subtotal is \boxed{6}." + "\nThe answer is: 9")["explicit_final"] == "9"
    row = answer_extractors("This intermediate calculation contains 8.")
    assert row["legacy_last_number"] == "8" and row["explicit_final"] is None
    assert exact_mcnemar(5, 0) == .0625
    rows = [{"cluster": f"q{i}", "method_correct": j, "baseline_correct": k}
            for i,j,k in ((1, 1, 0), (1, 1, 0), (2, 0, 1), (3, None, 1))]
    stats = paired(rows, seed=1, resamples=100)
    assert stats["clusters"] == 2 and stats["missing_pairs"] == 1 and stats["paired_difference"] == 1/3
    assert utility_summary(rows)["harmful_rate"] == 1/3
    score = [{"state_id": "1", "cluster": "q1", "uncertainty_score": 1, "is_error": label}
             for label in (True, False)]
    assert summarize(score)["auroc"] == .5
    assert summarize(score[:1])["auroc"] is None
    folds = split_pool(range(25), {0, 1, 2}, 8, 8, seed=34)
    assert not set(folds["exploration"]) & set(folds["confirmation"])
    assert not (set(folds["exploration"]) | set(folds["confirmation"])) & {0, 1, 2}


def test_manifest_cache_failure_and_budget_without_model(tmp_path):
    root = tmp_path / "runs"
    with lock(root):
        run = Run(root, {"commit": "tiny"}, .01, False)
        jobs = [{"key": "a", "cluster": "q1", "dataset": "gsm8k", "stage": 1, "sample_id": 4,
                 "task": "text", "split": "train", "partition": "exploration"}]
        from probllada.assets import write_json
        write_json(run.path / "failures/a.json", {"key": "a", "reason": "TestFailure"})
        assert list(run.pending(jobs)) == []
        assert run.terminal_state(jobs) == "completed_with_failures"
        run.update("completed_with_failures", total=1)
        export(run.path, jobs)
        summarize_run(run.results)
        assert json.loads((run.results / "manifest.jsonl").read_text())["status"] == "failed"
        assert (run.results / "future_readouts.parquet").stat().st_size > 0
        resumed = Run(root, {"commit": "tiny"}, .01, True, True)
        assert resumed.path == run.path and list(resumed.pending(jobs)) == jobs
    a, b = Cache(tmp_path / "cache", "v1"), Cache(tmp_path / "cache", "v2")
    a.put(["future", 1], {"score": 2})
    assert b.get(["future", 1]) is None and a.get(["future", 2]) is None
    assert a.get(["future", 1]) == {"score": 2}


def test_profiles_are_runnable_without_load_or_official_test():
    rows = [{"question": "Reason.", "answer": "#### 1"}] * 300
    folds = {"exploration": list(range(32)), "confirmation": list(range(32, 288))}
    for name in PROFILE_CAPS:
        jobs = plan_jobs(profile(name), {"gsm8k": rows}, folds)
        assert jobs and all(job["split"] in {"train", "synthetic"} for job in jobs)
        assert len({job["key"] for job in jobs}) == len(jobs)
        if name == "confirmation":
            assert len(jobs) == 128


def test_tiny_staged_generation_uses_real_pipeline_without_emitting_results():
    from probllada.p4.experiments import evaluate
    cfg = profile("smoke")
    data = {"row": {"question": "Compute one.", "answer": "#### 1"}, "sample_id": 1,
            "length": 8, "steps": 4, "block": 8, "stage": 0}
    rows = evaluate(data, Tiny(), TinyTokenizer(), cfg, deadline=None, cache=None)
    assert [row["strategy"] for row in rows["generation_results"]] == ["confidence", "commit_now", "defer"]
    assert rows["counterfactual_results"][0]["fixed_net_budget"] == 2
    assert rows["counterfactual_results"][0]["utility"] == 0
    assert all(row["correct"] for row in rows["generation_results"])
