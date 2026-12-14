from dataclasses import replace

import pytest
import torch

from probllada.p4.generation import Forward, grouped_probe
from probllada.p4.probes import ProbeConfig, audit, layout, native_rollout, proposal, rng, target_groups
from probllada.p4.readouts import Readouts
from probllada.p2fix.probes import Probe as HistoricalProbe


def example():
    x = torch.tensor([7, 0, 1, 0, 2, 0, 8, 9])
    prompt = torch.arange(len(x)).eq(0)
    padding = torch.arange(len(x)).eq(6)
    logits = torch.zeros(len(x), 10)
    logits[:, 3] = 4
    logits[:, 4] = 2
    logits[:, 8] = 1
    protected = torch.arange(len(x)).eq(1)
    return layout(x, 0, prompt=prompt, padding=padding, special_ids=(7, 8, 9)), logits, protected


def test_legacy_raw_equivalence_and_visible_replacement_audit():
    state, logits, protected = example()
    old_cfg = ProbeConfig(family="legacy_p2fix_replacement", preserve_visible=False, protect_targets=False,
                          mask_rate=.25, candidate_count=8)
    plan = proposal(state, logits, protected, old_cfg)
    exact = plan.draw(rng("cpu", 71))
    old = HistoricalProbe("original", state.editable, False, torch.full((8,), .25))
    torch.testing.assert_close(exact, old.draw(state.tokens, logits.argmax(-1), 0, 8, rng("cpu", 71)))
    counts = audit(plan, plan.draw(rng("cpu", 71)))
    assert all(row["visible_prediction_disagreement"] == 2 for row in counts)
    assert any(row["visible_replacements"] for row in counts)
    assert not any(row["prompt_changed"] or row["padding_changed"] or row["special_changed"] for row in counts)


@pytest.mark.parametrize("family", ("original_corrected", "context_deletion", "future_completion",
                                    "categorical_replacement"))
def test_mutability_and_target_protection(family):
    state, logits, protected = example()
    cfg = ProbeConfig(family=family, mask_rate=1., completion_rate=1., candidate_count=5)
    plan = proposal(state, logits, protected, cfg)
    drawn = plan.draw(rng("cpu", 3))
    assert drawn[:, 1].eq(0).all()
    torch.testing.assert_close(drawn[:, ~state.editable], state.tokens[~state.editable].expand(5, -1))
    if family in {"future_completion", "categorical_replacement"}:
        torch.testing.assert_close(drawn[:, state.visible], state.tokens[state.visible].expand(5, -1))
    if family == "context_deletion":
        assert drawn[:, state.masked].eq(0).all()
    assert all(a["visible_replacements"] == 0 for a in audit(plan, drawn))


def test_degenerate_and_fixed_count_with_independent_generators():
    state, logits, protected = example()
    cfg = ProbeConfig(strength="fixed_count", affected_count=1, candidate_count=10,
                      lexical="top_k", top_k=2)
    plan = proposal(state, logits, protected, cfg)
    a = plan.draw(rng("cpu", 12))
    assert (a[:, state.masked].ne(0).sum(1) == 1).all()
    torch.testing.assert_close(a, plan.draw(rng("cpu", 12)))
    assert not torch.equal(a, plan.draw(rng("cpu", 19)))
    assert not proposal(state, logits, state.masked, cfg).active.any()
    torch.testing.assert_close(proposal(state, logits, state.masked, cfg).draw(rng("cpu", 12)),
                               state.tokens.expand(10, -1))


def test_selection_rules_references_and_native_rollout():
    state, logits, protected = example()
    cfg = ProbeConfig(selection="confidence_top", affected_count=2, completion_rate=1.)
    plan = proposal(state, logits, protected, cfg)
    assert plan.draw(rng("cpu", 1)).shape == (1, 8)
    weighted = proposal(state, logits, protected, replace(cfg, selection="entropy"))
    assert weighted.rates.isnan().all()
    rolled_calls = []

    def predict(tokens):
        rolled_calls.append(tokens.clone())
        return logits.expand(len(tokens), -1, -1)

    config = replace(cfg, horizon=2)
    result = native_rollout(proposal(state, logits, protected, config), logits, predict, rng("cpu", 42))
    assert len(rolled_calls) == 1
    assert result[:, protected].eq(0).all()
    assert result[0, state.masked].ne(0).sum() == 2
    grouped = target_groups(state.masked, 2, "interleaved", rng("cpu", 1))
    assert [g.tolist() for g in grouped] == [[1, 5], [3]]
    assert len(target_groups(state.masked, 2, "single", rng("cpu", 1))) == 3
    with pytest.raises(ValueError, match="Protected targets"):
        proposal(state, logits, state.visible, cfg)


def test_adaptation_information_and_anchor_stability():
    baseline = torch.tensor([[.9, .1], [.55, .45], [.8, .2], [.8, .2]]).log()
    candidates = torch.tensor([[[.9, .1], [.9, .1], [.1, .9], [.7, .3]],
                               [[.9, .1], [.1, .9], [.1, .9], [.7, .3]]]).log()
    readout = Readouts(baseline)
    for batch in candidates.split(1):
        readout.update(batch)
    scores = readout.result()
    torch.testing.assert_close(scores["adaptation_value"], torch.tensor([0., .4, .8, 0.]))
    torch.testing.assert_close(scores["information_value"], torch.tensor([0., .4, 0., 0.]))
    assert scores["future_support_gain"][2] < 0
    assert scores["future_mi"][1] > 0 and scores["future_mi"][2] == 0


def test_group_probe_falls_back_when_no_context_and_never_leaks():
    from types import SimpleNamespace
    state, logits, _ = example()
    visited = []

    def model(x, **_):
        visited.append(x.clone())
        return SimpleNamespace(logits=logits.expand(len(x), -1, -1))

    config = ProbeConfig(completion_rate=1, group_count=1)
    values, rows = grouped_probe(state, logits, state.masked.nonzero().flatten(), config, Forward(model), seed=9)
    assert len(values) == 3 and len(rows) == 3
    for tensor, row in zip(visited, rows, strict=True):
        assert tensor[:, row["position"]].eq(0).all()
    tiny = layout(torch.tensor([7, 0, 4]), 0, special_ids=(7,))
    values, rows = grouped_probe(tiny, logits[:3], torch.tensor([1]), config, Forward(model), seed=9)
    assert not values and rows == [{"position": 1, "reason": "no_eligible_context"}]
