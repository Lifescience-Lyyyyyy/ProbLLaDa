import itertools

import pytest
import torch
from torch import nn

from probllada.p4.covariance import (covariance_validation, decision_controls, directional,
                                     fixed_count_cross, input_gradients, latent_noise, moments,
                                     pass_at_k, residual_diagnostics, residual_hutchinson)
from probllada.p4.probes import ProbeConfig, layout, proposal, rng


def test_factorized_lexical_and_completion_moments_match_exact_enumeration():
    embedding = torch.tensor([[0., 1.], [2., 1.], [0., -1.], [3., 2.]])
    state = layout(torch.tensor([0, 0, 3]), 0)
    logits = torch.tensor([[0., .2, -.4, -2.], [0., .2, -.4, -2.], [0., 0., 0., 0.]])
    choices = logits[:, 1:3].softmax(-1)[0]
    target = torch.tensor([False, True, False])
    plan = proposal(state, logits, target, ProbeConfig(lexical="top_k", top_k=2, completion_rate=.5))
    got = moments(plan, embedding)
    p = torch.cat((torch.tensor([.5]), .5 * choices))
    expected_mean = (embedding[:3] * p[:, None]).sum(0)
    expected = (p[:, None] * (embedding[:3] - expected_mean).square()).sum(0)
    torch.testing.assert_close(got.mean[0], expected_mean)
    torch.testing.assert_close(got.variance[0], expected)
    torch.testing.assert_close(got.variance[1:], torch.zeros((2, 2)))
    torch.testing.assert_close(got.anchor_second_moment[0], expected + (expected_mean - embedding[0]).square())
    assert got.lexical[0].square().sum() > 0 and got.completion[0].square().sum() > 0


@pytest.mark.parametrize(("n", "k"), ((1, 0), (1, 1), (3, 0), (3, 1), (3, 2), (3, 3)))
def test_fixed_count_off_diagonal_and_projected_covariance(n, k):
    state = layout(torch.zeros(n + 1, dtype=torch.long), 0)
    protected = torch.arange(n + 1).eq(n)
    logits = torch.tensor([[0., 1.]]).expand(n + 1, -1)
    embedding = torch.tensor([[0.], [1.]])
    plan = proposal(state, logits, protected, ProbeConfig(strength="fixed_count", affected_count=k))
    m = moments(plan, embedding)
    all_outcomes = torch.zeros((len(list(itertools.combinations(range(n), k))), n + 1))
    for row, indices in zip(all_outcomes, itertools.combinations(range(n), k), strict=True):
        row[list(indices)] = 1
    assert all_outcomes.sum(-1).var(unbiased=False) == 0
    assert abs(float(all_outcomes[:, 0].var(unbiased=False)) - k / n * (1 - k / n)) < 1e-7
    if n > 1:
        pair = ((all_outcomes[:, 0] - k / n) * (all_outcomes[:, 1] - k / n)).mean()
        assert float(pair) == pytest.approx(fixed_count_cross(n, k), abs=1e-7)
    weights = torch.arange(n + 1, dtype=torch.float32)[:, None]
    total, local = m.project(weights)
    torch.testing.assert_close(total, (all_outcomes @ weights).var(unbiased=False))
    torch.testing.assert_close(m.project(torch.ones_like(weights))[0], torch.tensor(0.))
    assert local.shape == (n + 1,)


def test_tiny_attention_exact_jacobian_jvp_vjp_and_matched_covariance():
    # A tiny fixed Transformer-style attention residual with a differentiable math backend.
    def tiny(x):
        attention = (x @ x.T / x.shape[-1] ** .5).softmax(-1)
        return x + attention @ x

    anchor = torch.tensor([[.2, .4], [-.3, .5]], dtype=torch.float64)
    vector = torch.tensor([[.1, .3], [-.6, .6]], dtype=anchor.dtype)
    jacobian = torch.func.jacrev(tiny)(anchor).reshape(4, 4)
    torch.testing.assert_close(directional(tiny, anchor, vector).flatten(), jacobian @ vector.flatten())
    with torch.inference_mode():
        gradient = input_gradients(tiny, anchor)
    torch.testing.assert_close(gradient.reshape(4, 4), jacobian)
    fixed = torch.tensor([1., -2., 3., -1.]).reshape(2, 2).double()
    vecs = torch.stack((vector, -vector, vector * 2, -vector * 2))
    expected = (vecs.reshape(4, 4) @ (jacobian.T @ fixed.flatten())).float().var(unbiased=False)
    got = covariance_validation(lambda x: (tiny(x) * fixed).sum(), anchor, anchor + .001 * vecs, center=anchor)
    torch.testing.assert_close(got["linearized_variance"], expected * 1e-6)
    torch.testing.assert_close(got["actual_variance"], got["linearized_variance"], atol=1e-9, rtol=1e-3)
    with pytest.raises(ValueError, match="frozen"):
        input_gradients(tiny, anchor, parameters=nn.Linear(2, 2).parameters())


def test_residual_mean_shift_controls_flip_and_diversification():
    x = torch.tensor([1., 2.])
    directions = torch.tensor([[1., -1.], [-1., 1.]])
    independent, cross, joint = residual_diagnostics(lambda y: -.5 * y, x, directions)
    torch.testing.assert_close(independent, torch.full((2,), 1.25))
    torch.testing.assert_close(cross, torch.full((2,), -1.))
    torch.testing.assert_close(joint, torch.full((2,), .25))
    diag, nonnegative = residual_hutchinson(lambda y: -.5 * y, x, torch.ones(2), 2, rng("cpu", 1))
    torch.testing.assert_close(diag, torch.full((2,), -.5))
    torch.testing.assert_close(nonnegative, joint)
    samples = torch.stack([x + d * .25 + .2 for d in directions])
    result = covariance_validation(lambda y: 2 * y, x, samples)
    torch.testing.assert_close(result["linearized_mean"], samples.mean(0) * 2)
    torch.testing.assert_close(result["linearized_variance"], result["actual_variance"])
    anchor_centered = covariance_validation(lambda y: 2 * y, x, samples, center=x)
    torch.testing.assert_close(anchor_centered["linearized_mean"], samples.mean(0) * 2)
    margin = torch.tensor([-1., 0., 1.])
    from probllada.p2fix.decision import gaussian_flip
    torch.testing.assert_close(gaussian_flip(margin, torch.zeros(3)), torch.tensor([1., 0., 0.]))
    control = decision_controls(margin, *[torch.ones(3)] * 3, rng("cpu", 32))
    torch.testing.assert_close(control["directional", 0.], -margin)
    torch.testing.assert_close(latent_noise(x, scale=1, diagonal=torch.zeros_like(x), generator=rng("cpu", 1)), x)
    low_rank = latent_noise(x, scale=1, factors=torch.tensor([[1., 1.]]), generator=rng("cpu", 1))
    torch.testing.assert_close((low_rank - x)[0], (low_rank - x)[1])
    assert pass_at_k(4, 1, 2) == .5 and pass_at_k(4, 1, 4) == 1
