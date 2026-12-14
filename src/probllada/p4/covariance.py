"""Matched input laws, directional derivatives and decision variance."""

from dataclasses import dataclass

import torch

from probllada.p2fix.decision import gaussian_flip
from probllada.p2fix.propagation import fidelity


@dataclass
class Moments:
    anchor: torch.Tensor
    mean: torch.Tensor
    lexical: torch.Tensor
    completion: torch.Tensor
    directions: torch.Tensor
    q: torch.Tensor
    active: torch.Tensor
    fixed_count: bool

    @property
    def variance(self):
        return self.lexical.square().sum(-2) + self.completion.square()

    @property
    def anchor_second_moment(self):
        return self.variance + (self.mean - self.anchor).square()

    def project(self, gradient):
        """Each local contribution and the total, including uniform cross-token terms."""
        local = (self.lexical * gradient[..., None, :]).sum(-1).square().sum(-1)
        projected = (gradient * self.directions).sum(-1)
        completeness = self.q * (1 - self.q) * projected.square()
        total = (local + completeness).sum(-1)
        n = int(self.active.sum())
        if self.fixed_count and n > 1:
            values = projected[..., self.active]
            # q(1-q) n/(n-1) times the sum of centered squares is stable near cancellation.
            cross_total = self.q[self.active][0] * (1 - self.q[self.active][0]) * n / (n - 1)
            total = local.sum(-1) + cross_total * (values - values.mean(-1, keepdim=True)).square().sum(-1)
        return total, local + completeness


def moments(plan, embedding):
    if plan.rule == "weighted_without_replacement":
        raise ValueError("Weighted fixed-count has no uniform inclusion covariance")
    if plan.ids.shape[-1] > 128:
        raise ValueError("Use exact draws or a declared top-k support for large vocabularies")
    anchor = embedding[plan.state.tokens].float()
    base = embedding[plan.base].float()
    lexical_event = plan.config.family in {"future_completion", "categorical_replacement"}
    ids = plan.ids if lexical_event else torch.full_like(plan.ids[:, :1], plan.state.mask_id)
    p = plan.probs if lexical_event else torch.ones_like(plan.probs[:, :1])
    vectors = embedding[ids].float()
    lexical_mean = (vectors * p[..., None]).sum(-2)
    q = torch.zeros(len(anchor), device=anchor.device)
    q[plan.active] = plan.rates
    delta = torch.zeros_like(anchor)
    delta[plan.active] = lexical_mean - base[plan.active]
    lexical = anchor.new_zeros((len(anchor), p.shape[-1], anchor.shape[-1]))
    lexical[plan.active] = (vectors - lexical_mean[:, None, :]) * (plan.rates[:, None] * p).sqrt()[..., None]
    completion = (q * (1 - q)).sqrt()[:, None] * delta
    return Moments(anchor, base + q[:, None] * delta, lexical, completion, delta, q, plan.active,
                   plan.rule == "uniform_without_replacement")


def fixed_count_cross(n, k):
    if not 0 <= k <= n or n < 1:
        raise ValueError("Expected 0 <= k <= n and n >= 1")
    q = k / n
    return -q * (1 - q) / (n - 1) if n > 1 else 0.


def directional(function, center, vector):
    with torch.inference_mode(False), torch.no_grad():
        return torch.func.jvp(function, (center.clone(),), (vector.to(center).clone(),))[1]


def input_gradients(function, center, *, parameters=()):
    if any(p.requires_grad for p in parameters):
        raise ValueError("VJP requires fully frozen model parameters")
    with torch.inference_mode(False), torch.enable_grad():
        x = center.detach().clone().requires_grad_()
        values = function(x).reshape(-1)
        gradients = [
            torch.autograd.grad(value, x, retain_graph=i + 1 < len(values))[0].detach()
            for i, value in enumerate(values)
        ]
    return torch.stack(gradients)


def margin_fn(logits, positions, a, b):
    return logits[..., positions, a] - logits[..., positions, b]


def covariance_validation(function, anchor, samples, *, center=None):
    """Reference samples and tangent directions share exactly the same centered input draws."""
    if len(samples) < 2:
        raise ValueError("Matched covariance validation needs >= 2 samples")
    sample_mean = samples.float().mean(0).to(anchor)
    center = sample_mean if center is None else center
    deviations = samples.float() - sample_mean.float()
    linear = torch.stack([directional(function, center, v).float() for v in deviations])
    reference = torch.stack([function(x).detach().float() for x in samples])
    variance = linear.var(0, unbiased=False)
    mc_variance = reference.var(0, unbiased=False)
    shift = directional(function, anchor, sample_mean.float() - anchor.float())
    linear_mean = function(anchor).detach().float() + shift.float()
    return {
        "actual_variance": mc_variance,
        "linearized_variance": variance,
        "empirical_mean": reference.mean(0),
        "linearized_mean": linear_mean,
        "mean_shift": shift,
        "empirical_flip": reference.lt(0).float().mean(0),
        "metrics": fidelity(variance, mc_variance),
        "jvp_count": len(samples) + 1,
        "nonlinear_rows": len(samples),
    }


def residual_diagnostics(branch, center, deviations):
    """Independent-addition, empirical covariance and joint tangent on identical vectors."""
    tangent = torch.stack([directional(branch, center, v).float() for v in deviations])
    eps = deviations.float()
    centered = eps - eps.mean(0)
    t = tangent - tangent.mean(0)
    joint = (centered + t).square().mean(0)
    independent = centered.square().mean(0) + t.square().mean(0)
    cross = 2 * (centered * t).mean(0)
    return independent, cross, joint


def residual_hutchinson(branch, center, diagonal, count, generator):
    if count < 1 or (diagonal < 0).any():
        raise ValueError("Invalid covariance estimator inputs")
    jac_diag, joint = [], []
    for _ in range(count):
        sign = torch.randint(2, center.shape, device=center.device, generator=generator) * 2 - 1
        jac_diag.append(sign * directional(branch, center, sign).float())
        direction = sign * diagonal.sqrt()
        joint.append((direction + directional(branch, center, direction).float()).square())
    return torch.stack(jac_diag).mean(0), torch.stack(joint).mean(0)


def decision_controls(margin, directional_variance, isotropic_variance, mc_variance, generator,
                      *, token_scale_only=None, eps=1e-8):
    base = {
        "directional": directional_variance,
        "constant": directional_variance.mean().expand_as(directional_variance),
        "shuffled": directional_variance[torch.randperm(len(margin), device=margin.device, generator=generator)],
        "isotropic": isotropic_variance,
        "token_scale_only": isotropic_variance if token_scale_only is None else token_scale_only,
        "matched_mc": mc_variance,
    }
    if any((value < 0).any() for value in base.values()):
        raise ValueError("Negative variance in a decision control")
    return {(name, beta): -margin / (variance.sqrt() + eps).pow(beta)
            for name, variance in base.items() for beta in (0., .1, .25, .5, .75, 1.)}


def latent_noise(center, *, scale, generator, diagonal=None, factors=None):
    if scale < 0 or (diagonal is None) == (factors is None):
        raise ValueError("Specify one nonnegative covariance noise law")
    if diagonal is not None:
        if diagonal.shape != center.shape or (diagonal < 0).any():
            raise ValueError("Invalid diagonal covariance")
        noise = torch.randn(center.shape, device=center.device, generator=generator) * diagonal.sqrt()
    else:
        if factors.shape[1:] != center.shape or not len(factors):
            raise ValueError("Covariance factors must have shape [rank, *center.shape]")
        coeff = torch.randn(len(factors), device=center.device, generator=generator, dtype=factors.dtype)
        noise = torch.tensordot(coeff, factors, dims=1)
    return (center + scale * noise).to(center)


def pass_at_k(n, correct, k):
    from math import comb
    if not (0 <= correct <= n and 1 <= k <= n):
        raise ValueError("Pass@k requires 1 <= k <= n and 0 <= correct <= n")
    return 1 - comb(n - correct, k) / comb(n, k)
