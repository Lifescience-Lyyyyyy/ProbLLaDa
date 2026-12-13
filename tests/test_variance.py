import pytest
import torch
import torch.nn.functional as F
from torch.func import jacrev

from probllada import variance as ops
from probllada.candidates import Moments, candidates


def diagonal(function, mean, variance):
    return jacrev(function)(mean).square() @ variance


def test_diagonal_operators():
    mean = torch.tensor([0.4, -1.3, 0.7, 0.2], dtype=torch.float64)
    var = torch.tensor([0.01, 0.03, 0.007, 0.014], dtype=mean.dtype)
    weight = torch.tensor([1.2, -1.4, 0.8, 2.], dtype=mean.dtype)
    matrix = weight[:, None] + mean[None, :]
    eps = 1e-5
    angle = torch.tensor([0.2, 0.6, 0.2, 0.6], dtype=mean.dtype)

    def rms(x):
        return x * weight * (x.square().mean() + eps).rsqrt()

    def rot(x):
        return x * angle.cos() + torch.cat((-x[2:], x[:2])) * angle.sin()

    refs = [
        (lambda x: matrix @ x, lambda v: ops.linear(v, matrix)),
        (F.silu, lambda v: ops.silu(mean, v)),
        (rms, lambda v: ops.rms_norm(mean, v, weight, eps)),
        (rot, lambda v: ops.rope(v, angle.cos(), angle.sin())),
        (lambda x: x.softmax(-1), lambda v: ops.softmax(mean.softmax(-1), v)),
        (lambda x: F.silu(matrix @ x) * (matrix.T @ x),
         lambda v: ops.gated_mlp(v, matrix @ mean, matrix.T @ mean, matrix, matrix.T, covariance=True)),
    ]
    for function, analytical in refs:
        torch.testing.assert_close(analytical(var), diagonal(function, mean, var))
        torch.testing.assert_close(analytical(var * 0), var * 0)
    with pytest.raises(FloatingPointError):
        ops.check(torch.tensor([0., -0.01]))


def test_attention_stages_and_mask():
    q = torch.tensor([[1., -0.5], [0.1, 0.3]], dtype=torch.float64)
    k, v = q + 0.2, q * 0.8
    uq, uk, uv = q.abs() * .01, k.abs() * .02, v.abs() * .03
    flat = torch.cat((q.flatten(), k.flatten()))
    ref = diagonal(lambda xy: (xy[:4].reshape(2, 2) @ xy[4:].reshape(2, 2).T / 2**.5).flatten(),
                   flat, torch.cat((uq.flatten(), uk.flatten())))
    torch.testing.assert_close(ops.attention_scores(q, k, uq, uk).flatten(), ref)
    mask = torch.tensor([[True, False], [False, False]])
    result = ops.attention(q, k, v, uq, uk, uv, mask, query_chunk=1)
    torch.testing.assert_close(result, torch.stack((uv[0], uv[0] * 0)))


def test_small_monte_carlo():
    mean = torch.tensor([0.3, -0.5, 0.6], dtype=torch.float64)
    draws = torch.randn(1024, 3, generator=torch.Generator().manual_seed(42), dtype=mean.dtype)
    for scale in (0.001, 0.003, 0.01):
        var = torch.full_like(mean, scale ** 2)
        empirical = F.silu(mean + var.sqrt() * draws).var(dim=0)
        torch.testing.assert_close(ops.silu(mean, var), empirical, rtol=0.13, atol=0)


def test_candidate_reproducibility_and_moments():
    tokens = torch.tensor([[5, 9, 1, 9, 2]])
    prediction = torch.tensor([[6, 7, 8, 3, 4]])
    editable = torch.tensor([[False, True, True, False, False]])
    first = list(candidates(tokens, prediction, editable, 9, generator=torch.Generator().manual_seed(4)))
    second = list(candidates(tokens, prediction, editable, 9, generator=torch.Generator().manual_seed(4)))
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b)
        torch.testing.assert_close(a[~editable], tokens[~editable])
    stats = Moments()
    for candidate in first:
        stats.update(candidate)
    torch.testing.assert_close(stats.variance(), torch.stack(first).float().var(dim=0))
