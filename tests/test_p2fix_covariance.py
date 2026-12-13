import pytest
import torch

from probllada.p2fix.operators import composite_attention, composite_values, probabilities, swiglu
from probllada.p2fix.tangent import directional


@pytest.mark.parametrize("shape", ["constant", "single", "uniform", "concentrated", "zero_score", "zero_value"])
def test_composite_matches_centered_reference(shape):
    vals = torch.tensor([[[[2., 3.], [-2., 0.], [7., -2.]]]], dtype=torch.float64)
    prob = torch.tensor([[[[0.2, 0.3, 0.5], [0.5, 0.4, 0.1]]]], dtype=torch.float64)
    us, uv = torch.ones_like(prob), torch.full_like(vals, 0.2)
    if shape == "constant":
        vals[:] = 2.
        uv.zero_()
    if shape == "single":
        prob, us, vals, uv = torch.ones_like(prob[..., :1]), us[..., :1], vals[..., :1, :], uv[..., :1, :]
    if shape == "uniform":
        prob[:] = 1 / 3
    if shape == "concentrated":
        prob[:] = torch.tensor([1.e-10, 1 - 2.e-10, 1.e-10], dtype=prob.dtype)
    if shape == "zero_score":
        us.zero_()
    if shape == "zero_value":
        uv.zero_()
    out = prob @ vals
    reference = prob.square() @ uv + ((prob.square() * us)[..., None] *
                                      (vals.unsqueeze(-3) - out.unsqueeze(-2)).square()).sum(dim=-2)
    torch.testing.assert_close(composite_values(prob, vals, us, uv), reference)


def test_composite_padding_and_bidirectionality():
    q = torch.ones((1, 1, 3, 2), dtype=torch.float64)
    bias = torch.tensor([[[[False, True, False], [True, True, False], [False, False, False]]]])
    a = probabilities(q, q, bias)
    assert a[0, 0, 0, 1] == 1
    assert a[0, 0, :, 2].count_nonzero() == 0
    variance = composite_attention(q, q, q, q, q, q, bias, query_chunk=1)
    torch.testing.assert_close(variance[0, 0, 0], torch.ones_like(q[0, 0, 0]))
    assert variance[0, 0, -1].count_nonzero() == 0


def test_swiglu_and_projected_tangent_match_exact_tiny_jacobian():
    rng = torch.Generator().manual_seed(11)
    x = torch.randn(5, dtype=torch.float64, generator=rng)
    w, z = [torch.randn((4, 5), dtype=x.dtype, generator=rng) for _ in range(2)]
    u = x.abs() + 0.1
    def model(value):
        return torch.nn.functional.silu(w @ value) * (z @ value)
    jac = torch.func.jacrev(model)(x)
    exact = jac.square() @ u
    for mode in ("joint", "efficient"):
        torch.testing.assert_close(swiglu(u, w @ x, z @ x, w, z, mode), exact)
    g = torch.tensor([1., 0., -1., 0.], dtype=x.dtype)
    tangent, mode = directional(model, x, u.sqrt(), backend="math_sdpa_jvp")
    assert mode == "math_sdpa_jvp"
    torch.testing.assert_close(g.float() @ tangent, (g @ jac @ u.sqrt()).float())
