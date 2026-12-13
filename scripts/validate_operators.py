"""Write small FP64 Jacobian and Monte Carlo comparisons to the data disk."""

import argparse
import csv

import torch
import torch.nn.functional as F
from torch.func import jacrev

from probllada import variance as ops
from probllada.assets import LOGS


def measures(actual, expected):
    difference = actual - expected
    return {"mean_abs_error": difference.abs().mean().item(),
            "relative_l2": (difference.norm() / expected.norm().clamp_min(1e-30)).item(),
            "variance_scale_ratio": (actual.sum() / expected.sum().clamp_min(1e-30)).item()}


def write_csv(name, rows):
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true")
    args = parser.parse_args()
    count, seeds = (8192, (42, 43, 44)) if args.extended else (1024, (42,))
    mean = torch.tensor([0.4, -0.7, 0.8, 0.2], dtype=torch.float64)
    weight = torch.tensor([1.2, 0.9, 0.6, 1.5], dtype=mean.dtype)
    matrix = torch.arange(16, dtype=mean.dtype).reshape(4, 4) / 15 - 0.4
    angle = torch.tensor([0.2, 0.6, 0.2, 0.6], dtype=mean.dtype)
    a, b = matrix @ mean, matrix.T @ mean
    eps = 1e-5
    operators = [
        ("linear", lambda x: x @ matrix.T, lambda u: ops.linear(u, matrix), True),
        ("silu", F.silu, lambda u: ops.silu(mean, u), True),
        ("rmsnorm", lambda x: x * weight * (x.square().mean(-1, keepdim=True) + eps).rsqrt(),
         lambda u: ops.rms_norm(mean, u, weight, eps), True),
        ("rope", lambda x: x * angle.cos() + torch.cat((-x[..., 2:], x[..., :2]), -1) * angle.sin(),
         lambda u: ops.rope(u, angle.cos(), angle.sin()), True),
        ("softmax", lambda x: x.softmax(-1), lambda u: ops.softmax(mean.softmax(-1), u), True),
        ("gated_independent", lambda x: F.silu(x @ matrix.T) * (x @ matrix),
         lambda u: ops.gated_mlp(u, a, b, matrix, matrix.T), False),
        ("gated_joint", lambda x: F.silu(x @ matrix.T) * (x @ matrix),
         lambda u: ops.gated_mlp(u, a, b, matrix, matrix.T, covariance=True), True),
        ("residual_independent", lambda x: x + F.silu(x @ matrix.T),
         lambda u: u + ops.silu(a, ops.linear(u, matrix)), False),
    ]
    jacobian_rows, mc_rows = [], []
    for name, deterministic, analytical, exact in operators:
        derivative = jacrev(deterministic)(mean)
        for scale in (0.001, 0.003, 0.01):
            var = torch.full_like(mean, scale ** 2)
            estimate = ops.check(analytical(var), name)
            covariance = (derivative * var) @ derivative.T
            diagonal = covariance.diagonal()
            if exact:
                torch.testing.assert_close(estimate, diagonal)
            jacobian_rows.append({"operator": name, "scale": scale, "exact": exact, **measures(estimate, diagonal)})
            for seed in seeds:
                rng = torch.Generator().manual_seed(seed)
                perturbed = mean + var.sqrt() * torch.randn((count, mean.numel()), generator=rng, dtype=mean.dtype)
                empirical = deterministic(perturbed).var(dim=0)
                mc_rows.append({"operator": name, "scale": scale, "seed": seed, "samples": count,
                                **measures(estimate, empirical)})
    write_csv("operator_jacobian_validation.csv", jacobian_rows)
    write_csv("operator_mc_validation.csv", mc_rows)
    print(f"Saved {len(jacobian_rows)} Jacobian and {len(mc_rows)} Monte Carlo comparisons in {LOGS}")


if __name__ == "__main__":
    main()
