import numpy as np
import torch

from probllada.p2fix.generation import arithmetic_checks, mixed_ranks, numeric_answer, transfer_counts
from probllada.p2fix.statistics import Ranked, bootstrap
from probllada.p2fix.tangent import directional


def test_ties_and_paired_cluster_bootstrap():
    labels = [1, 0, 0, 1]
    assert Ranked(labels, [1, 1, 1, 1]).discrimination() == (0.5, 0.5)
    assert Ranked(labels, [1, 1, 1, 1]).metrics()["risk_at_25"] == 0.5
    assert Ranked([True, True], [0, 1]).discrimination() == (None, 1.0)
    rows = [{"state_id": str(i), "position": 0, "cluster": str(i // 2), "is_error": bool(y),
             "uncertainty_score": float(y)} for i, y in enumerate(labels)]
    baseline = {(row["state_id"], 0): row["uncertainty_score"] for row in rows}
    report = bootstrap(rows, baseline, 40, 2)
    assert report["clusters"] == 2 and report["delta_auroc_lo"] == report["delta_auroc_hi"] == 0
    assert np.isclose(report["auprc"], 1.0)


def test_official_budget_and_arithmetic_unknown():
    assert transfer_counts(10, 4) == [3, 3, 2, 2]
    assert numeric_answer("Reasoning 7. #### -1,004.0") == "-1004"
    assert [x["label"] for x in arithmetic_checks("2 + 3 = 5\n2 / 4 = 1\nThe story may be true.")] == [
        "verified", "arithmetic_error", "unknown"
    ]
    confidence = torch.tensor([0.9, 0.3, 0.5], dtype=torch.bfloat16)
    uncertainty = torch.tensor([0.3, 0.2, 0.8], dtype=torch.bfloat16)
    np.testing.assert_array_equal(mixed_ranks(confidence, uncertainty, 0.5), [0.25, 0.5, 0.75])


def test_tiny_attention_block_jvp():
    dtype = torch.float64
    mean = torch.tensor([[[0.3, 0.7], [-0.4, 0.1]]], dtype=dtype)
    direction = torch.tensor([[[0.1, 0.4], [0.1, -0.8]]], dtype=dtype)

    def block(x):
        z = torch.nn.functional.layer_norm(x, (2,))
        y = x + torch.nn.functional.scaled_dot_product_attention(z.unsqueeze(0), z.unsqueeze(0),
                                                                z.unsqueeze(0)).squeeze(0)
        return y + torch.nn.functional.silu(y) * z

    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        jacobian = torch.func.jacrev(block)(mean).reshape(4, 4)
    output, backend = directional(block, mean, direction, backend="math_sdpa_jvp")
    assert backend == "math_sdpa_jvp"
    torch.testing.assert_close(output.flatten(), (jacobian @ direction.flatten()).float())
