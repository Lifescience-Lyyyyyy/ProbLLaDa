import torch

from scripts.run_gpu import masked_metrics


def test_risk_coverage_keeps_lowest_uncertainty_tokens():
    scores = torch.tensor([0.2, 0.9, 0.1, 0.8])
    errors = torch.tensor([False, True, False, True])
    result = masked_metrics(errors, scores)
    assert result["auroc"] == 1
    assert result["risk_coverage"] == [[0.25, 0.0], [0.5, 0.0], [0.75, 1 / 3], [1.0, 0.5]]
    assert masked_metrics(torch.ones_like(errors), scores)["risk_coverage"][0] == [0.25, 1.0]
