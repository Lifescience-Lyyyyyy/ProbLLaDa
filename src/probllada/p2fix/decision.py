"""Decision risks from fixed native LM-head competitors."""

import torch


def pair_variance(weight, ids, variance):
    rows = weight[ids].float()
    difference = rows[:, :1] - rows[:, 1:]
    return (difference.square() * variance.float()[:, None]).sum(dim=-1), difference


def gaussian_flip(margin, variance):
    positive = variance > 0
    z = -margin / variance.clamp_min(torch.finfo(variance.dtype).tiny).sqrt()
    return torch.where(positive, torch.special.ndtr(z), margin.lt(0).to(variance.dtype))


def risks(margins, variances, directions, *, components=None, final_shift=None, joint_seed=None):
    risk = gaussian_flip(margins, variances)
    pair = variances[:, 0]
    margin = margins[:, 0]
    measures = {
        "raw_decision_variance": pair,
        "decision_sd": pair.sqrt(),
        "standardized_margin_risk": risk[:, 0],
        "cantelli": torch.where(margin > 0, pair / (pair + margin.square()).clamp_min(1e-12),
                                torch.ones_like(pair)),
    }
    for k in (2, 4, 8, 16):
        if k - 1 <= risk.shape[-1]:
            group = risk[:, :k - 1]
            measures[f"gaussian_top{k}_max"] = group.max(dim=-1).values
            measures[f"gaussian_top{k}_sum"] = group.sum(dim=-1).clamp_max(1)
    if final_shift is not None:
        shift = (directions * final_shift[:, None]).sum(dim=-1)
        measures["shift_aware_gaussian_risk"] = gaussian_flip(margins + shift, variances)[:, 0]
    if components is not None:
        decision_vars = {}
        for name, component in components.items():
            component = (directions[:, 0].square() * component.float()).sum(dim=-1)
            decision_vars[name] = component
            measures[f"{name}_decision_variance"] = component
            measures[f"{name}_decision_risk"] = gaussian_flip(margin, component)
        if {"lexical", "corruption"} <= decision_vars.keys():
            measures["corruption_share"] = (decision_vars["corruption"] /
                                            (decision_vars["lexical"] + decision_vars["corruption"]).clamp_min(1e-12))
    if joint_seed is not None:
        u, seed = joint_seed
        scaled = directions * u.clamp_min(0).sqrt()[:, None]
        cov = scaled @ scaled.transpose(-1, -2)
        eigenvalues, eigenvectors = torch.linalg.eigh(cov)
        factor = eigenvectors * eigenvalues.clamp_min(0).sqrt()[:, None]
        gen = torch.Generator(device=margins.device).manual_seed(seed)
        draws = torch.randn((*margins.shape, 256), generator=gen, device=margins.device, dtype=margins.dtype)
        measures["gaussian_joint_top16"] = ((factor @ draws + margins[..., None]) < 0).any(dim=1).float().mean(-1)
    return measures
