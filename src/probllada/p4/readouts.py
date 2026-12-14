"""Shared MC readouts from protected target logits."""

import torch

from probllada.p2fix.probes import entropy_of


class Readouts:
    def __init__(self, anchor_logits, anchor_ids=None):
        anchor_logits = anchor_logits.float()
        pair = anchor_logits.topk(2, dim=-1).indices
        self.a = pair[:, 0] if anchor_ids is None else anchor_ids
        self.b = torch.where(pair[:, 0].eq(self.a), pair[:, 1], pair[:, 0])
        self.anchor_probability = self._take(anchor_logits.softmax(-1), self.a)
        self.anchor_margin = self._take(anchor_logits, self.a) - self._take(anchor_logits, self.b)
        self.n = 0
        self.p_sum = torch.zeros_like(anchor_logits)
        self.votes = torch.zeros_like(anchor_logits, dtype=torch.long)
        self.top1 = []
        self.summary = []

    @staticmethod
    def _take(values, indices):
        ids = indices.expand(*values.shape[:-1]).unsqueeze(-1)
        return values.gather(-1, ids).squeeze(-1)

    def update(self, logits):
        logits = logits.float()
        p = logits.softmax(-1)
        maxp, top = p.max(-1)
        anchor = self._take(p, self.a)
        margin = self._take(logits, self.a) - self._take(logits, self.b)
        self.summary.append(torch.stack((anchor, margin, maxp, entropy_of(p)), dim=0))
        self.top1.append(top)
        self.p_sum += p.sum(0)
        self.votes.scatter_add_(1, top.T, torch.ones_like(top.T))
        self.n += len(logits)

    def result(self):
        if not self.n:
            raise ValueError("No evaluated candidates")
        anchor, margin, maxp, h = torch.cat(self.summary, dim=1)
        top = torch.cat(self.top1)
        p_mean = self.p_sum / self.n
        entropy = entropy_of(p_mean)
        return {
            "future_flip": top.ne(self.a).float().mean(0),
            "future_anchor_risk": 1 - anchor.mean(0),
            "future_support_gain": anchor.mean(0) - self.anchor_probability,
            "future_predictive_entropy": entropy,
            "future_mi": (entropy - h.mean(0)).clamp_min(0),
            "fixed_margin_variance": margin.var(0, unbiased=False),
            "expected_margin_shift": margin.mean(0) - self.anchor_margin,
            "negative_margin_shift": self.anchor_margin - margin.mean(0),
            "future_consensus_token": p_mean.argmax(-1),
            "variation_ratio": 1 - self.votes.amax(-1) / self.n,
            "candidate_agreement": ((self.votes * (self.votes - 1)).sum(-1) / (self.n * (self.n - 1))
                                    if self.n > 1 else torch.ones_like(self.anchor_probability)),
            "adaptation_value": (maxp - anchor).mean(0).clamp_min(0),
            "information_value": (maxp.mean(0) - p_mean.amax(-1)).clamp_min(0),
        }

    def candidate_margins(self):
        return torch.cat(self.summary, dim=1)[1]
