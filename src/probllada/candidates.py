"""Discrete corruption and online sample variance for the LLaDA boundary."""

import torch


def candidates(tokens, prediction, editable, mask_id, *, count=4, tau=None, generator):
    if tokens.shape != prediction.shape or tokens.shape != editable.shape or editable.dtype != torch.bool:
        raise ValueError("Tokens, predictions and Boolean editable positions must have equal shapes")
    if count < 2 or not editable.any():
        raise ValueError("Need at least two candidates and one editable position")
    masked = (tokens == mask_id) & editable
    if tau is None:
        tau = (masked.sum() / editable.sum()).clamp(0.1, 0.9).item()
    if not 0 <= tau <= 1:
        raise ValueError("Tau must be in [0, 1]")
    clean = torch.where(masked, prediction, tokens)
    for _ in range(count):
        corruption = torch.rand(tokens.shape, device=tokens.device, generator=generator) < tau
        yield clean.masked_fill(editable & corruption, mask_id)


class Moments:
    def __init__(self):
        self.count = 0
        self.mean = self.m2 = None

    def update(self, value):
        value = value.float()
        self.count += 1
        if self.count == 1:
            self.mean, self.m2 = value.clone(), torch.zeros_like(value)
            return
        delta = value - self.mean
        self.mean.add_(delta / self.count)
        self.m2.add_(delta.square(), alpha=(self.count - 1) / self.count)

    def variance(self):
        if self.count < 2:
            raise ValueError("Sample variance needs at least two candidates")
        return self.m2 / (self.count - 1)
