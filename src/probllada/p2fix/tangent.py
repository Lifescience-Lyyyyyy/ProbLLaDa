"""Randomized diagonal and projected covariance from native suffix derivatives."""

import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def directional(function, mean, vector, *, epsilon=0.03, backend=None):
    # Forward-mode AD is disabled by inference_mode even when no gradients are stored.
    with torch.inference_mode(False), torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        mean = mean.clone()
        vector = vector.to(mean.dtype).clone()
        if backend != "central_fd":
            try:
                _, value = torch.func.jvp(function, (mean,), (vector,))
                return value.float(), "math_sdpa_jvp"
            except (NotImplementedError, RuntimeError) as exc:
                if "out of memory" in str(exc).lower() or backend == "math_sdpa_jvp":
                    raise
        plus, minus = function(mean + epsilon * vector), function(mean - epsilon * vector)
        return (plus.float() - minus.float()) / (2 * epsilon), "central_fd"


def suffix(backbone, depth, value, bias=None):
    for block in backbone.blocks[depth:]:
        value = block(value, attention_bias=bias, use_cache=False)[0]
    return backbone.ln_f(value)


def noise(shape, generator, device, kind):
    if kind == "gaussian":
        return torch.randn(shape, device=device, generator=generator)
    return torch.randint(0, 2, shape, device=device, generator=generator).float() * 2 - 1


def probes(mean, generator, kind, *, variance=None, token_factors=None, sample_factors=None):
    if variance is not None:
        return variance.sqrt() * noise(mean.shape, generator, mean.device, kind)
    if token_factors is not None:
        eps = noise(token_factors.shape[:-1], generator, mean.device, kind)
        return (token_factors * eps[..., None]).sum(dim=-2)
    eps = noise((len(sample_factors),), generator, mean.device, kind)
    return (sample_factors * eps[:, None, None]).sum(dim=0)


def estimate(function, mean, emit, counts, *, seed, kind, targets=None, directions=None, epsilon=0.03):
    if mean.is_cuda:
        torch.cuda.synchronize(mean.device)
    start = time.perf_counter()
    rng = torch.Generator(device=mean.device).manual_seed(seed)
    covariance = torch.zeros_like(mean, dtype=torch.float32)
    projected = None if directions is None else torch.zeros_like(directions[..., 0])
    seen, mode, output = 0, None, {}
    for count in counts:
        while seen < count:
            vector = emit(rng, kind)
            tangent, mode = directional(function, mean, vector, epsilon=epsilon, backend=mode)
            covariance.add_(tangent.square())
            if projected is not None:
                signal = (directions * tangent[0, targets, None]).sum(dim=-1)
                projected.add_(signal.square())
            seen += 1
        if mean.is_cuda:
            torch.cuda.synchronize(mean.device)
        output[count] = covariance / seen, None if projected is None else projected / seen, time.perf_counter() - start
    return output, mode
