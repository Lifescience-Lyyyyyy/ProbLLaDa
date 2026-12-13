"""First-order diagonal moment propagation for the audited LLaDA block."""

import torch
import torch.nn.functional as F


def check(variance, label="variance"):
    if not torch.isfinite(variance).all() or (variance < 0).any():
        raise FloatingPointError(f"{label} must be finite and nonnegative")
    return variance


def linear(variance, weight, chunk=1024):
    # Bound float32 squared-weight temporaries to a slice of the output channels.
    return torch.cat([F.linear(variance, part.to(variance.dtype).square())
                      for part in weight.split(chunk, dim=0)], dim=-1)


def silu_gradient(mean):
    sigmoid = mean.sigmoid()
    return sigmoid * (1 + mean * (1 - sigmoid))


def silu(mean, variance):
    return silu_gradient(mean).square() * variance


def rms_norm(mean, variance, weight, eps):
    mean = mean.to(variance.dtype)
    rms_sq = mean.square().mean(-1, keepdim=True) + eps
    leverage = mean.square() / (mean.shape[-1] * rms_sq)
    diagonal = leverage * variance
    others = diagonal.sum(-1, keepdim=True) - diagonal
    output = ((1 - leverage).square() * variance + leverage * others) / rms_sq
    return output if weight is None else output * weight.to(variance.dtype).square()


def rope(variance, cos, sin):
    first, second = variance.chunk(2, dim=-1)
    return cos.to(variance.dtype).square() * variance + sin.to(variance.dtype).square() * torch.cat(
        (second, first), dim=-1
    )


def gated_mlp(variance, gate, up, w_gate, w_up, *, covariance=False, chunk=256):
    scale_a = up.to(variance.dtype) * silu_gradient(gate.to(variance.dtype))
    scale_b = F.silu(gate.to(variance.dtype))
    if not covariance:
        return scale_a.square() * linear(variance, w_gate) + scale_b.square() * linear(variance, w_up)
    outputs = []
    for a, b, wa, wb in zip(scale_a.split(chunk, -1), scale_b.split(chunk, -1),
                           w_gate.split(chunk), w_up.split(chunk), strict=True):
        # Square the joint derivative to retain covariance without subtractive cancellation.
        jacobian = a.unsqueeze(-1) * wa.to(variance.dtype) + b.unsqueeze(-1) * wb.to(variance.dtype)
        outputs.append((jacobian.square() * variance.unsqueeze(-2)).sum(-1))
    return torch.cat(outputs, dim=-1)


def attention_scores(q, k, uq, uk):
    return (uq @ k.square().transpose(-1, -2) + q.square() @ uk.transpose(-1, -2)) / q.shape[-1]


def softmax(probabilities, variance):
    square = probabilities.square()
    diagonal = square * variance
    others = diagonal.sum(-1, keepdim=True) - diagonal
    return square * ((1 - probabilities).square() * variance + others)


def attention_values(probabilities, values, u_probabilities, u_values):
    return probabilities.square() @ u_values + u_probabilities @ values.square()


def attention(q, k, v, uq, uk, uv, bias=None, query_chunk=128):
    q, k, v = (tensor.to(uq.dtype) for tensor in (q, k, v))
    scale = q.shape[-1] ** -0.5
    outputs = []
    for start in range(0, q.shape[-2], query_chunk):
        queries = slice(start, start + query_chunk)
        scores = q[..., queries, :] @ k.transpose(-1, -2) * scale
        if bias is not None:
            local_bias = bias[..., queries, :] if bias.shape[-2] != 1 else bias
            if bias.dtype == torch.bool:
                scores = scores.masked_fill(~local_bias, -torch.inf)
            else:
                blocked = (local_bias == torch.finfo(local_bias.dtype).min) | local_bias.isneginf()
                scores = (scores + local_bias).masked_fill(blocked, -torch.inf)
        empty = scores.isneginf().all(-1, keepdim=True)
        probabilities = scores.masked_fill(empty, 0).softmax(-1).masked_fill(empty, 0)
        score_var = attention_scores(q[..., queries, :], k, uq[..., queries, :], uk)
        outputs.append(attention_values(probabilities, v, softmax(probabilities, score_var), uv))
    return torch.cat(outputs, dim=-2)
