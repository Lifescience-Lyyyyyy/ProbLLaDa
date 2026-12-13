"""Local covariance repairs that leave the native deterministic path untouched."""

import torch
import torch.nn.functional as F

from probllada import variance as v


def rounded_nonnegative(value, magnitude, diagnostics, operator):
    tolerance = 64 * torch.finfo(value.dtype).eps * magnitude
    if not value.isfinite().all() or (value < -tolerance).any():
        raise FloatingPointError(f"{operator} exceeded its roundoff tolerance")
    if diagnostics is not None:
        diagnostics[operator] = diagnostics.get(operator, 0) + int((value < 0).sum())
    return value.clamp_min(0)


def swiglu(variance, gate, up, w_gate, w_up, mode, diagnostics=None):
    if mode != "efficient":
        return v.gated_mlp(variance, gate, up, w_gate, w_up, covariance=mode == "joint")
    a = up.to(variance.dtype) * v.silu_gradient(gate.to(variance.dtype))
    b = F.silu(gate.to(variance.dtype))
    cross = torch.cat([F.linear(variance, wa.to(variance.dtype) * wb.to(variance.dtype))
                       for wa, wb in zip(w_gate.split(1024), w_up.split(1024), strict=True)], dim=-1)
    left = a.square() * v.linear(variance, w_gate)
    right = b.square() * v.linear(variance, w_up)
    covariance = 2 * a * b * cross
    return rounded_nonnegative(left + right + covariance, left + right + covariance.abs(), diagnostics, "swiglu")


def composite_values(probabilities, values, score_variance, value_variance, diagnostics=None):
    # Center on a shared value before expansion. Constant values then give exact zero.
    square = probabilities.square()
    centered = values - values[..., :1, :]
    output = probabilities @ centered
    weights = square * score_variance
    first = weights @ centered.square()
    middle = 2 * output * (weights @ centered)
    last = output.square() * weights.sum(dim=-1, keepdim=True)
    scores = rounded_nonnegative(first - middle + last, first + middle.abs() + last,
                                 diagnostics, "composite_attention")
    return square @ value_variance + scores


def probabilities(q, k, bias):
    scores = q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5
    if bias is not None:
        if bias.dtype == torch.bool:
            scores = scores.masked_fill(~bias, -torch.inf)
        else:
            blocked = bias.isneginf() | bias.eq(torch.finfo(bias.dtype).min)
            scores = (scores + bias).masked_fill(blocked, -torch.inf)
    empty = scores.isneginf().all(dim=-1, keepdim=True)
    return scores.masked_fill(empty, 0).softmax(dim=-1).masked_fill(empty, 0)


def composite_attention(q, k, val, uq, uk, uv, bias, diagnostics=None, query_chunk=64):
    q, k, val = [tensor.to(uq.dtype) for tensor in (q, k, val)]
    result = []
    for start in range(0, q.shape[-2], query_chunk):
        cut = slice(start, start + query_chunk)
        local_bias = bias[..., cut, :] if bias is not None and bias.shape[-2] != 1 else bias
        q_part = q[..., cut, :]
        a = probabilities(q_part, k, local_bias)
        score_variance = v.attention_scores(q_part, k, uq[..., cut, :], uk)
        result.append(composite_values(a, val, score_variance, uv, diagnostics))
    return torch.cat(result, dim=-2)


def heads(x, count):
    return x.unflatten(-1, (count, -1)).transpose(1, 2)


def projected_heads(block, q, k, value, uq=None, uk=None, uv=None):
    config = block.config
    if block.q_norm is not None:
        if uq is not None:
            uq = v.rms_norm(q, uq, block.q_norm.weight, block.q_norm.eps)
            uk = v.rms_norm(k, uk, block.k_norm.weight, block.k_norm.eps)
        q, k = block.q_norm(q).to(k.dtype), block.k_norm(k).to(k.dtype)
    q = heads(q, config.n_heads)
    k, value = [heads(item, config.effective_n_kv_heads) for item in (k, value)]
    if uq is not None:
        uq = heads(uq, config.n_heads)
        uk, uv = [heads(item, config.effective_n_kv_heads) for item in (uk, uv)]
    if config.rope:
        q, k = block.rotary_emb(q, k)
        if uq is not None:
            sin, cos = block.rotary_emb.get_rotary_embedding(k.shape[-2], k.device)
            if not config.rope_full_precision:
                sin, cos = sin.to(q.dtype), cos.to(q.dtype)
            uq, uk = v.rope(uq, cos, sin), v.rope(uk, cos, sin)
    repeats = config.n_heads // config.effective_n_kv_heads
    if repeats > 1:
        k, value = [item.repeat_interleave(repeats, dim=1) for item in (k, value)]
        if uq is not None:
            uk, uv = [item.repeat_interleave(repeats, dim=1) for item in (uk, uv)]
    return q, k, value, uq, uk, uv


def block_moments(block, captured, variance, composite, mlp, rounding, *, covariances=None):
    h = captured["input"]
    x = v.rms_norm(h, variance, block.attn_norm.weight, block.attn_norm.eps)
    q, k, val = [captured[name] for name in ("q_proj", "k_proj", "v_proj")]
    uq, uk, uv = [v.linear(x, getattr(block, name).weight) for name in ("q_proj", "k_proj", "v_proj")]
    q, k, val, uq, uk, uv = projected_heads(block, q, k, val, uq, uk, uv)
    bias = captured["bias"]
    if bias is not None:
        bias = block._cast_attn_bias(bias, k.dtype)
    att = (composite_attention(q, k, val, uq, uk, uv, bias, rounding) if composite
           else v.attention(q, k, val, uq, uk, uv, bias))
    attention_branch = v.linear(att.transpose(1, 2).flatten(2), block.attn_out.weight)
    residual = variance + attention_branch
    if covariances is not None:
        s = 2 * covariances[0]
        residual = rounded_nonnegative(residual + s, residual + s.abs(), rounding, "attention_residual")
    ff = v.rms_norm(captured["ff_norm"], residual, block.ff_norm.weight, block.ff_norm.eps)
    gated = swiglu(ff, captured["ff_proj"], captured["up_proj"], block.ff_proj.weight, block.up_proj.weight,
                   mlp, rounding)
    mlp_branch = v.linear(gated, block.ff_out.weight)
    result = residual + mlp_branch
    if covariances is not None:
        s = 2 * covariances[1]
        result = rounded_nonnegative(result + s, result + s.abs(), rounding, "mlp_residual")
    return v.check(result)
