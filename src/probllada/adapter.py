"""Uncertainty side path over the pinned native LLaDA forward pass."""

from contextlib import ExitStack

import torch

from . import variance as ops
from .candidates import Moments, candidates


class _BoundaryReached(Exception):
    pass


class Adapter:
    def __init__(self, model, *, covariance=False, boundary_ratio=0.25):
        self.model = model
        config = model.model.config
        if (config.block_type, config.block_group_size, config.layer_norm_type, config.activation_type) != (
            "llama", 1, "rms", "silu"
        ) or config.alibi or config.flash_attention or model.training:
            raise ValueError("Adapter requires the audited LLaDA Instruct block in eval mode")
        if not 0 <= boundary_ratio < 1:
            raise ValueError("Boundary ratio must be in [0, 1)")
        self.transformer = model.model.transformer
        self.blocks = self.transformer.blocks
        self.boundary = int(len(self.blocks) * boundary_ratio)
        self.covariance = covariance

    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    @property
    def device(self):
        return self.model.device

    @property
    def config(self):
        return self.model.config

    def hidden(self, tokens, *, final=False, attention_mask=None, boundary_input=None):
        hidden = None

        def stop(_module, inputs, output=None):
            nonlocal hidden
            hidden = output if final else inputs[0]
            raise _BoundaryReached

        handle = (self.transformer.ln_f.register_forward_hook(stop) if final
                  else self.blocks[self.boundary].register_forward_pre_hook(stop))
        inject = None
        if boundary_input is not None:
            if not final:
                raise ValueError("A boundary perturbation requires final hidden states")
            inject = self.blocks[self.boundary].register_forward_pre_hook(
                lambda _module, args: (boundary_input, *args[1:])
            )
        try:
            self.model(tokens, attention_mask=attention_mask, use_cache=False)
        except _BoundaryReached:
            return hidden
        finally:
            handle.remove()
            if inject is not None:
                inject.remove()
        raise RuntimeError("Native model never reached the configured boundary")

    def _block_variance(self, block, mean, variance, bias, captured):
        def norm(x, u, module):
            return ops.rms_norm(x, u, module.weight, module.eps)

        def heads(x, count):
            return x.unflatten(-1, (count, -1)).transpose(1, 2)

        config = block.config
        normed = norm(mean, variance, block.attn_norm)
        q, k, v = (captured[name] for name in ("q_proj", "k_proj", "v_proj"))
        uq, uk, uv = (ops.linear(normed, getattr(block, name).weight)
                      for name in ("q_proj", "k_proj", "v_proj"))
        if block.q_norm is not None:
            uq, uk = norm(q, uq, block.q_norm), norm(k, uk, block.k_norm)
            q, k = block.q_norm(q).to(k.dtype), block.k_norm(k).to(k.dtype)
        q, uq = (heads(x, config.n_heads) for x in (q, uq))
        k, v, uk, uv = (heads(x, config.effective_n_kv_heads) for x in (k, v, uk, uv))
        if config.rope:
            q, k = block.rotary_emb(q, k)
            sin, cos = block.rotary_emb.get_rotary_embedding(k.shape[-2], k.device)
            if not config.rope_full_precision:
                sin, cos = sin.to(q.dtype), cos.to(q.dtype)
            uq, uk = ops.rope(uq, cos, sin), ops.rope(uk, cos, sin)
        repeats = config.n_heads // config.effective_n_kv_heads
        if repeats > 1:
            k, v, uk, uv = (x.repeat_interleave(repeats, dim=1) for x in (k, v, uk, uv))
        if bias is not None:
            bias = block._cast_attn_bias(bias[..., :q.shape[-2], :k.shape[-2]], k.dtype)
        att = ops.attention(q, k, v, uq, uk, uv, bias)
        residual = variance + ops.linear(att.transpose(1, 2).flatten(2), block.attn_out.weight)
        ff = norm(captured["ff_norm"], residual, block.ff_norm)
        gated = ops.gated_mlp(ff, captured["ff_proj"], captured["up_proj"],
                              block.ff_proj.weight, block.up_proj.weight, covariance=self.covariance)
        return ops.check(residual + ops.linear(gated, block.ff_out.weight), "block variance")

    @torch.inference_mode()
    def propagate(self, tokens, variance, *, attention_mask=None):
        ops.check(variance, "boundary variance")
        captured, layer_scores = {}, []

        def save(key):
            def hook(_module, inputs, output):
                captured[key] = inputs[0] if key == "ff_norm" else output
            return hook

        def step(block, args, kwargs, _output):
            nonlocal variance
            variance = self._block_variance(block, args[0], variance, kwargs.get("attention_bias"), captured)
            layer_scores.append(variance.sqrt().mean(-1).cpu())
            captured.clear()

        def final(module, args, _output):
            nonlocal variance
            variance = ops.check(ops.rms_norm(args[0], variance, module.weight, module.eps),
                                 "final RMSNorm variance")

        with ExitStack() as hooks:
            for block in self.blocks[self.boundary:]:
                for name in ("q_proj", "k_proj", "v_proj", "ff_norm", "ff_proj", "up_proj"):
                    hooks.callback(getattr(block, name).register_forward_hook(save(name)).remove)
                hooks.callback(block.register_forward_hook(step, with_kwargs=True).remove)
            hooks.callback(self.transformer.ln_f.register_forward_hook(final).remove)
            output = self.model(tokens, attention_mask=attention_mask, use_cache=False)
        return output, variance, layer_scores

    @torch.inference_mode()
    def analyse(self, tokens, prediction, editable, *, count=4, seed=42, tau=None, matched=False,
                attention_mask=None):
        if attention_mask is not None and (editable & ~attention_mask.bool()).any():
            raise ValueError("Padding positions cannot be editable")
        anchor = self.hidden(tokens, attention_mask=attention_mask)
        stats, final_stats = Moments(), Moments()
        rng = torch.Generator(device=tokens.device).manual_seed(seed)
        for candidate in candidates(tokens, prediction, editable, self.model.config.mask_token_id,
                                    count=count, tau=tau, generator=rng):
            stats.update(self.hidden(candidate, attention_mask=attention_mask))
            if matched:
                final_stats.update(self.hidden(candidate, final=True, attention_mask=attention_mask))
        boundary = stats.variance()
        output, propagated, layer_scores = self.propagate(tokens, boundary, attention_mask=attention_mask)
        return {
            "output": output, "boundary": boundary, "final": propagated, "layer_scores": layer_scores,
            "mean_mismatch": stats.mean - anchor.float(),
            "candidate_final": final_stats.variance() if matched else None,
        }
