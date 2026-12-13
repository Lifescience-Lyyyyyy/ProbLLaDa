"""Shared-boundary sweeps, analytical variants, and operator-local GPU diagnostics."""

from contextlib import ExitStack

import torch

from probllada import variance as v
from . import operators, tangent
from .decision import pair_variance
from .probes import OnlineMoments, embedding_moments, lexical_support
from .recovery import decisions, synchronized_measure

VARIANTS = {"p0": (False, "independent"), "p1": (False, "efficient"),
            "p2": (True, "independent"), "p3": (True, "efficient"), "joint": (False, "joint")}


def depths(layers):
    return tuple(sorted({min(layers, layer) for layer in (0, 4, 8, 12, 16, 20, 24, 28, 30, 31, 32)}))


def trace(model, tokens, *, inject_depth=None, inject=None):
    backbone = model.model.transformer
    captures = [{} for _ in backbone.blocks]
    final = {}

    def block_hook(index):
        def save(_module, args, kwargs):
            captures[index].update(input=args[0], bias=kwargs.get("attention_bias"))
        return save

    def project_hook(index, name):
        def save(_module, args, out):
            captures[index][name] = args[0] if name == "ff_norm" else out
        return save

    def norm_hook(_module, args, output):
        final.update(input=args[0], output=output)

    with ExitStack() as stack:
        if inject is not None:
            block = backbone.ln_f if inject_depth == len(captures) else backbone.blocks[inject_depth]
            stack.callback(block.register_forward_pre_hook(
                lambda _module, args: (inject.to(args[0].dtype).unsqueeze(0), *args[1:])
            ).remove)
        for index, block in enumerate(backbone.blocks):
            stack.callback(block.register_forward_pre_hook(block_hook(index), with_kwargs=True).remove)
            for name in ("q_proj", "k_proj", "v_proj", "ff_norm", "ff_proj", "up_proj"):
                stack.callback(getattr(block, name).register_forward_hook(project_hook(index, name)).remove)
        stack.callback(backbone.ln_f.register_forward_hook(norm_hook).remove)
        logits = model(tokens[None], use_cache=False).logits[0]
    return backbone, captures, final, logits


def propagate(traced, start, variance, variant, checkpoints=(), *, stop=None):
    backbone, data, final, _ = traced
    end = len(data) if stop is None else stop
    composite, mlp = VARIANTS[variant]
    history, rounding = {}, {}
    for idx in range(start, end):
        variance = operators.block_moments(backbone.blocks[idx], data[idx], variance, composite, mlp, rounding)
        if idx + 1 in checkpoints:
            history[idx + 1] = variance[0]
    if stop is None:
        norm = backbone.ln_f
        variance = v.rms_norm(final["input"], variance, norm.weight, norm.eps)
    return variance, history, rounding


def correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    denom = a.norm() * b.norm()
    return ((a @ b) / denom).item() if denom > 0 else None


def ranks(value):
    score, order = value.sort(stable=True)
    _, counts = torch.unique_consecutive(score, return_counts=True)
    last = counts.cumsum(0)
    rank = (last - (counts - 1) * 0.5).repeat_interleave(counts)
    return torch.empty_like(value).scatter_(0, order, rank.to(value.dtype))


def fidelity(actual, expected):
    actual, expected = actual.float(), expected.float()
    epsilon = 1e-12
    token_a, token_e = actual.sum(dim=-1).flatten(), expected.sum(dim=-1).flatten()
    count = max(1, int(len(token_a) * 0.1))
    a, b = actual.flatten(), expected.flatten()
    stride = max(1, (len(a) + 8191) // 8192)
    use = token_e > 0
    return {
        "relative_l2": ((actual - expected).norm() / expected.norm().clamp_min(epsilon)).item(),
        "relative_l2_defined": bool(expected.count_nonzero()),
        "scale_ratio": (a.sum() / b.sum().clamp_min(epsilon)).item(),
        "coordinate_pearson": correlation(a[::stride], b[::stride]),
        "coordinate_spearman": correlation(ranks(a[::stride]), ranks(b[::stride])),
        "coordinate_correlation_count": len(a[::stride]),
        "token_spearman": correlation(ranks(token_a), ranks(token_e)),
        "log_variance_mae": ((a + epsilon).log() - (b + epsilon).log()).abs().mean().item(),
        "token_scale_ratio_median": (token_a[use] / token_e[use]).median().item() if use.any() else None,
        "top10_overlap": torch.isin(token_a.topk(count).indices, token_e.topk(count).indices).float().mean().item(),
    }


def sweeps(model, s, logits, anchor, mc, diag, runtime, record):
    native = trace(model, s.tokens)
    if not torch.equal(native[-1], logits):
        raise RuntimeError("deterministic equivalence failed while tracing P2-Fix")
    moments = mc["moments"]
    all_depths = sorted(key for key in moments if isinstance(key, int))
    largest = len(mc["candidate_top1"][0])
    reference = moments["final"][1]
    diag["boundary_sweep"].append({
        "variant": "mc_final_reference", "boundary": len(native[1]), "analytical_layers": 0,
        "kind": "post_final_norm_empirical_reference", "k": largest, **fidelity(reference, reference),
    })
    for start in all_depths:
        for variant in ("p0", "p1", "p2", "p3", "joint") if start == 24 else ("p0", "p3"):
            with synchronized_measure(model.device, f"sweep_{variant}_{start}", full_forwards=0,
                                      partial_layers=len(native[1]) - start, candidate_count=0,
                                      jvp_count=0, vjp_count=0) as timing:
                initial = moments[start][1]
                final, layers, roundoff = propagate(native, start, initial[None], variant, all_depths)
            runtime.append(timing.result)
            diag["boundary_sweep"].append({
                "variant": variant, "boundary": start, "analytical_layers": len(native[1]) - start,
                "kind": "post_final_norm", "roundoff_counts": roundoff, "k": largest,
                "mean_mismatch_rms": (moments[start][0] - anchor[start].float()).square().mean().sqrt().item(),
                "wall_seconds": timing.result["wall_seconds"], **fidelity(final[0], reference),
            })
            for layer, predicted in layers.items():
                actual = moments[layer][1]
                diag["layer_fidelity"].append({
                    "variant": variant, "boundary": start, "layer": layer, "kind": "pre_norm",
                    "empirical_variance": actual.mean().item(), "analytical_variance": predicted.mean().item(),
                    **fidelity(predicted, actual),
                })
            record({"hidden_std": final[0, s.targets].sqrt().mean(-1)}, s.targets,
                   "original", f"diagonal_{variant}", largest, start)
            if start in (8, 24, 30) and variant in ("p0", "p3"):
                decisions(model, s, logits, final[0], record, diag, "original", f"diagonal_{variant}", start, largest)
    start = 24
    central_mean, central_variance = moments[start]
    shift = central_mean - anchor[start].float()
    moved = trace(model, s.tokens, inject_depth=start, inject=central_mean)
    for label, mean_path, variance in (
        ("candidate_mean_center", moved, central_variance),
        ("anchor_noncentral_second_moment", native, central_variance + shift.square()),
        ("anchor_shift_second_moment_only", native, shift.square()),
    ):
        final, _, _ = propagate(mean_path, start, variance[None], "p3")
        diag["boundary_sweep"].append({"variant": label, "boundary": start, "kind": "post_final_norm",
                                      "k": largest, **fidelity(final[0], reference)})
    final, _, _ = propagate(native, start, central_variance[None], "p3")
    decisions(model, s, logits, final[0], record, diag, "original", "diagonal_p3_shift", start, largest,
              shift=moments["final"][0] - anchor["final"].float())
    return native


def embed_variants(model, s, native, logits, support, record, diag, runtime, references, forbidden):
    backbone = native[0]
    config = model.model.config
    if config.input_emb_norm or not config.rope or hasattr(backbone, "wpe") or config.scale_logits:
        raise ValueError("Embedding path differs from the pinned LLaDA architecture")
    embedding = backbone.wte.weight.detach()
    torch.testing.assert_close(native[1][0]["input"][0], embedding[s.tokens], rtol=0, atol=0)
    tau = (s.targets.sum() / s.editable.sum()).clamp(0.1, 0.9).item()
    greedy = logits.argmax(dim=-1, keepdim=True)
    embedding_factor = None
    for family, k in [("bernoulli", 1), ("bernoulli_protected", 1),
                      *[(kind, n) for kind in ("categorical", "mixed") for n in (4, 8, 16, 32)]]:
        mix = tau if family.startswith("bernoulli") or family == "mixed" else 0.0
        active = s.editable & ~s.targets if family == "bernoulli_protected" else s.editable
        with synchronized_measure(model.device, f"{family}_{k}", full_forwards=0, candidate_count=0,
                                  partial_layers=len(backbone.blocks), jvp_count=0, vjp_count=0) as timing:
            if family.startswith("bernoulli"):
                ids, prob = greedy, torch.ones_like(greedy, dtype=torch.float32)
                mass = torch.ones_like(s.tokens, dtype=torch.float32)
            else:
                ids, truncated, mass = lexical_support(logits, forbidden, k)
                prob = truncated
            mean, lex, corr = embedding_moments(embedding, ids, prob, s.tokens, active,
                                                 model.config.mask_token_id, mix)
            if family == "bernoulli":
                embedding_factor = corr[:, None]
            init_lex, init_corr = lex.square().sum(dim=-2), corr.square()
            init = init_lex + init_corr
            total, _, _ = propagate(native, 0, init[None], "p3")
            parts = {}
            if family == "mixed":
                for label, component in (("lexical", init_lex), ("corruption", init_corr)):
                    parts[label] = propagate(native, 0, component[None], "p3")[0][0]
                torch.testing.assert_close(total[0], parts["lexical"] + parts["corruption"], rtol=0.005, atol=1e-6)
        number_of_paths = 3 if family == "mixed" else 1
        timing.result["partial_layers"] *= number_of_paths
        runtime.append(timing.result)
        name = f"{family}_top{k}"
        diag["initialization_results"].append({
            "method": name, "k": k, "tau": mix, "top_k_mass": mass[s.targets].mean().item(),
            "lexical_trace": init_lex.sum().item(), "corruption_trace": init_corr.sum().item(),
            "mean_mismatch_rms": (mean - native[1][0]["input"][0].float()).square().mean().sqrt().item(),
            **fidelity(total[0], references),
        })
        record({"hidden_std": total[0, s.targets].sqrt().mean(-1)}, s.targets, name, "diagonal_p3", 0, 0)
        decisions(model, s, logits, total[0], record, diag, name, "diagonal_p3", 0, 0, sources=parts)
    position = s.targets.nonzero().flatten()[0].item()
    with synchronized_measure(model.device, "categorical_full_reference", full_forwards=0, candidate_count=0,
                              partial_layers=0, jvp_count=0, vjp_count=0) as timing:
        logit = logits[position].float().clone()
        logit[forbidden] = -torch.inf
        weights = logit.softmax(-1)
        mean = sum(p @ e.float() for p, e in zip(weights.split(4096), embedding.split(4096), strict=True))
        variance = sum(p @ (e.float() - mean).square()
                       for p, e in zip(weights.split(4096), embedding.split(4096), strict=True))
    runtime.append(timing.result)
    diag["initialization_results"].append({"method": "categorical_full_reference", "position": position,
                                           "k": len(embedding) - len(forbidden), "top_k_mass": 1.0,
                                           "lexical_trace": variance.sum().item()})
    return embedding_factor


def gaussian_audit(model, native, moments, diag, runtime):
    backbone, captured, _, _ = native
    for depth in (8, 24, 30):
        anchor = captured[depth]["input"][0]
        var = moments[depth][1]
        for scale in (0.01, 0.03, 0.1, 0.3):
            actual, intended = OnlineMoments(), OnlineMoments()
            rng = torch.Generator(device=model.device).manual_seed(831 + depth)
            zero, target, n = 0, 0, 0
            for cap in (32, 128, 256):
                with synchronized_measure(model.device, f"precision_{depth}_{scale}_{cap}", full_forwards=0,
                                          partial_layers=0, candidate_count=cap - n,
                                          jvp_count=0, vjp_count=0) as timing:
                    while n < cap:
                        count = min(16, cap - n)
                        perturbation = torch.randn((count, *anchor.shape), device=model.device, generator=rng)
                        perturbation *= var.sqrt() * scale
                        post = (anchor.float() + perturbation).to(anchor.dtype).float() - anchor.float()
                        zero += int(post.eq(0).sum())
                        target += post.numel()
                        actual.update(post)
                        intended.update(perturbation)
                        n += count
                runtime.append(timing.result)
                diag["precision_audit"].append({
                    "boundary": depth, "scale": scale, "n": cap,
                    "intended_variance": intended.variance().mean().item(),
                    "actual_variance": actual.variance().mean().item(),
                    "zero_fraction": zero / target, "actual_mean": actual.mean.mean().item(),
                    "actual_coordinate_mean_rms": actual.mean.square().mean().sqrt().item(),
                    "actual_rms": (actual.m2 / cap + actual.mean.square()).mean().sqrt().item(),
                })
            if depth == 30:
                rng.manual_seed(831 + depth)
                noise = torch.randn((32, *anchor.shape), device=model.device, generator=rng) * var.sqrt() * scale
                bf_state = (anchor.float() + noise).to(anchor.dtype)
                post = bf_state.float() - anchor.float()
                with synchronized_measure(model.device, f"precision_suffix_{scale}", full_forwards=0,
                                          partial_layers=32 * (len(captured) - depth), candidate_count=32,
                                          jvp_count=0, vjp_count=0) as timing:
                    observed = tangent.suffix(backbone, depth, bf_state).float().var(dim=0)
                    expected, _, _ = propagate(native, depth, noise.var(dim=0, keepdim=True), "p3")
                    matched, _, _ = propagate(native, depth, post.var(dim=0, keepdim=True), "p3")
                runtime.append(timing.result)
                for variant, value in (("intended_input", expected[0]), ("post_cast_input", matched[0])):
                    diag["precision_audit"].append({"boundary": depth, "scale": scale, "n": 32,
                                                    "backend": "native_bf16", "variant": variant,
                                                    **fidelity(value, observed)})


def covariance(a, b):
    ac, bc = a - a.mean(0), b - b.mean(0)
    return (ac * bc).sum(0) / (len(a) - 1)


def local_diagnostics(model, native, moments, diag, runtime):
    backbone, captured, _, _ = native
    for layer in (8, 16, 24, 31):
        block = backbone.blocks[layer]
        center = captured[layer]["input"]
        variance = moments.get(layer, moments[30])[1]
        if layer not in moments:
            variance = operators.block_moments(backbone.blocks[30], captured[30], variance[None],
                                                True, "efficient", {})[0]
        rng = torch.Generator(device=model.device).manual_seed(101 + layer)
        with synchronized_measure(model.device, f"local_operator_{layer}", full_forwards=0, partial_layers=32,
                                  candidate_count=32, jvp_count=0, vjp_count=0) as timing:
            draws = torch.randn((32, *center.shape[1:]), device=model.device, generator=rng)
            x = (center.float() + 0.03 * variance.sqrt() * draws).to(center.dtype)
            xn = block.attn_norm(x)
            q, k, value = [getattr(block, name)(xn) for name in ("q_proj", "k_proj", "v_proj")]
            qr, kr, vr, *_ = operators.projected_heads(block, q, k, value)
            scores = qr.float() @ kr.float().transpose(-1, -2) * qr.shape[-1] ** -0.5
            attention = scores.softmax(-1)
            eager_values = attention @ vr.float()
            att, _ = block.attention(q, k, value)
            plus = x + att
            norm_ff = block.ff_norm(plus)
            gate, up = block.ff_proj(norm_ff), block.up_proj(norm_ff)
            gated = block.act(gate) * up
            ff = block.ff_out(gated)
            entire = plus + ff
            fp32_norm_params = {name: parameter.detach().float() for name, parameter in block.attn_norm.named_parameters()}
            norm_fp32 = torch.func.functional_call(block.attn_norm, fp32_norm_params,
                                                  (center.float() + 0.03 * variance.sqrt() * draws,))
            if layer == 31:
                params = {name: parameter.detach().float() for name, parameter in block.named_parameters()}
                with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                    block_fp32 = torch.func.functional_call(
                        block, params, (center.float() + 0.03 * variance.sqrt() * draws,),
                        {"use_cache": False},
                    )[0]
        runtime.append(timing.result)
        if layer == 31:
            timing.result["partial_layers"] += len(draws)

        def mean(tensor):
            return tensor.float().mean(dim=0)

        def var(tensor):
            return tensor.float().var(dim=0)

        def compare(name, predicted, reference, variant="diagonal"):
            diag["operator_diagnostics"].append({
                "layer": layer, "operator": name, "variant": variant, "local_gaussian_k": 32,
                **fidelity(predicted, reference),
            })

        raw_u = var(x)
        compare("attention_rmsnorm", v.rms_norm(mean(x), raw_u, block.attn_norm.weight, block.attn_norm.eps), var(xn))
        compare("attention_rmsnorm", v.rms_norm(center.float()[0], (0.03 ** 2) * variance,
                                               block.attn_norm.weight, block.attn_norm.eps),
                var(norm_fp32), "fp32_shadow")
        for name, y in (("q_proj", q), ("k_proj", k), ("v_proj", value)):
            compare(name, v.linear(var(xn), getattr(block, name).weight), var(y))
        sin, cos = block.rotary_emb.get_rotary_embedding(center.shape[1], model.device)
        uq = v.rope(var(operators.heads(q, block.config.n_heads)), cos[0], sin[0])
        compare("rope_query", uq, var(qr))
        us = v.attention_scores(mean(qr), mean(kr), var(qr), var(kr))
        compare("attention_scores", us, var(scores))
        compare("softmax", v.softmax(mean(attention), var(scores)), var(attention))
        compare("attention_values", v.attention_values(mean(attention), mean(vr), var(attention), var(vr)),
                var(eager_values), "independent")
        compare("attention_values", operators.composite_values(mean(attention), mean(vr), var(scores), var(vr)),
                var(eager_values), "composite")
        compare("ff_rmsnorm", v.rms_norm(mean(plus), var(plus), block.ff_norm.weight, block.ff_norm.eps),
                var(norm_ff))
        for mode in ("independent", "joint", "efficient"):
            compare("swiglu", operators.swiglu(var(norm_ff), mean(gate), mean(up), block.ff_proj.weight,
                                               block.up_proj.weight, mode), var(gated), mode)
        for sublayer, left, right, total in (("attention", x, att, plus), ("mlp", plus, ff, entire)):
            cov = covariance(left.float(), right.float())
            a, b, exact = var(left), var(right), var(total)
            additive = a + b
            corrected = (additive + 2 * cov).clamp_min(0)
            compare(sublayer + "_residual", additive, exact, "independent")
            compare(sublayer + "_residual", corrected, exact, "empirical_p4")
            compare(sublayer + "_residual", corrected, var(left.float() + right.float()),
                    "empirical_p4_unrounded_sum")
            diag["residual_covariance"].append({
                "layer": layer, "sublayer": sublayer, "covariance_mean": cov.mean().item(),
                "covariance_abs_mean": cov.abs().mean().item(), "positive_fraction": cov.gt(0).float().mean().item(),
                "negative_fraction": cov.lt(0).float().mean().item(),
                "correlation_mean": (cov / (a * b).sqrt().clamp_min(1e-12)).mean().item(),
                "token_signed_covariance": cov.mean(dim=-1).tolist(),
                "contribution_relative_l2": ((2 * cov).norm() / exact.norm().clamp_min(1e-12)).item(),
            })
        compare("entire_block", operators.block_moments(block, captured[layer], raw_u[None],
                                                       True, "efficient", {})[0], var(entire), "p3")
        if layer == 31:
            compare("entire_block", var(entire), var(block_fp32), "native_bf16_vs_fp32_math_sdpa")
    center = native[2]["input"].float()
    norm = backbone.ln_f
    inp_var = moments[len(captured)][1]
    rng = torch.Generator(device=model.device).manual_seed(911)
    x = (center + 0.03 * inp_var.sqrt() *
         torch.randn((32, *center.shape[1:]), device=model.device, generator=rng)).to(native[2]["input"].dtype)
    reference = norm(x).float().var(dim=0)
    approx = v.rms_norm(center[0], x.float().var(dim=0), norm.weight, norm.eps)
    diag["operator_diagnostics"].append({"layer": len(captured), "operator": "final_rmsnorm",
                                          "variant": "diagonal", "local_gaussian_k": 32,
                                          **fidelity(approx, reference)})


def structured_diagnostics(model, s, native, logits, mc, initial_factor, record, diag, runtime, missing):
    backbone, captured, _, _ = native
    moments = mc["moments"]
    reference = moments["final"][1]
    top = logits[s.targets].topk(16, dim=-1)
    lm_head = model.get_output_embeddings().weight.detach()
    _, directions = pair_variance(lm_head, top.indices, reference[s.targets])
    margin_ref = mc["scores"]["margin_variance"].to(model.device)
    for start, label, source in [
        *((b, "diagonal_input_tangent", {"variance": moments[b][1]}) for b in (31, 30, 28, 24, 16, 8)),
        (24, "centered_candidate_factors", {"sample_factors": mc["factors"]}),
        (28, "diagonal_then_tangent", {"variance": propagate(native, 8, moments[8][1][None],
                                                           "p3", stop=28)[0][0]}),
        (0, "bernoulli_token_factors", {"token_factors": initial_factor}),
    ]:
        label = f"{label}_{start}"
        mean = captured[start]["input"]
        function = lambda value: tangent.suffix(backbone, start, value)
        emit = lambda rng, kind: tangent.probes(mean[0], rng, kind, **source).unsqueeze(0)
        for seed, kind in ([(43, "rademacher"), (47, "rademacher"), (43, "gaussian"), (47, "gaussian")]
                           if start == 24 else [(43, "rademacher")]):
            counts = (1, 2, 4, 8, 16) if start in (24, 30) else (1, 2, 4)
            try:
                with synchronized_measure(model.device, f"{label}_{seed}_{kind}", full_forwards=0,
                                          partial_layers=(len(captured) - start) * counts[-1], candidate_count=0,
                                          jvp_count=counts[-1], vjp_count=0) as timing:
                    result, mode = tangent.estimate(function, mean, emit, counts, seed=seed, kind=kind,
                                                     targets=s.targets, directions=directions)
                timing.result["backend"] = mode
                if mode == "central_fd":
                    timing.result["partial_layers"] *= 2
                    timing.result["jvp_count"] = 0
                    timing.result["central_difference_count"] = counts[-1]
                runtime.append(timing.result)
                for k, (variance, projected, prefix_seconds) in result.items():
                    stats = fidelity(variance[0], reference)
                    diag["tangent_results"].append({
                        "method": label, "boundary": start, "k": k, "seed": seed, "distribution": kind,
                        "backend": mode, "prefix_wall_seconds": prefix_seconds,
                        "total_nested_wall_seconds": timing.result["wall_seconds"],
                        "projected_relative_l2": ((projected[:, 0] - margin_ref).norm() /
                                                  margin_ref.norm().clamp_min(1e-12)).item(), **stats,
                    })
                    if label.startswith(("diagonal_then", "centered_candidate")):
                        diag["hybrid_results"].append({"method": label, "boundary": start, "k": k,
                                                        "seed": seed, "backend": mode, **stats})
                    if seed == 43 and k in (2, 4, counts[-1]):
                        from .decision import gaussian_flip
                        m = top.values[:, :1].float() - top.values[:, 1:].float()
                        record({"hidden_std": variance[0, s.targets].sqrt().mean(-1),
                                "tangent_projected_variance": projected[:, 0],
                                "tangent_decision_risk": gaussian_flip(m, projected)[:, 0]},
                               s.targets, label, mode, k, start)
                if start == 30:
                    rng = torch.Generator(device=model.device).manual_seed(seed)
                    vector = emit(rng, kind)
                    native_tangent, _ = tangent.directional(function, mean, vector)
                    for epsilon in (0.01, 0.03, 0.1):
                        fd, fd_mode = tangent.directional(function, mean, vector, epsilon=epsilon,
                                                           backend="central_fd")
                        diag["tangent_results"].append({
                            "method": "fd_epsilon_check", "boundary": start, "k": 1, "seed": seed,
                            "backend": fd_mode, "epsilon": epsilon, **fidelity(fd.square(), native_tangent.square()),
                        })
            except (RuntimeError, NotImplementedError) as exc:
                missing.append({"method": label, "reason": f"{type(exc).__name__}: {exc}"})
                if isinstance(exc, torch.OutOfMemoryError):
                    torch.cuda.empty_cache()


def run(model, s, logits, anchor, reference, support, record, diagnostics, runtime, missing, batch_size,
        *, structured, forbidden):
    native = sweeps(model, s, logits, anchor, reference, diagnostics, runtime, record)
    largest = len(reference["candidate_top1"][0])
    diagnostics["hybrid_results"].append({"method": "full_mc", "boundary": 32, "k": largest, "relative_l2": 0.0})
    for variant in ("p0", "p3"):
        row = next(item for item in diagnostics["boundary_sweep"] if item["boundary"] == 8
                   and item["variant"] == variant)
        diagnostics["hybrid_results"].append({"method": f"diagonal_{variant}", **row})
    if structured:
        for experiment, call in (
            ("gaussian_precision", lambda: gaussian_audit(model, native, reference["moments"], diagnostics, runtime)),
            ("local_operators", lambda: local_diagnostics(model, native, reference["moments"], diagnostics, runtime)),
        ):
            try:
                call()
            except (RuntimeError, FloatingPointError) as exc:
                missing.append({"method": experiment, "reason": f"{type(exc).__name__}: {exc}"})
                if isinstance(exc, torch.OutOfMemoryError):
                    torch.cuda.empty_cache()
    factors = embed_variants(model, s, native, logits, support, record, diagnostics, runtime,
                             reference["moments"]["final"][1], forbidden)
    if structured:
        structured_diagnostics(model, s, native, logits, reference, factors, record, diagnostics, runtime, missing)


def confirm(model, s, logits, reference, record, diagnostics, runtime, forbidden, selected):
    backbone = trace(model, s.tokens)
    if not torch.equal(backbone[-1], logits):
        raise RuntimeError("deterministic equivalence failed in analytical confirmation")
    label, start = selected["initialization"], int(selected["boundary"])
    mode = selected["propagation"].removeprefix("diagonal_").removesuffix("_shift")
    if mode not in VARIANTS or selected["propagation"].endswith("_shift"):
        raise ValueError("Select an independently deployable analytical propagation method")
    k = int(selected["k"])
    sources = None
    with synchronized_measure(model.device, f"confirmation_{label}_{mode}", full_forwards=0, candidate_count=0,
                              partial_layers=len(backbone[1]) - start, jvp_count=0, vjp_count=0) as timing:
        if label == "original":
            u = reference["moments"][start][1]
            k = len(reference["candidate_top1"][0])
        elif label == "original_v0":
            # The standard V0 rerun in recovery already produces the frozen method.
            return
        else:
            kind, _, width = label.rpartition("_top")
            if start != 0 or kind not in ("categorical", "mixed", "bernoulli", "bernoulli_protected"):
                raise ValueError(f"Unsupported analytical selection: {label}")
            embedding = backbone[0].wte.weight.detach()
            active = s.editable & ~s.targets if kind == "bernoulli_protected" else s.editable
            if kind.startswith("bernoulli"):
                ids = logits.argmax(-1, keepdim=True)
                probs = torch.ones_like(ids, dtype=torch.float32)
            else:
                ids, probs, _ = lexical_support(logits, forbidden, int(width))
            tau = 0 if kind == "categorical" else (s.targets.sum() / s.editable.sum()).clamp(0.1, 0.9).item()
            _, lex, corr = embedding_moments(embedding, ids, probs, s.tokens, active, model.config.mask_token_id, tau)
            u = lex.square().sum(dim=-2) + corr.square()
            if kind == "mixed":
                sources = {key: propagate(backbone, 0, u0[None], mode)[0][0]
                           for key, u0 in (("lexical", lex.square().sum(dim=-2)), ("corruption", corr.square()))}
        final, _, roundoff = propagate(backbone, start, u[None], mode)
    if sources:
        timing.result["partial_layers"] *= 3
    runtime.append(timing.result)
    if label == "original":
        diagnostics["boundary_sweep"].append({
            "variant": f"confirmed_{mode}", "boundary": start, "k": k, "roundoff_counts": roundoff,
            "kind": "post_final_norm", "wall_seconds": timing.result["wall_seconds"],
            **fidelity(final[0], reference["moments"]["final"][1]),
        })
    record({"hidden_std": final[0, s.targets].sqrt().mean(-1)}, s.targets, label, selected["propagation"], k, start)
    decisions(model, s, logits, final[0], record, diagnostics, label, selected["propagation"], start, k, sources=sources)
