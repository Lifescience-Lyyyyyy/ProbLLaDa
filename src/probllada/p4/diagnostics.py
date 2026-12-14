"""Real-model P4 diagnostics. Load the checkpoint only from the GPU runner."""

from dataclasses import asdict, replace
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from probllada.p2fix.data import stable_seed, state as recovery_state
from probllada.p2fix.decision import gaussian_flip, pair_variance
from probllada.p2fix.probes import forward_hidden
from probllada.p2fix.propagation import fidelity, propagate, trace
from probllada.p2fix.tangent import suffix

from .covariance import (covariance_validation, decision_controls, directional, fixed_count_cross,
                         input_gradients, margin_fn, moments, residual_diagnostics, residual_hutchinson)
from .generation import Forward, grouped_probe
from .probes import ProbeConfig, audit, layout, proposal, rng


def settings(configs):
    for name, fields in configs.items():
        yield name, ProbeConfig(**fields)


def base_state(job, model, tokenizer):
    # Convert user-owned dataset rows into masked inputs once. Reference tokens do not enter the proposal API.
    data = recovery_state(tokenizer, model, job)
    prefix = torch.tensor([kind == "prompt" for kind in data.kinds], device=data.tokens.device)
    state = layout(data.tokens, model.config.mask_token_id, editable=data.editable, prompt=prefix,
                   special_ids=tokenizer.all_special_ids)
    return state, data.reference, data.seed


def probe_recovery(job, model, tokenizer, cfg, *, deadline, cache):
    state, reference, seed = base_state(job, model, tokenizer)
    forward = Forward(model, batch=cfg["batch"], deadline=deadline)
    logits = forward(state.tokens[None])[0]
    targets = state.masked.nonzero().flatten()
    base_p, predicted = logits[targets].float().softmax(-1).max(-1)
    if not len(targets):
        raise ValueError("Recovery state has no masked targets")
    tables = {"future_readouts": [], "visible_replacement": [], "probe_distributions": [],
              "future_completion_metrics": [], "runtime_profile": []}
    by_position = {int(pos): (int(pred), float(p)) for pos, pred, p in zip(targets, predicted, base_p, strict=True)}
    names = cfg.get("probe_names", list(cfg["proposals"]))
    suites = list(settings({name: cfg["proposals"][name] for name in names}))
    base_mask = torch.zeros_like(state.editable)
    base_mask[targets] = True
    for name, config in suites:
        started = time.perf_counter()
        before = forward.record()
        if job["stage"] == 1 and config.horizon == 1:
            # Matched nominal probe strength with the same masked positions and seed per family.
            plan = proposal(state, logits, base_mask, config)
            candidates = plan.draw(rng(state.tokens.device, seed))
            tables["visible_replacement"].extend({"method": name, **row} for row in audit(plan, candidates))
        if job["stage"] == 1:
            config = replace(config, candidate_count=min(config.candidate_count, 4))
        values, meta = grouped_probe(
            state, logits, targets, config, forward, seed=seed,
            grouping=cfg.get("grouping", "interleaved"), cache=cache, namespace=job["dataset"],
            competitors=cfg.get("competitor_mode", {}).get(name),
        )
        tables["probe_distributions"].append({"method": name, **asdict(config),
                                              "eligible_targets": len(targets), "scored_targets": len(values)})
        for row in meta:
            audits = row.pop("audit", [])
            if audits and job["stage"] != 1:
                tables["visible_replacement"].extend({"method": name, **event} for event in audits)
            tables["future_completion_metrics"].append({"method": name, **row})
        for pos, (pred, confidence) in by_position.items():
            ref = int(reference[pos])
            uncertainty = values.get(pos)
            if uncertainty is None:
                tables["future_readouts"].append({
                    "position": pos, "method": name, "readout": "future_flip", "uncertainty_score": None,
                    "missing_reason": "no_eligible_context_or_probe_budget", "is_error": pred != ref,
                    "reference_token_id": ref, "predicted_token_id": pred, "confidence": confidence,
                })
                continue
            for score, value in uncertainty.items():
                tables["future_readouts"].append({
                    "position": pos, "method": name, "readout": score, "uncertainty_score": value.item(),
                    "is_error": pred != ref, "reference_token_id": ref, "predicted_token_id": pred,
                    "confidence": confidence,
                })
        tables["runtime_profile"].append({
            "method": name, "wall_seconds": time.perf_counter() - started,
            **{key: value - before[key] for key, value in forward.record().items()},
        })
    return tables


def decisions_at_boundary(job, model, tokenizer, cfg, *, deadline, cache):
    state, ref, seed = base_state(job, model, tokenizer)
    token_ids = state.tokens
    layers = len(model.model.transformer.blocks)
    boundary = layers - cfg.get("diagnostic_suffix_layers", 1)
    embedding = model.get_input_embeddings().weight.detach()
    count = cfg["diagnostic_candidates"]
    cache_key = ["operator", token_ids.tolist(), state.editable.tolist(), state.forbidden, boundary, count,
                 seed, cfg.get("gaussian_scales"), job["key"]]
    if (cached := cache.get(cache_key)) is not None:
        return cached
    if boundary < 0:
        raise ValueError("Diagnostic suffix exceeds model depth")
    tables = {name: [] for name in ("matched_mc_fidelity", "analytical_covariance_metrics",
              "fixed_count_covariance", "mean_shift_diagnostics", "tangent_results", "vjp_results",
              "residual_covariance", "decision_projection", "negative_controls", "exponent_sweep",
              "runtime_profile")}
    dtype = embedding.dtype
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        started = time.perf_counter()
        backbone, capture, final, logits = traced = trace(model, token_ids)
        positions = state.masked.nonzero().flatten()[:cfg.get("decision_targets", 2)]
        mask = torch.zeros_like(state.masked)
        mask[positions] = True
        top = logits[positions].topk(2).indices
        a, b = top[:, 0], top[:, 1]
        anchor_margin = margin_fn(logits, positions, a, b).float()
        traced_input = capture[boundary]["input"].detach()[0]
        attention_bias = capture[boundary]["bias"]
        weight = model.get_output_embeddings().weight.detach()
        directions = (weight[a] - weight[b]).float()
        logit_scale = model.model.config.d_model ** -0.5 if model.model.config.scale_logits else 1.
        directions *= logit_scale

        def hidden(x):
            return suffix(backbone, boundary, x[None], attention_bias)[0, positions]

        def output(x):
            h = hidden(x).float()
            return torch.cat((h.flatten(), (h * directions).sum(-1)))

        def margin(x):
            return (hidden(x).float() * directions).sum(-1)

        for mode in cfg.get("operator_proposals", ["bernoulli", "fixed_count"]):
            if time.monotonic() >= deadline:
                raise TimeoutError("Deadline reached before operator diagnostics")
            config = ProbeConfig(strength="fixed_count" if mode == "fixed_count" else "fixed",
                                 lexical="top_k" if mode != "greedy" else "greedy",
                                 top_k=4, candidate_count=count)
            plan = proposal(state, logits, mask, config)
            if not plan.active.any():
                continue
            moment = moments(plan, embedding)
            samples = plan.draw(rng(token_ids.device, stable_seed(seed, mode)))
            exact_inputs = embedding[samples].float()
            mean, variance = exact_inputs.mean(0), exact_inputs.var(0, unbiased=False)
            empirical = {"method": mode, "k": count, "active_tokens": int(plan.active.sum()),
                         "lexical_trace": moment.lexical.square().sum().item(),
                         "completion_trace": moment.completion.square().sum().item(),
                         "input_mean_error": (mean - moment.mean).norm().item(),
                         **fidelity(moment.variance, variance)}
            tables["analytical_covariance_metrics"].append(empirical)
            if plan.count is not None:
                n = int(plan.active.sum())
                completion_count = samples[:, plan.active].ne(state.mask_id).sum(-1).float()
                tables["fixed_count_covariance"].append({
                    "method": mode, "n": n, "k": plan.count,
                    "pair_indicator_covariance": fixed_count_cross(n, plan.count),
                    "count_variance": completion_count.var(unbiased=False).item(),
                })
            def remaining():
                if time.monotonic() >= deadline:
                    raise TimeoutError("Deadline reached during operator diagnostics")

            states = []
            for chunk in samples.split(cfg["batch"]):
                remaining()
                states.append(forward_hidden(model, chunk, (boundary,))[1][boundary])
            discrete = torch.cat(states)
            discrete_center = discrete.float().mean(0).to(dtype)
            variance_at_boundary = discrete.float().var(0, unbiased=False)
            chosen_center = discrete_center
            trials = [("discrete", "candidate_mean", discrete, chosen_center),
                      ("discrete", "anchor", discrete, traced_input)]
            # Same realized post-cast samples for nonlinear and derivative paths.
            for scale in cfg.get("gaussian_scales", [.03]):
                generator = rng(token_ids.device, stable_seed(seed, mode, scale))
                perturb = torch.randn(discrete.shape, device=token_ids.device, generator=generator)
                gaussian = (traced_input.float() + scale * variance_at_boundary.sqrt() * perturb).to(dtype)
                trials.append(("gaussian", str(scale), gaussian, traced_input))
            for law, center, matched, expansion in trials:
                remaining()
                before = time.perf_counter()
                validated = covariance_validation(output, traced_input, matched, center=expansion)
                if matched.is_cuda:
                    torch.cuda.synchronize(matched.device)
                hidden_ref = validated["actual_variance"][:-len(positions)].reshape(len(positions), -1)
                hidden_est = validated["linearized_variance"][:-len(positions)].reshape(len(positions), -1)
                decision_ref = validated["actual_variance"][-len(positions):]
                decision_est = validated["linearized_variance"][-len(positions):]
                metrics = {"method": mode, "distribution": law, "center": center, "boundary": boundary,
                           "k": len(matched), "backend": "math_sdpa", "precision": str(dtype)}
                tables["matched_mc_fidelity"].append({**metrics, **fidelity(hidden_est, hidden_ref)})
                tables["tangent_results"].append({**metrics, "jvp_count": validated["jvp_count"],
                    "nonlinear_suffix_rows": validated["nonlinear_rows"], "wall_seconds": time.perf_counter() - before,
                    **fidelity(decision_est[None], decision_ref[None])})
                tables["mean_shift_diagnostics"].append({
                    **metrics, "input_shift_norm": (matched.float().mean(0) - traced_input.float()).norm().item(),
                    "output_shift_norm": validated["mean_shift"].norm().item(),
                    "mean_error_l2": (validated["linearized_mean"] - validated["empirical_mean"]).norm().item(),
                })
                g = input_gradients(margin, expansion, parameters=model.parameters())
                factors = (matched.float() - matched.float().mean(0)) / len(matched) ** .5
                gvar = torch.einsum("tnd,knd->tk", g.float(), factors).square().sum(-1)
                tables["vjp_results"].append({**metrics, "vjp_count": len(g),
                    "jvp_vjp_max_abs": (gvar - decision_est).abs().max().item(),
                    "jvp_vjp_max_abs_scale": max(gvar.abs().max().item(), decision_est.abs().max().item()),
                    **fidelity(gvar[None], decision_ref[None])})
                if law == "discrete" and center == "anchor":
                    diagonal, _, _ = propagate(traced, boundary, matched.float().var(0, unbiased=False)[None], "p3")
                    diagonal = diagonal[0, positions]
                    diag_dec, _ = pair_variance(weight, top, diagonal)
                    diag_dec = diag_dec.flatten() * logit_scale ** 2
                    isotropic = diagonal.mean(-1) * directions.square().sum(-1)
                    for method, variance_proj in (("diagonal", diag_dec), ("jvp", decision_est),
                                                  ("vjp", gvar)):
                        tables["decision_projection"].append({
                            **metrics, "projection": method,
                            "mean_predicted_flip": gaussian_flip(anchor_margin, variance_proj).mean().item(),
                            "mean_empirical_flip": validated["empirical_flip"][-len(positions):].mean().item(),
                            **fidelity(variance_proj[None], decision_ref[None])})
                    for (control, beta), values in decision_controls(
                        anchor_margin, gvar, isotropic, decision_ref, rng(token_ids.device, seed),
                        token_scale_only=diagonal.sum(-1)
                    ).items():
                        for i, pos in enumerate(positions):
                            row = {**metrics, "control": control, "beta": beta, "position": int(pos),
                                   "score": float(values[i]), "is_error": int(ref[pos]) != int(a[i])}
                            tables["exponent_sweep"].append(row)
                            if beta in (0., 1.):
                                tables["negative_controls"].append(row)

            if cfg.get("residual", True):
                def branch(x):
                    return backbone.blocks[boundary](x[None], attention_bias=attention_bias, use_cache=False)[0][0] - x
                deviations = (discrete - chosen_center).float()
                independent, cross, joint = residual_diagnostics(branch, chosen_center, deviations)
                jacdiag, hutch = residual_hutchinson(branch, chosen_center, variance_at_boundary, 2,
                                                     rng(token_ids.device, seed))
                actual_in = discrete.float() - discrete.float().mean(0)
                transformed = torch.stack([branch(x).float() for x in discrete])
                actual_cross = (2 * actual_in * (transformed - transformed.mean(0))).mean(0)
                tables["residual_covariance"].append({
                    "method": mode, "boundary": boundary, "negative_fraction": cross.lt(0).float().mean().item(),
                    "empirical_negative_fraction": actual_cross.lt(0).float().mean().item(),
                    "mean_independent_variance": independent.mean().item(), "mean_joint_variance": joint.mean().item(),
                    "cross_norm": cross.norm().item(), "empirical_cross_norm": actual_cross.norm().item(),
                    "hutchinson_mean_variance": hutch.mean().item(), "mean_jacobian_diagonal": jacdiag.mean().item(),
                    "jvp_count": len(deviations) + 4,
                })
        if not tables["vjp_results"]:
            raise RuntimeError("No nondegenerate derivative diagnostic state")
        if cfg.get("require_derivative_gate", False):
            # Compare VJP and JVP on exactly the same finite sample factors and margin directions.
            for row in tables["vjp_results"]:
                if not torch.isfinite(torch.tensor(row["jvp_vjp_max_abs"])):
                    raise RuntimeError("Derivative gate: nonfinite JVP/VJP")
                # Looser BF16 gate; beyond it, preserve raw evidence and prevent higher stages from starting.
                if row["jvp_vjp_max_abs"] > max(.02, .15 * row["jvp_vjp_max_abs_scale"]):
                    raise RuntimeError("Derivative gate: JVP/VJP disagree on matched factors")
        if token_ids.is_cuda:
            torch.cuda.synchronize(token_ids.device)
        tables["runtime_profile"].append({
            "method": "operator_diagnostics", "wall_seconds": time.perf_counter() - started,
            "jvp_count": (sum(r["jvp_count"] for r in tables["tangent_results"]) +
                          sum(r["jvp_count"] for r in tables["residual_covariance"])),
            "vjp_count": sum(r["vjp_count"] for r in tables["vjp_results"]),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(token_ids.device) if token_ids.is_cuda else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(token_ids.device) if token_ids.is_cuda else None,
            "full_forwards": 1 + sum((r["k"] + cfg["batch"] - 1) // cfg["batch"]
                                     for r in tables["analytical_covariance_metrics"]),
            "forward_rows": 1 + sum(r["k"] for r in tables["analytical_covariance_metrics"]),
        })
    cache.put(cache_key, tables)
    return tables
