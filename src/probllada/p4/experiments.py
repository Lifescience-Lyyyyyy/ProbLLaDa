"""LLaDA generation experiment jobs and real same-state interventions."""

from dataclasses import replace
import time

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from probllada.llada import official_generate, prompt_ids
from probllada.p2fix.data import stable_seed
from probllada.p2fix.decision import gaussian_flip, pair_variance
from probllada.p2fix.generation import arithmetic_checks
from probllada.p2fix.probes import forward_hidden
from probllada.p2fix.propagation import propagate, trace

from .covariance import directional, input_gradients, latent_noise, margin_fn, moments
from .evaluation import answer_record, compute_matches, diversity
from .generation import (Forward, Schedule, baseline_match, counterfactual, generate, grouped_probe,
                         initial_tokens, rank_fusion, score_remasking, select)
from .probes import ProbeConfig, layout, proposal, rng


class EquivalenceError(RuntimeError):
    pass


def config_proposal(cfg, name):
    return ProbeConfig(**cfg["proposals"][name])


def layout_for(tokens, tokenizer, model, first):
    prompt = torch.arange(len(tokens), device=tokens.device) < first
    return layout(tokens, model.config.mask_token_id, prompt=prompt, special_ids=tokenizer.all_special_ids)


def run_policy(method, tokenizer, model, schedule, cfg, seed, *, weight, cache):
    config = config_proposal(cfg, method.get("proposal", "future_random"))
    score = method["readout"]
    base = method.get("base", "confidence")
    frequency = method.get("frequency", 4)
    trigger = method.get("trigger", "fixed")
    last = None

    def policy(tokens, logits, eligible, scores, confidence, margin, step, count, forward):
        nonlocal last
        if not weight:
            return scores, []
        pos = eligible.nonzero().flatten()
        if len(pos) <= count or count == 0:
            return scores, [{"reason": "no_competing_commitment", "step": step}]
        ordered = pos[scores[pos].argsort(descending=True, stable=True)]
        distance = (scores[ordered[count - 1]] - scores[ordered[count]]).abs()
        top = logits.argmax(-1)
        random = rng(tokens.device, stable_seed(seed, "trigger", step))
        active = {
            "fixed": step % frequency == 0,
            "middle": step == schedule.steps // 2,
            "random": bool(torch.rand((), device=tokens.device, generator=random) < 1 / frequency),
            "confidence": bool(distance < .02),
            "margin": bool(margin[ordered[count - 1]] < 1.),
            "instability": last is not None and bool(top[pos].ne(last[pos]).float().mean() > .05),
            "conflict": set(ordered[:count].tolist()) != set(pos[margin[pos].topk(count).indices].tolist()),
        }[trigger]
        last = top
        if not active:
            return scores, []
        width = method.get("window", 8)
        chosen = ordered[max(0, count - width):count + width]
        s = layout_for(tokens, tokenizer, model, schedule.prompt_length)
        if score in {"analytical_risk", "vjp_risk", "jvp_risk"}:
            output, meta = probabilistic_scores(model, s, logits, chosen, config, forward, seed, score)
        else:
            output, meta = grouped_probe(s, logits, chosen, config, forward, seed=stable_seed(seed, step),
                                         progress=step / schedule.steps, adaptive=method.get("adaptive", False),
                                         cache=cache, namespace="generation")
        selected = torch.tensor([pos for pos in chosen.tolist() if pos in output], device=tokens.device,
                                dtype=torch.long)
        if len(selected) < 2:
            return scores, meta
        u = torch.stack([output[int(pos)][score].float() for pos in selected])
        baseline = -scores.float()
        fused = rank_fusion(baseline[selected], u, weight)
        low, high = scores[selected].float().amin(), scores[selected].float().amax()
        out = scores.float().clone()
        out[selected] = high - fused * (high - low).clamp_min(1e-8)
        return out, meta

    if base not in {"confidence", "margin"} or trigger not in {
        "fixed", "middle", "random", "confidence", "margin", "instability", "conflict"
    } or frequency < 1:
        raise ValueError("Invalid generation policy")
    return policy


def probabilistic_scores(model, state, logits, chosen, config, forward, seed, score):
    if not forward.remaining(1):
        return {}, [{"reason": "probe_budget"}]
    if forward.deadline is not None and time.monotonic() >= forward.deadline:
        raise TimeoutError("Deadline before probability propagation")
    protected = torch.zeros_like(state.masked)
    protected[chosen] = True
    plan = proposal(state, logits, protected, config)
    if not plan.active.any():
        return {}, [{"reason": "no_eligible_context"}]
    if score == "jvp_risk" and not forward.remaining(config.candidate_count):
        return {}, [{"reason": "probe_budget"}]
    embedding = model.get_input_embeddings().weight.detach()
    moment = moments(plan, embedding)
    top = logits[chosen].topk(2).indices
    a, b = top[:, 0], top[:, 1]
    margin = margin_fn(logits, chosen, a, b).float()
    started = time.perf_counter()
    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
        if score == "analytical_risk":
            native = trace(model, state.tokens)
            forward.calls += 1
            forward.rows += 1
            forward.probe_rows += 1
            variance, _, _ = propagate(native, 0, moment.variance[None], "p3")
            variance, _ = pair_variance(model.get_output_embeddings().weight.detach(), top, variance[0, chosen])
            variance = variance.flatten()
            if model.model.config.scale_logits:
                variance = variance / model.model.config.d_model
        else:
            def difference(x):
                values = model(inputs_embeds=x[None], use_cache=False).logits[0]
                return margin_fn(values, chosen, a, b).float()

            anchor = moment.anchor.to(embedding.dtype)
            if score == "vjp_risk":
                gradients = input_gradients(difference, anchor, parameters=model.parameters())
                variance, _ = moment.project(gradients.float())
                forward.vjp += len(chosen)
                forward.calls += 1
                forward.rows += 1
                forward.probe_rows += 1
            else:
                draws = embedding[plan.draw(rng(state.tokens.device, seed))].float()
                directions = draws - draws.mean(0)
                values = torch.stack([directional(difference, anchor, d).float() for d in directions])
                variance = values.var(0, unbiased=False)
                forward.jvp += len(values)
                forward.calls += len(values)
                forward.rows += len(values)
                forward.probe_rows += len(values)
    if state.tokens.is_cuda:
        torch.cuda.synchronize(state.tokens.device)
    elapsed = time.perf_counter() - started
    forward.probe_seconds += elapsed
    forward.seconds += elapsed
    values = gaussian_flip(margin, variance)
    return {int(pos): {score: val} for pos, val in zip(chosen, values, strict=True)}, [
        {"position": int(pos), "method": score, "variance": float(var)} for pos, var in zip(chosen, variance, strict=True)]


def evaluate(job, model, tokenizer, cfg, *, deadline, cache):
    question = job["row"]
    prompt = prompt_ids(tokenizer, model, question["question"])[0]
    schedule = Schedule(len(prompt), job["length"], job["steps"], job["block"])
    mask_id = model.config.mask_token_id
    initial = initial_tokens(prompt, schedule.length, mask_id)
    eos_ids = {model.config.eos_token_id}
    eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if eot is not None and eot != tokenizer.unk_token_id:
        eos_ids.add(eot)
    seed = stable_seed(cfg["seed"], job["sample_id"], job["length"])
    tables = {name: [] for name in ("generation_results", "future_trajectory_metrics",
              "counterfactual_results", "commitment_value", "remasking_results", "diversification_results",
              "runtime_profile", "compute_matched_results")}
    backend = "native"
    precision = str(next(model.parameters()).dtype)

    def make_forward():
        return Forward(model, batch=cfg["batch"], extra_rows=cfg["extra_rows"], deadline=deadline,
                       extra_seconds=cfg.get("extra_seconds"))

    def score(name, result, *, active_schedule=schedule, **extra):
        row = {"strategy": name, "length": active_schedule.length, "block": active_schedule.block,
               "steps": active_schedule.steps, "batch": cfg["batch"], "backend": backend, "precision": precision,
               "wall_seconds": result.wall_seconds, **result.accounting,
               **answer_record(tokenizer, result.tokens, len(prompt), question["answer"], eos_ids=eos_ids), **extra}
        row["arithmetic_checks"] = arithmetic_checks(row["text"])
        if result.tokens.is_cuda:
            row["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(result.tokens.device)
            row["peak_reserved_bytes"] = torch.cuda.max_memory_reserved(result.tokens.device)
        tables["generation_results"].append(row)
        tables["runtime_profile"].append({k: row[k] for k in (
            "strategy", "wall_seconds", "full_forwards", "forward_rows", "probe_rows", "candidate_rows",
            "jvp_count", "vjp_count", "synchronized_forward_seconds", "probe_seconds",
        )})
        return row

    baseline = generate(make_forward(), initial, schedule, mask_id, seed=seed)
    base = score("confidence", baseline)
    if cfg.get("official_gate", False):
        official = official_generate()(model, prompt[None], gen_length=schedule.length, block_length=schedule.block,
                                       steps=schedule.steps, mask_id=mask_id, temperature=0.)
        if not torch.equal(official[0], baseline.tokens):
            raise EquivalenceError("Official final token ID equivalence failed")
        if job["stage"] == 0:
            disabled = run_policy({"readout": "adaptation_value"}, tokenizer, model, schedule, cfg, seed,
                                  weight=0., cache=None)
            zero = generate(make_forward(), initial, schedule, mask_id, seed=seed, policy=disabled)
            if not torch.equal(zero.tokens, baseline.tokens) or zero.accounting["probe_rows"]:
                raise EquivalenceError("Lambda=0 did not reproduce the official baseline")
    previous = {}
    commits = {pos: row["step"] for row in baseline.trace for pos in row["committed"]}
    for row in baseline.trace:
        for i, pos in enumerate(row["positions"]):
            token = row["top1"][i]
            tables["future_trajectory_metrics"].append({
                "trajectory": "natural_uncommitted", "step": row["step"], "progress": row["progress"],
                "position": pos, "prediction": token, "current_confidence": row["confidence"][i],
                "current_margin": row["margin"][i], "prediction_changed": pos in previous and previous[pos] != token,
                "matches_final": row["future_matches_final"][i], "commit_step": commits[pos],
                "final_answer_correct": base["correct"], "is_error": not base["correct"],
            })
            previous[pos] = token
    if job["stage"] in (0, 3):
        intervention(job, model, tokenizer, cfg, schedule, baseline, make_forward, score, tables, seed)
    if job["stage"] in (5, 6):
        for name in cfg["generation_baselines"]:
            score(name, generate(make_forward(), initial, schedule, mask_id, strategy=name, seed=seed, trace=False))
        faster = schedule.steps * 2
        if faster <= schedule.length and faster <= 64:
            budget = replace(schedule, steps=faster)
            control = generate(make_forward(), initial, budget, mask_id, seed=seed, trace=False)
            score(f"confidence_{faster}_steps", control, active_schedule=budget)
        candidates = []
        for spec in cfg["policies"]:
            controller = run_policy(spec, tokenizer, model, schedule, cfg, seed, weight=spec["weight"], cache=None)
            result = generate(make_forward(), initial, schedule, mask_id, strategy=spec.get("base", "confidence"),
                              seed=seed, policy=controller)
            evaluated = score(spec["name"], result, weight=spec["weight"])
            candidates.append(evaluated)
            for entry in result.trace:
                for event in entry["probe"]:
                    tables["commitment_value"].append({"strategy": spec["name"], "step": entry["step"],
                                                      "progress": entry["progress"], **event})
        if candidates and cfg.get("row_matched_control", False):
            for candidate in candidates[:cfg.get("row_matched_limit", 1)]:
                prefix = make_forward()

                def replay(tokens, logits, allowed, scores, confidence, margin, step, count, forward):
                    # Repeated anchor inference is a placebo with the same row budget.
                    if step == schedule.steps // 2:
                        count = candidate["probe_rows"]
                        for _ in forward.stream(tokens.expand(count, -1), kind="candidate") if count else ():
                            pass
                    return scores, []

                control = generate(prefix, initial, schedule, mask_id, seed=seed, policy=replay, trace=False)
                score("confidence_replay_for_" + candidate["strategy"], control,
                      replay_target=candidate["strategy"], placebo=True)
        for candidate in candidates:
            for control in tables["generation_results"]:
                if control["strategy"].startswith("confidence"):
                    tables["compute_matched_results"].append({
                        "method": candidate["strategy"], "baseline": control["strategy"],
                        "method_correct": candidate["correct"], "baseline_correct": control["correct"],
                        "extra_seconds": candidate["wall_seconds"] - control["wall_seconds"],
                        **compute_matches(candidate, control),
                    })
    if job["stage"] == 7:
        remask_and_diversify(job, model, tokenizer, cfg, schedule, baseline, make_forward, score, tables, seed)
    return tables


def intervention(job, model, tokenizer, cfg, schedule, baseline, make_forward, score, tables, seed):
    mask_id = model.config.mask_token_id
    step = min(schedule.steps // 2, schedule.steps - 2)
    current = baseline.states[step]
    shared = make_forward()
    logits = shared(current[None], kind="probe")[0]
    confidence = logits.softmax(-1).amax(-1)
    margin = -logits.float().topk(2).values.diff(dim=-1).flatten()
    match = baseline_match(current, schedule, step, mask_id, confidence, matching=margin)
    if match is None:
        tables["counterfactual_results"].append({"reason": "no_matched_replacement", "step": step})
        return
    target, replacement, common = match
    state = layout_for(current, tokenizer, model, schedule.prompt_length)
    targets = torch.tensor([target], device=current.device)
    overview = {}
    for name in ("corrected_original", "future_random"):
        values, meta = grouped_probe(state, logits, targets, config_proposal(cfg, name), shared,
                                     seed=stable_seed(seed, step), progress=step / schedule.steps)
        tables["commitment_value"].extend({"method": name, "step": step, "progress": step / schedule.steps, **r}
                                           for r in meta)
        overview[name] = {key: val.item() for key, val in values.get(target, {}).items()}
    result = counterfactual(make_forward, current, schedule, mask_id, step, match, delay=cfg.get("delay", 1), seed=seed)
    a, b = (score(name, output, counterfactual=True) for name, output in result.items())
    if (set(result["commit_now"].trace[0]["committed"]) - set(result["defer"].trace[0]["committed"])
        != {target}):
        raise EquivalenceError("Commit-now/defer did not preserve the same common selections")
    tables["counterfactual_results"].append({
        "step": step, "progress": step / schedule.steps, "target": target, "replacement": replacement,
        "common_commit_positions": common, "fixed_net_budget": len(common) + 1,
        "target_confidence": float(confidence[target]), "target_margin": float(margin[target]),
        "matched_margin_gap": float((margin[target] - margin[replacement]).abs()),
        "method_correct": b["correct"], "baseline_correct": a["correct"],
        "utility": int(b["correct"]) - int(a["correct"]),
        "token_changes": int(result["commit_now"].tokens.ne(result["defer"].tokens).sum()),
        "shared_cost": shared.record(), "extra_seconds": b["wall_seconds"] + shared.seconds - a["wall_seconds"],
        **{f"{name}_{readout}": value for name, values in overview.items() for readout, value in values.items()},
    })


def remask_and_diversify(job, model, tokenizer, cfg, schedule, baseline, make_forward, score, tables, seed):
    mask_id = model.config.mask_token_id
    step = schedule.steps // 2 if schedule.block == schedule.length else schedule.steps // 4
    current = baseline.states[step]
    ref = tables["generation_results"][0]["correct"]
    s = layout_for(current, tokenizer, model, schedule.prompt_length)
    left, right = schedule.block_bounds(step)
    positions = s.visible.nonzero().flatten()
    positions = positions[(positions >= left) & (positions < right)]
    if len(positions):
        for spec in cfg.get("remask_methods", []):
            shared = make_forward()
            name, readout = spec["name"], spec["readout"]
            weights, details = score_remasking(
                s, lambda x: shared(x, kind="probe"), config_proposal(cfg, spec.get("proposal", "future_random")),
                shared, positions, stable_seed(seed, step), method=readout, progress=step / schedule.steps)
            affected = sorted(weights, key=lambda p: float(weights[p]), reverse=True)
            n = min(len(affected), max(1, round(len(positions) * cfg.get("remask_ratio", .1))))
            chosen = torch.tensor(affected[:n], device=current.device)
            result = generate(make_forward(), current, schedule, mask_id, start=step, remask=chosen, seed=seed)
            row = score(name, result, intervention_step=step)
            original_suffix_cost = schedule.steps - step
            prefix_seconds = sum(event["step_wall_seconds"] for event in baseline.trace if event["step"] < step)
            deployment_seconds = prefix_seconds + shared.seconds + result.wall_seconds
            tables["remasking_results"].append({
                "strategy": name, "baseline_correct": ref, "method_correct": row["correct"],
                "intervened_positions": chosen.tolist(), "shared_cost": shared.record(),
                "deployment_forward_rows": shared.rows + result.accounting["forward_rows"] - original_suffix_cost,
                "token_changes": int(result.tokens.ne(baseline.tokens).sum()),
                "deployment_wall_seconds": deployment_seconds,
                "extra_seconds": deployment_seconds - baseline.wall_seconds, "probe": details,
            })
    if not cfg.get("latent_methods"):
        return
    latent_trials(model, tokenizer, cfg, schedule, current, step, make_forward, score, tables, seed)


def latent_trials(model, tokenizer, cfg, schedule, current, step, make_forward, score, tables, seed):
    mask_id = model.config.mask_token_id
    s = layout_for(current, tokenizer, model, schedule.prompt_length)
    depth = len(model.model.transformer.blocks) - 1
    logits, captured = forward_hidden(model, current[None], (depth,))
    logits, center = logits[0], captured[depth][0]
    targets = s.masked.nonzero().flatten()[:1]
    if not len(targets):
        return
    protected = torch.zeros_like(s.masked)
    protected[targets] = True
    plan = proposal(s, logits, protected, config_proposal(cfg, "future_lexical"))
    if not plan.active.any():
        return
    random = rng(current.device, seed)
    proposals = plan.draw(random, count=cfg.get("latent_candidates", 4))
    _, observed = forward_hidden(model, proposals, (depth,))
    b = observed[depth].float()
    variance = b.var(0, unbiased=False)
    centered = (b - b.mean(0)) / len(b) ** .5
    options = {
        "isotropic": {"diagonal": variance.mean().expand_as(variance)},
        "total_future": {"diagonal": variance},
        "candidate_factors": {"factors": centered},
    }
    setup_rows = len(proposals) + 1
    setup_jvp = 0
    native = None
    if "original_probformer" in cfg["latent_methods"]:
        original = proposal(s, logits, protected, config_proposal(cfg, "corrected_original"))
        origin_depth = min(8, depth)
        original_draws = original.draw(random, count=len(proposals))
        _, original_states = forward_hidden(model, original_draws, (origin_depth,))
        native = trace(model, current)
        initial_variance = original_states[origin_depth].float().var(0, unbiased=False)
        propagated, _, _ = propagate(native, origin_depth, initial_variance[None], "p0", stop=depth)
        options["original_probformer"] = {"diagonal": propagated[0]}
        setup_rows += len(original_draws) + 1
    if "tangent_factors" in cfg["latent_methods"]:
        embedding = model.get_input_embeddings().weight.detach()
        start = embedding[current]
        perturbations = embedding[proposals].float()
        perturbations = (perturbations - perturbations.mean(0)) / len(proposals) ** .5
        block = model.model.transformer.blocks[depth]
        def capture_boundary(x):
            captured = []
            handle = block.register_forward_pre_hook(lambda _module, args: captured.append(args[0]))
            try:
                model(inputs_embeds=x[None], use_cache=False)
            finally:
                handle.remove()
            return captured[0][0]
        with sdpa_kernel(SDPBackend.MATH):
            factors = torch.stack([directional(capture_boundary, start, v).float() for v in perturbations])
        options["tangent_factors"] = {"factors": factors}
        setup_jvp += len(perturbations)
    if any(name in cfg["latent_methods"] for name in ("future_lexical", "future_completion", "analytical_total")):
        weight = model.get_input_embeddings().weight.detach()
        moment = moments(plan, weight)
        if native is None:
            native = trace(model, current)
            setup_rows += 1
        for name, part in (("future_lexical", moment.lexical.square().sum(-2)),
                           ("future_completion", moment.completion.square()),
                           ("analytical_total", moment.variance)):
            diag, _, _ = propagate(native, 0, part[None], "p3", stop=depth)
            options[name] = {"diagonal": diag[0]}
    for method in cfg["latent_methods"]:
        before = time.perf_counter()
        trial_rows = []
        for index in range(cfg.get("latent_candidates", 4)):
            tally = make_forward()
            hook = None
            candidate_seed = stable_seed(seed, index)
            if method in options:
                noise = latent_noise(center, generator=rng(current.device, candidate_seed),
                                     scale=cfg.get("latent_scale", .3), **options[method])
                magnitude = (noise.float() - center.float()).square().mean().sqrt().item()
                block = model.model.transformer.blocks[depth]
                def inject(_module, args):
                    return (noise[None], *args[1:])
                hook = block.register_forward_pre_hook(inject)
            else:
                magnitude = 0.
            try:
                if hook is not None:
                    class Once:
                        def __call__(self, batch, **kwargs):
                            nonlocal hook
                            try:
                                return model(batch, **kwargs)
                            finally:
                                if hook is not None:
                                    hook.remove()
                                    hook = None
                    tally.model = Once()
                temperature = cfg.get("latent_temperature", .5) if method == "temperature" else 0.
                result = generate(tally, current, schedule, mask_id, start=step, seed=candidate_seed,
                                  temperature=temperature, trace=False)
                trial_rows.append(score(f"latent_{method}", result, candidate=index, perturbation_rms=magnitude))
            finally:
                if hook is not None:
                    hook.remove()
        tables["diversification_results"].append({"method": method, "wall_seconds": time.perf_counter() - before,
            "setup_is_shared": True, "candidate_setup_rows": setup_rows, "setup_jvp_count": setup_jvp,
            "mean_perturbation_rms": sum(x["perturbation_rms"] for x in trial_rows) / len(trial_rows),
            **diversity(trial_rows)})
