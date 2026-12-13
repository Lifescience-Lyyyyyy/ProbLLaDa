"""Matched commitment, masked remasking and same-state counterfactual generation."""

import ast
import math
import operator
import random
import re
import time
from fractions import Fraction

import torch

from probllada.llada import official_generate, prompt_ids
from .data import partitions, stable_seed
from .decision import gaussian_flip
from .probes import entropy_of, forward_hidden
from .recovery import synchronized_measure
from .statistics import normalized_ranks


NUMBER = r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"


def numeric_answer(text):
    parts = text.split("####")
    values = re.findall(NUMBER, parts[-1])
    if not values:
        return None
    try:
        return str(Fraction(values[-1].replace(",", "")))
    except (ValueError, ZeroDivisionError):
        return None


def arithmetic_checks(text):
    operations = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}

    def parse(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.USub, ast.UAdd):
            return (-1 if isinstance(node.op, ast.USub) else 1) * parse(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](parse(node.left), parse(node.right))
        raise ValueError("Unsupported arithmetic")

    # Each sentence is unknown unless a literal arithmetic equality can be evaluated exactly.
    records = []
    for part in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z])", text):
        if not part.strip():
            continue
        checks = []
        escaped = part.replace(",", "").replace("×", "*").replace("÷", "/")
        for left, right in re.findall(r"([0-9.()+*/\- ]+)\s*=\s*([0-9.()+*/\- ]+)", escaped):
            try:
                a, b = [parse(ast.parse(ex.strip().rstrip("."), mode="eval").body) for ex in (left, right)]
                checks.append(a == b)
            except (ValueError, ZeroDivisionError, SyntaxError):
                continue
        records.append({"text": part.strip(), "label": ("unknown" if not checks else
                                                         "verified" if all(checks) else "arithmetic_error")})
    return records


def jobs(profile, selection):
    if not selection or "commitment_method" not in selection:
        raise ValueError("P3 requires --selection with frozen P2-Fix exploration results")
    tables, parts, _ = partitions()
    folds = parts["gsm8k"]
    if profile["confirmation"] > len(folds["confirmation"]):
        if not selection.get("confirm_generation_extension", False):
            raise ValueError("Extended generation requires an independent positive pilot before 100–200 questions")
        reserved = set(sum(folds.values(), []))
        pool = [n for n in range(len(tables["gsm8k"])) if n not in reserved]
        folds = {**folds, "confirmation": random.Random(191).sample(pool, profile["confirmation"])}
    for fold in ("exploration", "confirmation"):
        for sample in folds[fold][:profile[fold]]:
            yield {"key": f"generate-{fold}-{sample}", "sample_id": sample, "partition": fold,
                   "dataset": "gsm8k", "split": "train", "task": "generated_reasoning",
                   "row": tables["gsm8k"][sample], "selection": selection}


def call(model, tokens, tally, *, hidden=False):
    tally["full_forwards"] += 1
    tally["forward_rows"] = tally.get("forward_rows", 0) + len(tokens)
    tally["candidate_count"] += max(0, len(tokens) - 1)
    if hidden:
        logits, states = forward_hidden(model, tokens, ())
        return logits, states["final"]
    return model(tokens, use_cache=False).logits


def committed_risk(model, tokens, preceding, mask, tally, rng, k, specials):
    """Each scored committed token is masked throughout its own probe group."""
    allowed = (torch.arange(len(tokens), device=tokens.device) >= preceding) & tokens.ne(mask)
    for token in specials:
        allowed &= tokens.ne(token)
    indices = allowed.nonzero().flatten()
    if not len(indices):
        return indices, {}
    outputs = {key: [] for key in ("random", "confidence_remask", "disagreement", "mc_flip",
                                   "decision_aware", "corruption_decision", "confidence_conflict")}
    for group in indices.tensor_split(min(4, len(indices))):
        current = tokens.clone()
        current[group] = mask
        committed = tokens[group]
        probe = call(model, current[None], tally)[0, group].float()
        rival = probe.clone()
        rival.scatter_(-1, committed[:, None], -torch.inf)
        b = rival.argmax(-1)
        a_logit = probe.gather(-1, committed[:, None]).flatten()
        a_ref = a_logit - probe.gather(-1, b[:, None]).flatten()
        perturbable = allowed.clone()
        perturbable[group] = False
        perturb = (torch.rand((k, len(tokens)), device=tokens.device, generator=rng) < 0.2) & perturbable
        candidates = current.expand(k, -1).masked_fill(perturb, mask)
        tally["candidate_count"] += 1
        probed = call(model, candidates, tally)[:, group].float()
        a = probed.gather(-1, committed[None, :, None].expand(k, -1, -1)).squeeze(-1)
        other = probed.gather(-1, b[None, :, None].expand(k, -1, -1)).squeeze(-1)
        spread = (a - other).var(0)
        values = {
            "random": torch.rand(len(group), device=tokens.device, generator=rng),
            "confidence_remask": 1 - probe.softmax(-1).gather(-1, committed[:, None]).flatten(),
            "disagreement": probe.argmax(-1).ne(committed).float(),
            "mc_flip": probed.argmax(-1).ne(committed).float().mean(0),
            "decision_aware": gaussian_flip(a_ref, spread),
            "corruption_decision": spread,
            "confidence_conflict": -a_ref,
        }
        for key, vector in values.items():
            outputs[key].append(vector)
    return indices, {key: torch.cat(values) for key, values in outputs.items()}


def candidate_risk(model, tokens, logits, positions, preceding, mask, tally, rng, k, selection):
    method = selection["readout"]
    mode = selection.get("initialization", "context")
    fill = logits.argmax(-1)
    editable = torch.arange(len(tokens), device=tokens.device) >= preceding
    if mode.startswith("original"):
        base = torch.where(editable & tokens.eq(mask), fill, tokens)
        eligible = editable
    else:
        base = tokens
        eligible = editable & tokens.ne(mask)
    hidden = method in {"hidden_std", "hidden_rms", "hidden_relative"}
    candidates = base.expand(k, -1).masked_fill(
        (torch.rand((k, len(tokens)), device=tokens.device, generator=rng) < 0.25) & eligible, mask
    )
    tally["candidate_count"] += 1
    output = call(model, candidates, tally, hidden=hidden)
    if hidden:
        values, h = output
        variance = h[:, positions].float().var(dim=0)
        readout = variance.sqrt().mean(-1) if method == "hidden_std" else variance.mean(-1).sqrt()
        if method == "hidden_relative":
            readout = readout / h[:, positions].float().mean(0).square().mean(-1).sqrt().clamp_min(1e-12)
        return readout
    values = output[:, positions].float()
    ids = fill[positions]
    if method == "flip":
        return values.argmax(-1).ne(ids).float().mean(0)
    if method in {"margin_variance", "margin_flip", "margin_standardized", "restricted_flip_top2"}:
        top = logits[positions].topk(2, dim=-1).indices
        m = values.gather(-1, top[None].expand(k, -1, -1)).diff(dim=-1).squeeze(-1).neg()
        if method == "margin_variance":
            return m.var(0)
        if method == "margin_standardized":
            return -m.mean(0) / m.std(0).clamp_min(1e-12)
        return m.lt(0).float().mean(0)
    p = values.softmax(dim=-1)
    if method == "predictive_entropy":
        return entropy_of(p.mean(0))
    if method == "probe_mi":
        return (entropy_of(p.mean(0)) - entropy_of(p).mean(0)).clamp_min(0)
    if method == "anchor_probability_loss":
        return 1 - p.mean(0).gather(-1, ids[:, None]).squeeze(-1)
    raise ValueError(f"P3 does not implement selected MC readout {method}")


def transfer_counts(length, steps):
    if not 0 < steps <= length:
        raise ValueError("Expected positive steps no greater than the editable generation length")
    base, extra = divmod(length, steps)
    return [base + (idx < extra) for idx in range(steps)]


def strongest(risk, k, allowed):
    return risk.masked_fill(~allowed, -torch.inf).topk(k).indices


def mixed_ranks(confidence, uncertainty, weight):
    confidence_risk = 1 - confidence.float().cpu().numpy()
    uncertainty = uncertainty.float().cpu().numpy()
    return (1 - weight) * normalized_ranks(confidence_risk) + weight * normalized_ranks(uncertainty)


def loop(model, prompt, tokens, budget, start, *, strategy, seed, k, selection=None, weight=0,
         intervention=None):
    tokens = tokens.clone()
    first = len(prompt)
    mask = model.config.mask_token_id
    editable = torch.arange(len(tokens), device=tokens.device) >= first
    rng = torch.Generator(device=tokens.device).manual_seed(seed)
    commits, states, tally, probe_positions = [], {}, {"full_forwards": 0, "candidate_count": 0}, []
    previous = None
    for step in range(start, len(budget)):
        states[step] = tokens.clone()
        count = budget[step]
        if intervention is not None and step == start:
            probe_positions = intervention.tolist()
            if (intervention < first).any() or tokens[intervention].eq(mask).any():
                raise ValueError("Remask branch included a prompt or still-masked position")
            tokens[intervention] = mask
            count += len(intervention)
        logits = call(model, tokens[None], tally)[0]
        if not logits.isfinite().all():
            raise FloatingPointError("Nonfinite generation logits")
        prediction = logits.argmax(-1)
        p = logits.softmax(-1)
        confidence = p.gather(-1, prediction[:, None]).flatten()
        allowed = tokens.eq(mask) & editable
        if strategy == "random":
            score = torch.rand(len(tokens), generator=rng, device=tokens.device)
        elif strategy == "entropy":
            score = -entropy_of(p.float())
        elif strategy == "margin":
            top = logits.topk(2, dim=-1).values
            score = top[:, 0] - top[:, 1]
        elif strategy == "fusion" and weight and step % 4 == 0:
            positions = allowed.nonzero().flatten()
            uncertainty = candidate_risk(model, tokens, logits, positions, first, mask, tally, rng, k, selection)
            mixed = mixed_ranks(confidence[positions], uncertainty, weight)
            score = torch.full_like(confidence, -torch.inf, dtype=torch.float32)
            score[positions] = -torch.as_tensor(mixed, device=tokens.device, dtype=score.dtype)
        else:
            score = confidence
        choice = strongest(score, count, allowed)
        before = int(allowed.sum())
        tokens[choice] = prediction[choice]
        wanted = before - count
        if int(tokens[editable].eq(mask).sum()) != wanted:
            raise RuntimeError("Official net-unmask budget was violated")
        commits.append({"step": step, "positions": (choice - first).tolist(),
                        "ids": prediction[choice].tolist(), "confidence": confidence[choice].float().tolist(),
                        "prediction": prediction[first:].tolist(),
                        "prediction_flips": 0 if previous is None else
                        int((previous.ne(prediction) & allowed).sum())})
        previous = prediction
    if not torch.equal(tokens[:first], prompt) or tokens[editable].eq(mask).any():
        raise RuntimeError("Generation changed the prompt or left masked tokens")
    suffix = tokens[first:]
    for row in commits:
        row["different_from_final"] = sum(s != f for s, f in zip(row["prediction"], suffix.tolist(), strict=True))
    return suffix, commits, states, tally, probe_positions


def decode(tokenizer, config, tokens):
    stop = {config.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")}
    sequence = tokens.tolist()
    length = next((i for i, token in enumerate(sequence) if token in stop), len(sequence))
    return tokenizer.decode(sequence[:length], skip_special_tokens=True), length


@torch.inference_mode()
def evaluate(model, tokenizer, job, profile):
    answer = numeric_answer(job["row"]["answer"])
    prompt = prompt_ids(tokenizer, model, job["row"]["question"])[0]
    seed = stable_seed(profile["seed"], job["sample_id"])
    mask = model.config.mask_token_id
    tokens = torch.cat((prompt, prompt.new_full((profile["length"],), mask)))
    steps, k = profile["steps"], profile["k"]
    budget = transfer_counts(profile["length"], steps)
    generated, measurements, absent = [], [], []
    base_suffix = None

    def run(name, strategy="confidence", *, weight=0.0, from_state=None, intervention=None, steps=steps):
        prefix = from_state is not None
        with synchronized_measure(model.device, name, full_forwards=0, candidate_count=0,
                                  partial_layers=0, jvp_count=0, vjp_count=0) as timing:
            output, trace, states, tally, removed = loop(
                model, prompt, from_state if prefix else tokens, transfer_counts(profile["length"], steps),
                steps // 2 if prefix else 0, strategy=strategy, seed=seed, k=k, weight=weight,
                selection=job["selection"]["commitment_method"], intervention=intervention,
            )
        used = {**timing.result, **tally}
        measurements.append(used)
        response, output_length = decode(tokenizer, model.config, output)
        row = {"strategy": name, "reference": answer, "prediction": numeric_answer(response),
               "correct": answer is not None and numeric_answer(response) == answer,
               "actual_output_tokens": output_length, "generated_ids": output.tolist(),
               "intervened_positions": [position - len(prompt) for position in removed],
               "token_changes": int(output.ne(base_suffix).sum()) if base_suffix is not None else 0,
               "weight": weight, "denoising_trace": trace, "arithmetic_checks": arithmetic_checks(response),
               **used}
        generated.append(row)
        return output, states, row

    def optional(name, *args, **kwargs):
        try:
            return run(name, *args, **kwargs)
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            if isinstance(exc, torch.OutOfMemoryError):
                torch.cuda.empty_cache()
            absent.append({"method": name, "reason": type(exc).__name__, "message": str(exc)})
            return None

    base_suffix, states, baseline = run("official_confidence")
    start = time.perf_counter()
    official = official_generate()(model, prompt[None], steps=steps, gen_length=profile["length"],
                                   block_length=profile["length"], temperature=0, cfg_scale=0, mask_id=mask)
    torch.cuda.synchronize()
    measurements.append({"method": "official_exact_check", "full_forwards": steps, "forward_rows": steps, "candidate_count": 0,
                         "wall_seconds": time.perf_counter() - start, "partial_layers": 0,
                         "jvp_count": 0, "vjp_count": 0})
    if not torch.equal(official[0, len(prompt):], base_suffix):
        raise RuntimeError("deterministic equivalence failed for lambda=0 versus official generate")
    optional("random", "random")
    optional("entropy", "entropy")
    optional("margin", "margin")
    selected_weights = job["selection"].get("confirmed_generation_weights", (0.25, 0.5, 0.75, 1.0))
    for weight in selected_weights:
        optional(f"commitment_lambda_{weight}", "fusion", weight=weight)
    matched_steps = min(profile["length"], steps + math.ceil(steps / 4) * k)
    optional("compute_matched_confidence", steps=matched_steps)
    middle = states[steps // 2]
    t = {"full_forwards": 0, "candidate_count": 0}
    rng = torch.Generator(device=model.device).manual_seed(seed + 81)
    with synchronized_measure(model.device, "shared_masked_probe", full_forwards=0, candidate_count=0,
                              partial_layers=0, jvp_count=0, vjp_count=0) as timing:
        positions, scores = committed_risk(model, middle, len(prompt), mask, t, rng, k, tokenizer.all_special_ids)
    measurements.append({**timing.result, **t})
    interventions = []
    if len(positions):
        count = max(1, round(len(positions) * 0.1))
        high = scores["decision_aware"]
        scores["low_uncertainty"], scores["high_uncertainty"] = -high, high
        frozen_remask = job["selection"].get("confirmed_remask_methods")
        controls = {"random", "low_uncertainty", "high_uncertainty", "confidence_conflict", "confidence_remask"}
        interventions.append({"method": "none", "remasked_count": 0, "correct": baseline["correct"],
                              "initial_correct": baseline["correct"], "token_changes": 0,
                              "extra_forward_count": 0, "shared_probe_forward_count": 0})
        for strategy, values in scores.items():
            if frozen_remask is not None and strategy not in controls and strategy not in frozen_remask:
                continue
            select = positions[values.topk(count).indices]
            outcome = optional("remask_" + strategy, from_state=middle, intervention=select)
            if outcome is None:
                continue
            _, _, info = outcome
            baseline_continuation = steps - steps // 2
            interventions.append({
                "method": strategy, "remasked_count": count, "correct": info["correct"],
                "initial_correct": baseline["correct"], "token_changes": info["token_changes"],
                "continuation_forward_calls": info["full_forwards"],
                "extra_forward_count": info["full_forwards"] - baseline_continuation,
                "shared_probe_forward_count": t["full_forwards"],
                "extra_forward_rows": info["forward_rows"] - baseline_continuation,
                "shared_probe_forward_rows": t["forward_rows"],
                "incorrect_to_correct": not baseline["correct"] and info["correct"],
                "correct_to_incorrect": baseline["correct"] and not info["correct"],
            })
    else:
        absent.append({"method": "remasking", "reason": "no_editable_committed_targets"})
    return {"job": {key: value for key, value in job.items() if key not in {"row", "selection"}},
            "runtime": measurements, "generation": generated, "missing": absent,
            "diagnostics": {"intervention_results": interventions}}, [], {}
