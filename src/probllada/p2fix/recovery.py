"""Recovery jobs with shared Monte Carlo batches and per-token outputs."""

import math
import re
import time
from collections import defaultdict
from fractions import Fraction

import torch

from probllada.adapter import Adapter
from .data import arithmetic_questions, partitions, state
from .decision import gaussian_flip, pair_variance, risks
from .probes import entropy_of, forward_hidden, full_mc, lexical_support, probing


def jobs(profile):
    tables, ids, docs = partitions()
    diagnostic = profile["diagnostic_states"]
    for name, cohorts in ids.items():
        for part, indices in cohorts.items():
            count = profile["legacy" if part == "legacy" else "new_text"]
            for ordinal, sample in enumerate(indices[:count]):
                for ratio in (0.25, 0.5, 0.75) if part == "legacy" or count >= 8 else (0.5,):
                    yield {
                        "key": f"text-{name}-{part}-{sample}-{ratio}", "dataset": name,
                        "partition": part, "split": "train" if name == "gsm8k" else "validation",
                        "sample_id": sample, "cluster": f"{name}:{docs[name][sample]}", "task": "text",
                        "ratio": ratio, "row": tables[name][sample],
                        "screen": ratio == 0.5 and ordinal < diagnostic and part != "confirmation",
                        "structured": ratio == 0.5 and ordinal == 0 and part == "exploration" and diagnostic >= 8,
                    }
    for part in ("exploration", "confirmation"):
        for ordinal, sample in enumerate(ids["gsm8k"][part][:profile["new_solution"]]):
            for ratio in (0.25, 0.5, 0.75) if profile["new_solution"] >= 8 else (0.5,):
                yield {
                    "key": f"solution-gsm8k-{part}-{sample}-{ratio}", "dataset": "gsm8k",
                    "partition": part, "split": "train", "sample_id": sample,
                    "cluster": f"gsm8k:{sample}", "task": "solution",
                    "ratio": ratio, "row": tables["gsm8k"][sample],
                    "screen": ratio == 0.5 and ordinal < diagnostic and part == "exploration",
                    "structured": ratio == 0.5 and ordinal == 0 and part == "exploration",
                }
    for n, row in enumerate(arithmetic_questions(profile["arithmetic"], profile["seed"])):
        part = "exploration" if n % 2 == 0 else "confirmation"
        yield {"key": f"arithmetic-{n}", "dataset": "controlled", "partition": part, "split": "synthetic",
               "sample_id": n, "cluster": f"controlled:{n}", "task": "arithmetic",
               "ratio": 1.0, "row": row, "screen": False}


def synchronized_measure(device, method, **counts):
    """Report wall and CUDA-event latency for the same synchronized region."""
    class Measurement:
        def __enter__(self):
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            self.started = time.perf_counter()
            self.before = torch.cuda.Event(enable_timing=True)
            self.after = torch.cuda.Event(enable_timing=True)
            self.before.record()
            return self

        def __exit__(self, *_):
            self.after.record()
            torch.cuda.synchronize(device)
            self.result = {
                "method": method, **counts, "wall_seconds": time.perf_counter() - self.started,
                "cuda_event_seconds": self.before.elapsed_time(self.after) / 1000,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            }
    return Measurement()


def selected_groups(targets, count):
    positions = targets.nonzero(as_tuple=True)[0]
    for subset in positions.tensor_split(min(count, len(positions))):
        mask = torch.zeros_like(targets)
        mask[subset] = True
        yield mask


def probe_plan(s, job):
    tau = float(s.targets.sum() / s.editable.sum())
    clipped = min(0.9, max(0.1, tau))
    yield "original", "original", clipped, s.targets
    yield "context", "context", clipped, s.targets
    if not job["screen"]:
        return
    for label, value in [("current", tau), *[(str(v), v) for v in (0.05, 0.1, 0.25, 0.5)]]:
        yield f"original_tau_{label}", "original", value, s.targets
    # Keep costly single-target references to the first two ordered targets per diagnostic state.
    for mask in list(selected_groups(s.targets, int(s.targets.sum())))[:2]:
        yield "self", "self", clipped, mask
        yield "context_self_matched", "context", clipped, mask
        yield "single_target", "single_target", clipped, mask
    for groups in (2, 4, 8):
        for mask in selected_groups(s.targets, groups):
            yield f"grouped_{groups}", "grouped", clipped, mask
    for label in ("weighted_confidence", "weighted_entropy", "categorical", "local", "mixed"):
        yield label, label, clipped, s.targets


@torch.inference_mode()
def recover(model, tokenizer, job, profile, batch_size, *, deep=None, selected_method=None):
    prep = time.perf_counter()
    s = state(tokenizer, model, job)
    blocks = len(model.model.transformer.blocks)
    depths = deep.depths(blocks) if deep and job["screen"] else (8,)
    if selected_method is not None:
        depths = tuple(sorted({8, selected_method["boundary"]}))
    runtime, missing, records, candidates, tensors, diagnostics = [], [], [], [], {}, defaultdict(list)
    cpu_prep = time.perf_counter() - prep
    with synchronized_measure(model.device, "anchor", full_forwards=1, candidate_count=0,
                              partial_layers=0, jvp_count=0, vjp_count=0) as timing:
        logits, anchor = forward_hidden(model, s.tokens[None], depths)
        logits, anchor = logits[0], {key: value[0] for key, value in anchor.items()}
        confidence, prediction = logits.float().softmax(dim=-1).max(dim=-1)
        entropy = entropy_of(logits.float().softmax(dim=-1))
        margin = -logits.float().topk(2, dim=-1).values.diff(dim=-1).squeeze(-1)
        if not logits.isfinite().all():
            raise FloatingPointError("Nonfinite anchor logits")
    runtime.append(timing.result)
    mask_id = model.config.mask_token_id

    def record(scores, targets, initialization, propagation, k=0, boundary=-1, group=0, reason=None):
        positions = targets.nonzero(as_tuple=True)[0]
        if len(positions) == 0:
            raise ValueError("No positions in score export")
        base = [x[positions].cpu().tolist() for x in (s.reference, prediction, confidence, entropy, margin)]
        meta = {key: job[key] for key in ("sample_id", "dataset", "split", "task", "partition", "cluster")}
        for readout, score in scores.items():
            if len(score) != len(positions):
                raise ValueError(f"Invalid score shape for {readout}")
            for idx, (pos, value) in enumerate(zip(positions.tolist(), score.tolist(), strict=True)):
                ref, pred, conf, ent, m = (column[idx] for column in base)
                finite = math.isfinite(value)
                records.append({
                    **meta, "state_id": job["key"], "mask_ratio": job["ratio"], "position": pos,
                    "token_kind": s.kinds[pos], "reference_token_id": ref, "predicted_token_id": pred,
                    "is_error": ref != pred, "confidence": conf, "entropy": ent, "margin": m,
                    "initialization_method": initialization, "propagation_method": propagation,
                    "boundary_layer": boundary, "candidate_count": k, "readout_method": readout,
                    "uncertainty_score": value if finite else None,
                    "missing_reason": None if finite else reason or "nonfinite_score",
                    "seed": s.seed, "probe_group": group,
                })

    record({"confidence": 1 - confidence[s.targets], "entropy": entropy[s.targets],
            "negative_margin": -margin[s.targets]}, s.targets, "anchor", "none")
    forbidden = sorted(set(tokenizer.all_special_ids) | {mask_id})
    sources = lexical_support(logits, forbidden, 32)
    p2_reference = None
    groups = defaultdict(int)
    numbers = {}

    def numeric_token(token):
        if token not in numbers:
            text = tokenizer.decode([token]).strip()
            numbers[token] = Fraction(text) if re.fullmatch(r"[+-]?\d+(?:\.\d+)?", text) else None
        return numbers[token]

    for label, family, tau, targets in probe_plan(s, job):
        group = groups[label]
        groups[label] += 1
        probe = probing(family, s.tokens, s.editable, targets, mask_id, confidence, entropy, tau)
        if not probe.eligible.any():
            missing.append({"method": label, "group": group, "reason": "no_eligible_context",
                            "target_count": int(targets.sum()), "positions": targets.nonzero().flatten().tolist()})
            record({"hidden_std": torch.full((int(targets.sum()),), torch.nan)}, targets,
                   label, "full_mc", profile["prefixes"][-1], blocks, group, "no_eligible_context")
            continue
        prefixes = profile["prefixes"]
        if label == "original" and job["screen"]:
            prefixes = profile["reference_prefixes"]
        elif label not in {"original", "context"}:
            prefixes = [prefixes[1]]
        depth_list = depths if label == "original" else (8,)
        calls = sum(math.ceil((right - left) / batch_size)
                    for left, right in zip([0, *prefixes[:-1]], prefixes, strict=True))
        with synchronized_measure(model.device, label, full_forwards=calls, forward_rows=prefixes[-1],
                                  candidate_count=prefixes[-1],
                                  partial_layers=0, jvp_count=0, vjp_count=0) as timing:
            mc = full_mc(model, s.tokens, logits, anchor["final"], targets, probe, mask_id=mask_id,
                         prefixes=prefixes, depths=depth_list, batch_size=batch_size, seed=s.seed + 7,
                         support=sources[:2], keep_factors_at=24 if deep and label == "original"
                         and 24 in depth_list else None)
        runtime.append(timing.result)
        for k, result in mc.items():
            record(result["scores"], targets, label, "full_mc", k, blocks, group)
            diagnostics["initialization_results"].append({"method": label, "group": group, "k": k,
                                                           "tau": tau, "eligible": int(probe.eligible.sum()),
                                                           "changed_tokens": result["changed_tokens_per_candidate"]})
        largest = mc[prefixes[-1]]
        selected_positions = targets.nonzero().flatten().tolist()
        numerical_disagreement = []
        for pos, candidate_ids in zip(selected_positions, largest["candidate_top1"], strict=True):
            original_num = numeric_token(int(prediction[pos]))
            same_category = [numeric_token(token) for token in candidate_ids]
            differing = sum(value is not None and value != original_num for value in same_category)
            numerical_disagreement.append(differing / len(candidate_ids) if original_num is not None else torch.nan)
        record({"different_numeric_token_fraction": torch.tensor(numerical_disagreement)}, targets,
               label, "full_mc", prefixes[-1], blocks, group, "anchor_token_not_numeric")
        candidates.append({"method": label, "group": group, "positions": selected_positions, "k": prefixes[-1],
                           **{name: largest[name] for name in ("candidate_top1", "candidate_anchor_probability",
                                                               "candidate_fixed_margin", "candidate_top2_margin",
                                                               "competitor_ids", "competitor_margin_mean",
                                                               "competitor_margin_variance")}})
        if label in {"original", "context"}:
            for depth in (8, "final"):
                mean, variance = largest["moments"][depth]
                key = f"{label}.{depth}"
                tensors[f"{key}.mean"] = mean.cpu().contiguous()
                tensors[f"{key}.variance"] = variance.cpu().contiguous()
        if label == "original" and (job["screen"] or selected_method is not None):
            p2_reference = largest
    if (job["screen"] and job["partition"] == "legacy") or selected_method is not None:
        adapter = Adapter(model)
        with synchronized_measure(model.device, "v0_rerun", full_forwards=1, forward_rows=1, candidate_count=4,
                                  partial_layers=32, jvp_count=0, vjp_count=0) as timing:
            v0 = adapter.analyse(s.tokens[None], prediction[None], s.editable[None], count=4, seed=4242)
            if not torch.equal(logits, v0["output"].logits[0]):
                raise RuntimeError("deterministic equivalence failed in V0 reference")
        runtime.append(timing.result)
        record({"hidden_std": v0["boundary"][0, s.targets].sqrt().mean(-1)}, s.targets,
               "original_v0", "boundary", 4, 8)
        record({"hidden_std": v0["final"][0, s.targets].sqrt().mean(-1)}, s.targets,
               "original_v0", "diagonal_p0", 4, 8)
        decisions(model, s, logits, v0["final"][0], record, diagnostics, "original_v0", "diagonal_p0", 8, 4)
    if selected_method is not None and p2_reference is not None:
        deep.confirm(model, s, logits, p2_reference, record, diagnostics, runtime, forbidden, selected_method)
    elif deep and p2_reference is not None:
        deep.run(model, s, logits, anchor, p2_reference, sources, record, diagnostics, runtime, missing, batch_size,
                 structured=job.get("structured", False), forbidden=forbidden)
    return {"job": {key: value for key, value in job.items() if key != "row"},
            "missing": missing, "candidate_traces": candidates, "diagnostics": dict(diagnostics),
            "runtime": runtime, "cpu_prepare_seconds": cpu_prep}, records, tensors


def decisions(model, s, logits, variance, record, diagnostics, init, method, depth, count,
              *, shift=None, sources=None):
    target_logits = logits[s.targets].float()
    top = target_logits.topk(16, dim=-1)
    margin = top.values[:, :1] - top.values[:, 1:]
    lm_head = model.get_output_embeddings().weight.detach()
    selected = variance[s.targets]
    result, direction = pair_variance(lm_head, top.indices, selected)
    measures = risks(margin, result, direction, final_shift=shift[s.targets] if shift is not None else None,
                     components={name: value[s.targets] for name, value in sources.items()} if sources else None,
                     joint_seed=(selected, s.seed))
    m, var = margin[:, 0], result[:, 0]
    rng = torch.Generator(device=variance.device).manual_seed(s.seed + 99)
    controls = {
        "constant_variance": var.mean().expand_as(var),
        "shuffled_variance": var[torch.randperm(len(var), device=var.device, generator=rng)],
        "isotropic_variance": (direction[:, 0].square().sum(dim=-1) * selected.mean(dim=-1)),
    }
    for label, value in controls.items():
        measures[label + "_margin"] = gaussian_flip(m, value)
        diagnostics["negative_controls"].append({"method": method, "control": label, "boundary": depth,
                                                  "mean_variance": value.mean().item()})
    record(measures, s.targets, init, method, count, depth)
