"""Shared forward accounting, protected lookahead and matched interventions."""

import time
from dataclasses import astuple, dataclass, replace

import torch

from probllada.p2fix.data import stable_seed
from probllada.p2fix.generation import transfer_counts
from probllada.p2fix.probes import entropy_of
from probllada.p2fix.statistics import normalized_ranks

from .probes import audit, competitor_branches, layout, native_rollout, proposal, rng, target_groups
from .readouts import Readouts


class BudgetExceeded(RuntimeError):
    pass


class Forward:
    def __init__(self, model, *, batch=4, extra_rows=None, extra_seconds=None, deadline=None):
        self.model = model
        self.batch = batch
        self.extra_rows = extra_rows
        self.extra_seconds = extra_seconds
        self.deadline = deadline
        self.calls = self.rows = self.probe_rows = self.jvp = self.vjp = self.candidate_rows = 0
        self.seconds = self.probe_seconds = 0.

    def remaining(self, rows):
        return (self.extra_rows is None or self.probe_rows + rows <= self.extra_rows) and (
            self.extra_seconds is None or self.probe_seconds < self.extra_seconds)

    def stream(self, tokens, *, kind="base"):
        extra = kind != "base"
        if extra and not self.remaining(len(tokens)):
            raise BudgetExceeded("Probe budget exhausted")
        for batch in tokens.split(self.batch):
            if self.deadline is not None and time.monotonic() >= self.deadline:
                raise TimeoutError("Experiment deadline reached before next forward")
            if extra and not self.remaining(len(batch)):
                raise BudgetExceeded("Probe wall-clock budget exhausted")
            if batch.is_cuda:
                torch.cuda.synchronize(batch.device)
            start = time.perf_counter()
            self.calls += 1
            self.rows += len(batch)
            self.probe_rows += len(batch) if extra else 0
            self.candidate_rows += len(batch) if kind == "candidate" else 0
            result = self.model(batch, use_cache=False).logits
            if batch.is_cuda:
                torch.cuda.synchronize(batch.device)
            elapsed = time.perf_counter() - start
            self.seconds += elapsed
            self.probe_seconds += elapsed if extra else 0.
            yield result

    def __call__(self, tokens, *, kind="base"):
        return torch.cat(list(self.stream(tokens, kind=kind)))

    def record(self):
        return {"full_forwards": self.calls, "forward_rows": self.rows, "probe_rows": self.probe_rows,
                "candidate_rows": self.candidate_rows, "jvp_count": self.jvp, "vjp_count": self.vjp,
                "synchronized_forward_seconds": self.seconds, "probe_seconds": self.probe_seconds}


def grouped_probe(state, logits, positions, config, forward, *, seed, progress=0., grouping="interleaved",
                  anchors=None, adaptive=False, guide=None, competitors=None, cache=None, namespace=None):
    """Each target receives scores only from its own masked group."""
    mask = torch.zeros_like(state.editable)
    mask[positions] = True
    groups = target_groups(mask, config.group_count, grouping, rng(state.tokens.device, seed))
    by_position = {}
    records = []
    for group in groups:
        protected = torch.zeros_like(mask)
        protected[group] = True
        if config.family == "future_completion" and (state.masked & ~protected).sum() == 0 and len(group) > 1:
            groups.extend(group.split(1))
            continue
        plan = proposal(state, logits, protected, config, progress=progress, guide=guide)
        if not plan.active.any():
            records.extend({"position": int(pos), "reason": "no_eligible_context"} for pos in group)
            continue
        group_seed = stable_seed(seed, group.tolist())
        random = rng(state.tokens.device, group_seed)
        ids = anchors[group] if anchors is not None else None
        key = (namespace, state.tokens.tolist(), protected.tolist(), state.editable.tolist(), state.forbidden,
               astuple(config), group_seed, progress, grouping, adaptive, competitors,
               None if ids is None else ids.tolist(), None if guide is None else guide.tolist())
        cached = cache.get(key) if cache is not None else None
        if cached is not None:
            values, meta = cached
            records.extend([{**row, "cache_hit": True} for row in meta])
            by_position.update({int(pos): {name: logits.new_tensor(value, dtype=torch.float32)
                                           for name, value in scores.items()} for pos, scores in values.items()})
            continue
        readout = Readouts(logits[group], ids)
        candidates = None
        all_candidates = []
        try:
            if competitors:
                candidates = competitor_branches(plan, logits, competitors, random)
            elif config.horizon > 1:
                candidates = native_rollout(plan, logits, lambda x: forward(x, kind="candidate"), random)
            elif adaptive:
                candidates = plan.draw(random, count=min(2, config.candidate_count))
            else:
                candidates = plan.draw(random)
            for output in forward.stream(candidates, kind="candidate"):
                readout.update(output[:, group])
            all_candidates.append(candidates)
            if adaptive and config.horizon == 1 and not competitors and plan.rule != "deterministic_top":
                while readout.n < config.candidate_count:
                    disagreement = readout.result()["variation_ratio"].gt(0).any()
                    if not disagreement:
                        break
                    count = min(readout.n, config.candidate_count - readout.n)
                    if not forward.remaining(count):
                        break
                    more = plan.draw(random, count=count)
                    for output in forward.stream(more, kind="candidate"):
                        readout.update(output[:, group])
                    all_candidates.append(more)
        except BudgetExceeded:
            records.extend({"position": int(pos), "reason": "probe_budget"} for pos in group)
            continue
        candidates = torch.cat(all_candidates)
        if config.protect_targets and not candidates[:, group].eq(state.mask_id).all():
            raise RuntimeError("A protected target was exposed")
        stats = audit(plan, candidates)
        changed = [row["hamming"] for row in stats]
        values = readout.result()
        meta = [{"position": int(pos), "candidate_count": readout.n, "adaptive": adaptive,
                 "candidate_seed": group_seed,
                 "unique_candidates": len(torch.unique(candidates, dim=0)),
                 "changed_mean": sum(changed) / len(changed), "cache_hit": False,
                 "proposal_rule": plan.rule, "audit": stats} for pos in group]
        target_values = {int(pos): {name: value[index] for name, value in values.items()}
                         for index, pos in enumerate(group)}
        records.extend(meta)
        by_position.update(target_values)
        if cache is not None:
            cache.put(key, ({pos: {name: value.item() for name, value in values.items()}
                             for pos, values in target_values.items()}, meta))
    return by_position, records


def rank_fusion(base_risk, readout, weight):
    if weight == 0:
        return base_risk
    if not 0 <= weight <= 1:
        raise ValueError("Rank fusion weight must be in [0, 1]")
    a = normalized_ranks(base_risk.detach().float().cpu().numpy())
    b = normalized_ranks(readout.detach().float().cpu().numpy())
    return torch.as_tensor((1 - weight) * a + weight * b, device=base_risk.device, dtype=torch.float32)


@dataclass(frozen=True)
class Schedule:
    prompt_length: int
    length: int
    steps: int
    block: int

    def counts(self):
        if min(self.length, self.steps, self.block) < 1 or self.length % self.block:
            raise ValueError("Generation length must be a positive multiple of block length")
        blocks = self.length // self.block
        if self.steps % blocks or self.steps > self.length:
            raise ValueError("Steps must be divisible by the number of blocks and <= length")
        return [count for _ in range(blocks) for count in transfer_counts(self.block, self.steps // blocks)]

    def block_bounds(self, step):
        start = self.prompt_length + step // (self.steps // (self.length // self.block)) * self.block
        return start, start + self.block


@dataclass
class Generation:
    tokens: torch.Tensor
    trace: list
    states: dict
    accounting: dict
    wall_seconds: float


def initial_tokens(prompt, length, mask_id):
    return torch.cat((prompt, torch.full((length,), mask_id, device=prompt.device, dtype=prompt.dtype)))


def select(scores, eligible, count):
    if not 0 <= count <= int(eligible.sum()):
        raise ValueError("Commitment budget exceeds eligible positions")
    if count == 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)
    return scores.masked_fill(~eligible, -torch.inf).topk(count).indices


@torch.no_grad()
def generate(forward, initial, schedule, mask_id, *, strategy="confidence", seed=42, start=0,
             policy=None, first_choice=None, defer=None, remask=None, trace=True, temperature=0.):
    """Official-compatible fill with symmetric, fixed-net-budget intervention branches."""
    x = initial.clone()
    first = schedule.prompt_length
    counts = schedule.counts()
    if not 0 <= start < len(counts) or len(x) != first + schedule.length or temperature < 0:
        raise ValueError("Invalid generation state")
    device = x.device
    rows, states = [], {}
    prompt = x[:first].clone()
    started = time.perf_counter()
    for step in range(start, schedule.steps):
        step_started = time.perf_counter()
        left, right = schedule.block_bounds(step)
        in_block = (torch.arange(len(x), device=device) >= left) & (torch.arange(len(x), device=device) < right)
        if trace:
            states[step] = x.clone()
        count = counts[step]
        if remask is not None and step == start:
            if remask.unique().numel() != remask.numel() or not in_block[remask].all() or x[remask].eq(mask_id).any():
                raise ValueError("Invalid remask positions for current block")
            x[remask] = mask_id
            count += len(remask)
        allowed = x.eq(mask_id) & in_block
        uncommitted = x.eq(mask_id) & (torch.arange(len(x), device=device) >= first)
        logits = forward(x[None])[0]
        random = rng(device, stable_seed(seed, step))
        top = logits.argmax(-1)
        pred = top if temperature == 0 else (
            logits.double() - temperature * (-torch.rand(logits.shape, device=device, dtype=torch.float64,
                                                         generator=random).clamp_min(1e-12).log()).log()
        ).argmax(-1)
        p = logits.softmax(-1)
        confidence = p.gather(-1, pred[:, None]).flatten()
        margin = -logits.float().topk(2).values.diff(dim=-1).flatten()
        if strategy == "confidence":
            scores = confidence
        elif strategy == "entropy":
            scores = -entropy_of(p.float())
        elif strategy == "margin":
            scores = margin
        elif strategy == "random":
            scores = torch.rand(x.shape, device=device, generator=random)
        else:
            raise ValueError(f"Unknown baseline {strategy}")
        meta = []
        if policy is not None:
            scores, meta = policy(x, logits, allowed, scores, confidence, margin, step, count, forward)
        actual_allowed = allowed.clone()
        remaining_in_block = int(allowed.sum()) - count
        if defer is not None and step < defer[1] and remaining_in_block > 0:
            actual_allowed[defer[0]] = False
        if first_choice is not None and step == start:
            choice = torch.as_tensor(first_choice, device=device, dtype=torch.long)
            if len(choice) != count or choice.unique().numel() != count or not actual_allowed[choice].all():
                raise ValueError("Matched intervention violated the eligible fixed budget")
        else:
            choice = select(scores, actual_allowed, count)
        if pred[choice].eq(mask_id).any():
            raise RuntimeError("Deterministic equivalence or generation gate: model selected the mask token")
        x[choice] = pred[choice]
        if trace:
            positions = uncommitted.nonzero().flatten()
            rows.append({"step": step, "progress": step / schedule.steps, "positions": positions.tolist(),
                         "top1": top[positions].tolist(), "confidence": confidence[positions].float().tolist(),
                         "margin": margin[positions].tolist(), "committed": choice.tolist(),
                         "commit_ids": x[choice].tolist(), "probe": meta,
                         "step_wall_seconds": time.perf_counter() - step_started})
    if not torch.equal(x[:first], prompt) or x[first:].eq(mask_id).any():
        raise RuntimeError("Generation violated the prompt or left masks")
    for row in rows:
        row["future_matches_final"] = [int(x[pos]) == token for pos, token in
                                       zip(row["positions"], row["top1"], strict=True)]
    return Generation(x, rows, states, forward.record(), time.perf_counter() - started)


def baseline_match(initial, schedule, step, mask, scores, *, target=None, matching=None):
    left, right = schedule.block_bounds(step)
    available = torch.zeros_like(initial, dtype=torch.bool)
    available[left:right] = initial[left:right].eq(mask)
    count = schedule.counts()[step]
    if int(available.sum()) <= count:
        return None
    chosen = select(scores, available, count)
    target = int(chosen[-1]) if target is None else int(target)
    if target not in chosen.tolist():
        raise ValueError("Counterfactual target should be a baseline commit")
    available[chosen] = False
    matching = scores if matching is None else matching
    replacement = int((matching - matching[target]).abs().masked_fill(~available, torch.inf).argmin())
    return target, replacement, [int(pos) for pos in chosen if int(pos) != target]


def counterfactual(make_forward, tokens, schedule, mask_id, step, pair, *, delay=1, seed=42, policy=None):
    if delay not in (1, 2):
        raise ValueError("Use a predeclared 1- or 2-step delay")
    target, replacement, common = pair
    return {
        "commit_now": generate(make_forward(), tokens, schedule, mask_id, start=step, seed=seed,
                               policy=policy, first_choice=[*common, target]),
        "defer": generate(make_forward(), tokens, schedule, mask_id, start=step, seed=seed,
                          policy=policy, first_choice=[*common, replacement], defer=(target, step + delay)),
    }


def score_remasking(state, logits_function, config, forward, positions, seed, *, method,
                    progress=.5, group_count=4):
    scores, details = {}, []
    targets = torch.zeros_like(state.editable)
    targets[positions] = True
    random = rng(state.tokens.device, seed)
    for group in target_groups(targets, group_count, "interleaved", random):
        before = state.tokens
        masked = before.clone()
        masked[group] = state.mask_id
        probe_state = state.with_tokens(masked)
        logits = logits_function(masked[None])[0]
        original = before[group]
        support = logits[group].float().softmax(-1)
        anchor = support.gather(-1, original[:, None]).flatten()
        competitor = logits[group].float().clone().scatter_(-1, original[:, None], -torch.inf).amax(-1)
        margin = logits[group, original].float() - competitor
        if method == "random":
            value = torch.rand(len(group), device=masked.device, generator=random)
        elif method == "masked_confidence":
            value = 1 - anchor
        elif method == "masked_margin_conflict":
            value = -margin
        else:
            values, meta = grouped_probe(probe_state, logits, group, replace(config, group_count=1), forward,
                                         seed=stable_seed(seed, group.tolist()), anchors=before, progress=progress)
            details.extend(meta)
            value = torch.stack([values[int(pos)][method] if int(pos) in values else 1 - anchor[i]
                                 for i, pos in enumerate(group)])
        scores.update({int(pos): val for pos, val in zip(group, value, strict=True)})
    return scores, details
