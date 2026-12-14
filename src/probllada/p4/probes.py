"""One explicit proposal API for recovery, generation and covariance checks."""

from dataclasses import dataclass, replace

import torch

from probllada.p2fix.probes import entropy_of

FAMILIES = {"legacy_p2fix_replacement", "original_corrected", "context_deletion",
            "future_completion", "categorical_replacement"}


@dataclass(frozen=True)
class ProbeConfig:
    family: str = "future_completion"
    mask_rate: float = .25
    completion_rate: float = .25
    candidate_count: int = 4
    temperature: float = 1.
    top_k: int = 0
    horizon: int = 1
    group_count: int = 4
    preserve_visible: bool = True
    protect_targets: bool = True
    strength: str = "fixed"
    affected_count: int | None = None
    selection: str = "uniform"
    lexical: str = "greedy"
    locality: str = "global"
    window: int = 8

    def __post_init__(self):
        if self.family not in FAMILIES or self.strength not in {
            "fixed", "current", "clipped", "schedule", "fixed_count"
        } or self.lexical not in {"greedy", "categorical", "top_k", "temperature"}:
            raise ValueError("Unknown proposal family, strength or lexical law")
        if self.selection not in {"uniform", "confidence_top", "confidence", "margin", "entropy",
                                  "high_attention", "low_attention", "decision_gradient"}:
            raise ValueError("Unknown selection rule")
        if self.locality not in {"global", "local"} or min(self.candidate_count, self.horizon, self.group_count) < 1:
            raise ValueError("Invalid proposal dimensions")
        if not all(0 <= p <= 1 for p in (self.mask_rate, self.completion_rate)) or self.temperature <= 0:
            raise ValueError("Invalid probability or temperature")
        if self.affected_count is not None and self.affected_count < 0 or self.top_k < 0 or self.window < 0:
            raise ValueError("Invalid count or window")
        if self.lexical == "top_k" and self.top_k == 0:
            raise ValueError("Top-k lexical sampling requires k > 0")
        if self.family == "future_completion" and (not self.preserve_visible or not self.protect_targets):
            raise ValueError("Future completion must preserve visible tokens and mask protected targets")
        if not self.preserve_visible and self.family not in {"legacy_p2fix_replacement", "categorical_replacement"}:
            raise ValueError("Visible replacement requires an explicitly named proposal")


@dataclass(frozen=True)
class Layout:
    tokens: torch.Tensor
    mask_id: int
    editable: torch.Tensor
    prompt: torch.Tensor
    padding: torch.Tensor
    special: torch.Tensor
    forbidden: tuple

    @property
    def masked(self):
        return self.editable & self.tokens.eq(self.mask_id)

    @property
    def visible(self):
        return self.editable & self.tokens.ne(self.mask_id)

    def with_tokens(self, tokens):
        return replace(self, tokens=tokens)


def layout(tokens, mask_id, *, editable=None, prompt=None, padding=None, special_ids=()):
    if tokens.ndim != 1 or tokens.dtype != torch.long:
        raise ValueError("Expected one sequence of token IDs")
    empty = torch.zeros_like(tokens, dtype=torch.bool)
    prompt = empty if prompt is None else prompt
    padding = empty if padding is None else padding
    editable = ~empty if editable is None else editable
    if any(mask.shape != tokens.shape or mask.dtype != torch.bool for mask in (prompt, padding, editable)):
        raise ValueError("Position masks must be boolean and aligned to tokens")
    special = empty.clone()
    for token in special_ids:
        if token != mask_id:
            special |= tokens.eq(token)
    return Layout(tokens, mask_id, editable & ~prompt & ~padding & ~special, prompt, padding, special,
                  tuple(sorted(set(special_ids) | {mask_id})))


def rng(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def target_groups(targets, count, method, generator):
    if count < 1:
        raise ValueError("Expected at least one target group")
    positions = targets.nonzero().flatten()
    if not len(positions):
        return []
    if method == "single":
        return list(positions.split(1))
    count = min(count, len(positions))
    if method == "random":
        positions = positions[torch.randperm(len(positions), device=positions.device, generator=generator)]
    elif method == "interleaved":
        return [positions[i::count] for i in range(count)]
    elif method != "contiguous":
        raise ValueError("Unknown target grouping")
    return list(positions.tensor_split(count))


def lexical_support(logits, forbidden, mode, temperature, top_k):
    allowed = [i for i in forbidden if 0 <= i < logits.shape[-1]]
    clean = logits.float().clone()
    clean[..., allowed] = -torch.inf
    if len(allowed) >= clean.shape[-1] or not torch.isfinite(clean).any(dim=-1).all():
        raise ValueError("No allowed finite lexical token")
    width = 1 if mode == "greedy" else min(top_k, clean.shape[-1] - len(allowed)) if mode == "top_k" else 0
    if width:
        values, ids = clean.topk(width, dim=-1)
    else:
        values = clean
        ids = torch.arange(clean.shape[-1], device=clean.device).expand_as(clean)
    return ids, (values / temperature).softmax(-1)


@dataclass
class Proposal:
    config: ProbeConfig
    state: Layout
    protected: torch.Tensor
    active: torch.Tensor
    base: torch.Tensor
    ids: torch.Tensor
    probs: torch.Tensor
    rates: torch.Tensor
    count: int | None
    rule: str
    weights: torch.Tensor | None
    argmax: torch.Tensor
    guide: torch.Tensor | None

    def selections(self, count, generator):
        n = int(self.active.sum())
        device = self.active.device
        shape = (count, n)
        if not n:
            return torch.zeros(shape, dtype=torch.bool, device=device)
        if self.count is None:
            if self.config.family == "legacy_p2fix_replacement":
                return torch.rand((count, len(self.active)), device=device, generator=generator)[:, self.active] < self.rates
            return torch.rand(shape, device=device, generator=generator) < self.rates
        if self.rule == "deterministic_top":
            return self.rates.bool().expand(shape)
        if self.count == 0 or self.count == n:
            return torch.full(shape, self.count == n, dtype=torch.bool, device=device)
        if self.weights is None:
            pick = torch.rand(shape, device=device, generator=generator).topk(self.count, dim=-1).indices
        else:
            pick = torch.multinomial(self.weights.expand(shape), self.count, replacement=False, generator=generator)
        return torch.zeros(shape, dtype=torch.bool, device=device).scatter_(1, pick, True)

    def draw(self, generator, count=None):
        count = self.config.candidate_count if count is None else count
        if count < 1:
            raise ValueError("Expected at least one candidate")
        if self.rule == "deterministic_top" and self.ids.shape[-1] == 1:
            count = 1
        selected = self.selections(count, generator)
        candidates = self.base.expand(count, -1).clone()
        if self.active.any():
            if self.config.family in {"future_completion", "categorical_replacement"}:
                draws = torch.multinomial(self.probs, count, replacement=True, generator=generator)
                values = self.ids.gather(-1, draws).T
            else:
                values = torch.full_like(selected, self.state.mask_id, dtype=torch.long)
            candidates[:, self.active] = torch.where(selected, values, candidates[:, self.active])
        if self.config.protect_targets:
            candidates[:, self.protected] = self.state.mask_id
        if not torch.equal(candidates[:, ~self.state.editable],
                           self.state.tokens[~self.state.editable].expand(count, -1)):
            raise RuntimeError("Proposal modified immutable tokens")
        return candidates


def proposal(state, logits, targets, config=ProbeConfig(), *, progress=0., guide=None):
    if logits.ndim != 2 or logits.shape[0] != len(state.tokens) or targets.shape != state.tokens.shape:
        raise ValueError("Expected aligned logits, tokens and targets")
    if targets.dtype != torch.bool or (targets & ~state.masked).any():
        raise ValueError("Protected targets must be editable and currently masked")
    if not 0 <= progress <= 1:
        raise ValueError("Denoising progress must be in [0, 1]")
    family, tokens = config.family, state.tokens
    if family in {"legacy_p2fix_replacement", "original_corrected"}:
        active = state.editable
    elif family == "context_deletion":
        active = state.visible
    elif family == "future_completion" or config.preserve_visible:
        active = state.masked
    else:
        active = state.editable
    active = active & (~targets if config.protect_targets else True)
    if config.locality == "local" and targets.any():
        positions = targets.nonzero().flatten()
        xi = torch.arange(len(tokens), device=tokens.device)
        active &= (xi[:, None] - positions).abs().amin(-1) <= config.window
    greedy = lexical_support(logits, state.forbidden, "greedy", 1., 1)[0].squeeze(-1)
    base = tokens.clone()
    if family == "legacy_p2fix_replacement":
        # This named control preserves the historical whole-sequence argmax replacement.
        base[active] = logits.argmax(-1)[active]
    elif family == "original_corrected":
        fill = active & state.masked
        base[fill] = greedy[fill]
    if config.protect_targets:
        base[targets] = state.mask_id
    nominal = config.completion_rate if family == "future_completion" else config.mask_rate
    current = int(state.masked.sum()) / max(1, int(state.editable.sum()))
    probability = {"fixed": nominal, "current": current, "clipped": min(.9, max(.1, current)),
                   "schedule": nominal * (1 - progress), "fixed_count": nominal}[config.strength]
    n = int(active.sum())
    count = None
    weights = None
    rates = torch.full((n,), probability, dtype=torch.float32, device=logits.device)
    rule = "independent_bernoulli"
    if config.selection != "uniform" or config.strength == "fixed_count":
        count = min(n, config.affected_count if config.affected_count is not None else round(probability * n))
        if config.selection == "uniform":
            rates.fill_(count / max(1, n))
            rule = "uniform_without_replacement"
        else:
            selected_logits = logits[active].float()
            p = selected_logits.softmax(-1)
            if config.selection.startswith(("high_attention", "low_attention", "decision_gradient")):
                if guide is None or guide.shape != tokens.shape or not guide.isfinite().all():
                    raise ValueError(f"{config.selection} requires one finite score per position")
                weights = guide[active].float()
                if config.selection == "low_attention" and n:
                    weights = weights.max() - weights
            elif config.selection == "margin":
                weights = -selected_logits.topk(2, dim=-1).values.diff(dim=-1).flatten()
            elif config.selection == "entropy":
                weights = entropy_of(p)
            else:
                weights = p.amax(-1)
            if config.selection == "confidence_top":
                rates.zero_()
                rates[weights.topk(count).indices] = 1
                rule = "deterministic_top"
            else:
                weights = weights.clamp_min(1e-8)
                # The normalized weights are selection weights, not inclusion probabilities.
                rates.fill_(torch.nan)
                rule = "weighted_without_replacement"
    mode = config.lexical
    if family == "categorical_replacement" and mode == "greedy":
        mode = "categorical"
    ids, probs = lexical_support(logits[active], state.forbidden, mode, config.temperature, config.top_k)
    return Proposal(config, state, targets, active, base, ids, probs, rates, count, rule,
                    weights, logits.argmax(-1), guide)


def audit(plan, candidates):
    s = plan.state
    visible, masked = s.visible, s.masked
    changed = candidates.ne(s.tokens)
    result = []
    for cand, different in zip(candidates, changed, strict=True):
        replacement = different & visible & cand.ne(s.mask_id)
        result.append({
            "visible_tokens": int(visible.sum()),
            "visible_prediction_disagreement": int((plan.argmax.ne(s.tokens) & visible).sum()),
            "visible_replacements": int(replacement.sum()),
            "visible_replacement_rate": float(replacement.sum() / visible.sum()) if visible.any() else None,
            "argmax_visible_disagreement_rate": float((plan.argmax.ne(s.tokens) & visible).sum() /
                                                      visible.sum()) if visible.any() else None,
            "new_masks": int((different & cand.eq(s.mask_id)).sum()),
            "new_visible": int((masked & cand.ne(s.mask_id)).sum()),
            "protected_changed": bool(different[plan.protected].any()),
            "prompt_changed": bool(different[s.prompt].any()),
            "padding_changed": bool(different[s.padding].any()),
            "special_changed": bool(different[s.special].any()),
            "hamming": int(different.sum()),
            "active_positions": int(plan.active.sum()),
            "configured_count": plan.count,
            "selection_rule": plan.rule,
            "selection_weights": plan.weights.tolist() if plan.rule == "weighted_without_replacement" else None,
            "nominal_mean_inclusion": (float(plan.rates.mean()) if len(plan.rates) and
                                       plan.rates.isfinite().all() else None),
        })
    return result


def native_rollout(plan, initial_logits, forward, generator):
    """Target-constrained rollout with new logits after each partial completion."""
    config = plan.config
    if config.family != "future_completion":
        raise ValueError("Rollout requires a future-completion proposal")
    if not plan.active.any():
        return plan.draw(generator, count=1)
    deterministic = plan.rule == "deterministic_top" and plan.ids.shape[-1] == 1
    rows = plan.state.tokens.expand(1 if deterministic else config.candidate_count, -1).clone()
    probabilities = 1 - (1 - config.completion_rate) ** (1 / config.horizon)
    count = plan.count
    if count is not None:
        base, remainder = divmod(count, config.horizon)
    step_logits = initial_logits.expand(len(rows), -1, -1)
    for step in range(config.horizon):
        per_step = replace(config, candidate_count=1, horizon=1, completion_rate=probabilities,
                           affected_count=None if count is None else base + (step < remainder))
        for idx, (row, logits) in enumerate(zip(rows, step_logits, strict=True)):
            step_plan = proposal(plan.state.with_tokens(row), logits, plan.protected, per_step,
                                 guide=plan.guide)
            rows[idx] = step_plan.draw(generator)[0]
        if step + 1 < config.horizon and (rows.eq(plan.state.mask_id) & plan.active).any():
            step_logits = forward(rows)
        else:
            break
    return rows


def competitor_branches(plan, logits, selector, generator):
    positions = plan.active.nonzero().flatten()
    if not len(positions):
        return plan.state.tokens[None]
    scores = logits[positions].float()
    if selector == "high_entropy":
        chosen = entropy_of(scores.softmax(-1)).argmax()
    elif selector == "low_margin":
        chosen = scores.topk(2, dim=-1).values.diff(dim=-1).flatten().argmax()
    elif selector == "random":
        chosen = torch.randint(len(positions), (), device=scores.device, generator=generator)
    else:
        raise ValueError("Unknown competitor position selector")
    pos = positions[chosen]
    ids, _ = lexical_support(logits[pos][None], plan.state.forbidden, "top_k", 1, 2)
    rows = plan.state.tokens.expand(ids.numel(), -1).clone()
    rows[:, pos] = ids.flatten()
    return rows
