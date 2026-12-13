"""Matched perturbations and online whole-vocabulary Monte Carlo readouts."""

from contextlib import ExitStack
from dataclasses import dataclass

import torch
import torch.nn.functional as F


class OnlineMoments:
    """Merge batched FP32 moments and keep both covariance normalizations explicit."""

    def __init__(self):
        self.n = 0
        self.mean = self.m2 = None

    def update(self, batch):
        batch = batch.float()
        n = len(batch)
        mean = batch.mean(dim=0)
        m2 = (batch - mean).square().sum(dim=0)
        if self.n:
            delta = mean - self.mean
            m2 = self.m2 + m2 + delta.square() * (self.n * n / (self.n + n))
            mean = self.mean + delta * (n / (self.n + n))
        self.n += n
        self.mean, self.m2 = mean, m2

    def variance(self, *, unbiased=True):
        return self.m2 / (self.n - int(unbiased))


def lexical_support(logits, forbidden, k):
    clean = logits.float().clone()
    clean[..., list(forbidden)] = -torch.inf
    values, ids = clean.topk(k, dim=-1)
    mass = (values - clean.logsumexp(dim=-1, keepdim=True)).exp().sum(dim=-1)
    return ids, values.softmax(dim=-1), mass


def embedding_moments(embedding, ids, p, tokens, active, mask_id, tau):
    """Return mean and covariance factors for independent token-local mixtures."""
    vectors = embedding[ids].float()
    lexical_mean = (p[..., None] * vectors).sum(dim=-2)
    mask = embedding[mask_id].float()
    fraction = torch.as_tensor(tau, device=embedding.device, dtype=torch.float32).expand_as(active)
    lexical = (vectors - lexical_mean[..., None, :]) * (p * (1 - fraction[..., None])).sqrt()[..., None]
    corruption = (lexical_mean - mask) * (fraction * (1 - fraction)).sqrt()[..., None]
    mean = torch.lerp(lexical_mean, mask, fraction[..., None])
    mean = torch.where(active[..., None], mean, embedding[tokens].float())
    return mean, lexical * active[..., None, None], corruption * active[..., None]


@dataclass
class Probe:
    name: str
    eligible: torch.Tensor
    preserve_masks: bool
    rates: torch.Tensor
    replace: torch.Tensor | None = None
    sample_lexical: bool = False

    def draw(self, tokens, clean, mask_id, count, generator, support=None):
        if self.preserve_masks:
            base = tokens.expand(count, -1).clone()
        else:
            base = torch.where(self.eligible, clean, tokens).expand(count, -1).clone()
        if self.sample_lexical:
            ids, p = support
            chosen = torch.multinomial(p, count, replacement=True, generator=generator).T
            lexical = ids.T.gather(0, chosen)
            base = torch.where(self.eligible, lexical, base)
        draws = torch.rand(base.shape, device=base.device, generator=generator) < self.rates
        if self.replace is not None:
            base = torch.where(self.replace & ~draws, base, tokens)
        else:
            base.masked_fill_(draws & self.eligible, mask_id)
        return base


def probing(name, tokens, editable, targets, mask_id, confidence, entropy, tau):
    visible = editable & tokens.ne(mask_id)
    if name in {"context", "weighted_confidence", "weighted_entropy", "local"}:
        eligible, preserve = visible, True
    elif name in {"grouped", "single_target"}:
        eligible, preserve = editable & ~targets, False
    elif name == "self":
        eligible, preserve = targets, False
    else:
        eligible, preserve = editable, False
    if name == "local":
        positions = targets.nonzero(as_tuple=True)[0]
        distances = (torch.arange(len(tokens), device=tokens.device)[:, None] - positions).abs()
        eligible = eligible & (distances.min(dim=-1).values <= 8)
    rates = torch.full(tokens.shape, tau, device=tokens.device)
    weights = {"weighted_confidence": 1 - confidence, "weighted_entropy": entropy}.get(name)
    if weights is not None and eligible.any():
        # Calibrate the expected masking rate even when large weights saturate at one.
        weights = weights.clamp_min(1e-5)
        low, high = 0.0, 1.0 / weights[eligible].min().item()
        for _ in range(20):
            mid = (low + high) / 2
            if (weights[eligible] * mid).clamp_max(1).mean().item() < tau:
                low = mid
            else:
                high = mid
        rates = (weights * ((low + high) / 2)).clamp_max(1)
    return Probe(name, eligible, preserve, rates,
                 replace=eligible if name == "categorical" else None,
                 sample_lexical=name in {"categorical", "mixed"})


def forward_hidden(model, tokens, depths):
    """Batch ordinary full forward passes, capturing only the selected block inputs."""
    backbone = model.model.transformer
    layers = len(backbone.blocks)
    captures = {}

    def hook(depth):
        def save(_module, args):
            captures[depth] = args[0]
        return save

    with ExitStack() as stack:
        for depth in depths:
            if not 0 <= depth <= layers:
                raise ValueError(f"Invalid boundary {depth}")
            module = backbone.ln_f if depth == layers else backbone.blocks[depth]
            stack.callback(module.register_forward_pre_hook(hook(depth)).remove)
        stack.callback(backbone.ln_f.register_forward_hook(
            lambda _module, _args, out: captures.__setitem__("final", out)
        ).remove)
        logits = model(tokens, use_cache=False).logits
    return logits, captures


def entropy_of(p):
    return torch.special.entr(p).sum(dim=-1)


def js(p, q):
    middle = (p + q) * 0.5
    return entropy_of(middle) - (entropy_of(p) + entropy_of(q)) * 0.5


@torch.inference_mode()
def full_mc(model, tokens, anchor_logits, anchor_hidden, targets, probe, *, mask_id,
            prefixes, depths, batch_size, seed, support=None, keep_factors_at=None):
    positions = targets.nonzero(as_tuple=True)[0]
    anchor_logp = anchor_logits[positions].float().log_softmax(dim=-1)
    anchor_p = anchor_logp.exp()
    top = anchor_logp.topk(16, dim=-1)
    ids = top.indices
    original_margin = top.values[..., :1] - top.values[..., 1:]
    predicted = anchor_logits.argmax(dim=-1)
    rng = torch.Generator(device=tokens.device).manual_seed(seed)
    moments = {depth: OnlineMoments() for depth in (*depths, "final")}
    totals = torch.zeros_like(anchor_p)
    sum_entropy = torch.zeros_like(anchor_p[..., 0])
    sum_kl, sum_js, sum_distance, close_token_count = (torch.zeros_like(sum_entropy) for _ in range(4))
    top_ids, original_probs, margins, moving_margins, factors = [], [], [], [], []
    snapshots, seen, changed_count = {}, 0, 0
    embedding = model.model.transformer.wte.weight.detach()
    anchor_embed = embedding[ids[:, 0]].float()
    for prefix in prefixes:
        while seen < prefix:
            count = min(batch_size, prefix - seen)
            proposals = probe.draw(tokens, predicted, mask_id, count, rng, support)
            changed_count += proposals.ne(tokens).sum().item()
            logits, hidden = forward_hidden(model, proposals, depths)
            selected = logits[:, positions].float()
            logp = selected.log_softmax(dim=-1)
            probability = logp.exp()
            if not probability.isfinite().all():
                raise FloatingPointError("Nonfinite probability in Monte Carlo candidate")
            measures = selected.gather(-1, ids.unsqueeze(0).expand(count, -1, -1))
            margins.append((measures[..., :1] - measures[..., 1:]).cpu())
            tops = selected.topk(2, dim=-1)
            top_ids.append(tops.indices[..., 0].cpu())
            moving_margins.append((tops.values[..., 0] - tops.values[..., 1]).cpu())
            original_probs.append(probability.gather(-1, ids[None, :, :1].expand(count, -1, -1)).squeeze(-1).cpu())
            totals.add_(probability.sum(dim=0))
            sum_entropy.add_(entropy_of(probability).sum(dim=0))
            sum_kl.add_((probability * (logp - anchor_logp)).sum(dim=-1).sum(dim=0))
            sum_js.add_(js(probability, anchor_p).sum(dim=0))
            distance = 1 - F.cosine_similarity(embedding[tops.indices[..., 0]].float(),
                                               anchor_embed.unsqueeze(0), dim=-1)
            sum_distance.add_(distance.sum(dim=0))
            close_token_count.add_((distance.le(0.1) & tops.indices[..., 0].ne(ids[:, 0])).sum(dim=0))
            for depth, moment in moments.items():
                moment.update(hidden[depth])
            if keep_factors_at is not None and len(factors) < 16:
                factors.extend(hidden[keep_factors_at][:16 - len(factors)].clone().unbind(dim=0))
            seen += count
        mean_p = totals / seen
        entropy = entropy_of(mean_p)
        snapshot = {
            "moments": {key: (m.mean.clone(), m.variance()) for key, m in moments.items()},
            "scores": mc_scores(
                moments["final"], anchor_hidden[positions], positions, ids.cpu(), original_margin.cpu(),
                torch.cat(top_ids), torch.cat(original_probs), torch.cat(margins),
                entropy.cpu(), (entropy - sum_entropy / seen).clamp_min(0).cpu(),
                (sum_kl / seen).cpu(), (sum_js / seen).cpu(), js(mean_p, anchor_p).cpu(),
                (sum_distance / seen).cpu(), top.values[:, 0].exp().cpu(),
            ),
            "changed_tokens_per_candidate": changed_count / seen,
        }
        snapshot["scores"]["different_embedding_near_fraction"] = (close_token_count / seen).cpu()
        if prefix == prefixes[-1]:
            all_margins = torch.cat(margins)
            snapshot["candidate_top1"] = torch.cat(top_ids).T.tolist()
            snapshot["candidate_anchor_probability"] = torch.cat(original_probs).T.tolist()
            snapshot["candidate_fixed_margin"] = all_margins[:, :, 0].T.tolist()
            snapshot["candidate_top2_margin"] = torch.cat(moving_margins).T.tolist()
            snapshot["competitor_ids"] = ids.cpu().tolist()
            snapshot["competitor_margin_mean"] = all_margins.mean(dim=0).tolist()
            snapshot["competitor_margin_variance"] = all_margins.var(dim=0).tolist()
            if factors:
                deviations = torch.stack(factors).float()
                snapshot["factors"] = (deviations - deviations.mean(dim=0)) / (len(factors) - 1) ** 0.5
        snapshots[prefix] = snapshot
    return snapshots


def mc_scores(moment, anchor, positions, ids, margin, tops, probs, margins,
              predictive, mi, kl, js_mean, js_consensus, embedding_distance, confidence):
    v = moment.variance()[positions].cpu()
    rms = v.mean(dim=-1).sqrt()
    anchor_rms = anchor.float().square().mean(dim=-1).sqrt().cpu().clamp_min(1e-12)
    delta = (moment.mean[positions] - anchor).cpu()
    shift = delta.square().mean(dim=-1).sqrt()
    binary = margins[..., 0]
    margin_sd = binary.std(dim=0)
    avg_p = probs.mean(dim=0)
    result = {
        "hidden_std": v.sqrt().mean(dim=-1), "hidden_rms": rms, "hidden_relative": rms / anchor_rms,
        "flip": tops.ne(ids[:, 0]).float().mean(dim=0),
        "variation_ratio": torch.tensor([1 - row.unique(return_counts=True)[1].max().item() / len(row)
                                         for row in tops.T]),
        "anchor_probability_loss": 1 - avg_p, "anchor_probability_sd": probs.std(dim=0),
        "confidence_delta": confidence - avg_p, "lower_confidence_risk": 1 - probs.quantile(0.1, dim=0),
        "predictive_entropy": predictive, "probe_mi": mi,
        "margin_mean_risk": -binary.mean(dim=0), "margin_variance": margin_sd.square(),
        "margin_flip": binary.lt(0).float().mean(dim=0),
        "margin_standardized": -binary.mean(dim=0) / margin_sd.clamp_min(1e-12),
        "margin_lower_risk": -binary.quantile(0.1, dim=0),
        "mean_kl": kl, "mean_js": js_mean, "consensus_js": js_consensus,
        "mean_shift_rms": shift, "mean_shift_l2": delta.norm(dim=-1),
        "mean_shift_relative": shift / anchor_rms, "mean_shift_over_sd": shift / rms.clamp_min(1e-12),
        "mean_shift_decision": margin[:, 0] - binary.mean(dim=0),
        "embedding_distance": embedding_distance,
    }
    for k in (2, 4, 8, 16):
        result[f"restricted_flip_top{k}"] = margins[..., :k - 1].lt(0).any(dim=-1).float().mean(dim=0)
    return result
