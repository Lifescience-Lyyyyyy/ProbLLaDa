"""Tie-aware error detection and paired, original-document bootstrap."""

from collections import defaultdict

import numpy as np


def identity(row):
    return tuple(row[key] for key in (
        "initialization_method", "propagation_method", "boundary_layer", "candidate_count", "readout_method"
    ))


def row_key(row):
    return row["state_id"], row["position"]


class Ranked:
    def __init__(self, labels, scores, clusters=None):
        self.order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
        scores = np.asarray(scores, dtype=np.float64)[self.order]
        self.labels = np.asarray(labels, dtype=np.float64)[self.order]
        self.starts = np.flatnonzero(np.r_[True, scores[:-1] != scores[1:]]) if len(scores) else np.array([], dtype=int)
        self.clusters = None if clusters is None else np.asarray(clusters)[self.order]
        self.scores = scores

    def counts(self, multiplicities=None):
        if not len(self.starts):
            return np.array([]), np.array([])
        weights = np.ones(len(self.labels)) if multiplicities is None else multiplicities[self.clusters]
        return np.add.reduceat(weights, self.starts), np.add.reduceat(weights * self.labels, self.starts)

    def discrimination(self, multiplicities=None):
        n, e = self.counts(multiplicities)
        total, pos = n.sum(), e.sum()
        if not total or not pos:
            return None, None
        ranks, tp = n.cumsum(), e.cumsum()
        neg = total - pos
        auc = float(np.sum((n - e) * (tp - 0.5 * e)) / (pos * neg)) if neg else None
        ap = float(np.sum(e * np.divide(tp, ranks, out=np.zeros_like(tp), where=ranks > 0)) / pos)
        return auc, ap

    def batch_discrimination(self, multiplicities):
        """Apply the same tied-score ranks to a bounded batch of bootstrap draws."""
        weights = multiplicities[:, self.clusters]
        n = np.add.reduceat(weights, self.starts, axis=1)
        e = np.add.reduceat(weights * self.labels[None, :], self.starts, axis=1)
        ranks, tp = n.cumsum(axis=1), e.cumsum(axis=1)
        total, positives = ranks[:, -1], tp[:, -1]
        negatives = total - positives
        numerator = ((n - e) * (tp - 0.5 * e)).sum(axis=1)
        auc = np.divide(numerator, positives * negatives, out=np.full(len(n), np.nan),
                        where=(positives > 0) & (negatives > 0))
        precision = np.divide(tp, ranks, out=np.zeros_like(tp, dtype=float), where=(ranks > 0))
        ap = np.divide((e * precision).sum(axis=1), positives, out=np.full(len(n), np.nan), where=positives > 0)
        return auc, ap

    def metrics(self, calibrated=False):
        auc, ap = self.discrimination()
        n, e = self.counts()
        total = int(n.sum())
        result = {"auroc": auc, "auprc": ap, "scored_tokens": total, "error_count": int(e.sum())}
        if not total:
            return result
        result["error_prevalence"] = float(e.sum() / total)
        worst = np.minimum(n, np.clip(5 - (n.cumsum() - n), 0, None))
        result["precision_at_5"] = float((worst * e / n).sum() / worst.sum())
        # Expected risk within each score tie, retaining from lowest to highest risk.
        ordered_error = np.repeat((e / n)[::-1], n[::-1].astype(int))
        curve = ordered_error.cumsum() / np.arange(1, 1 + total)
        for percent in (25, 50, 75, 100):
            result[f"risk_at_{percent}"] = float(curve[max(1, total * percent // 100) - 1])
        result["aurc"] = float(curve.mean())
        if calibrated:
            if not np.logical_and(0 <= self.scores, self.scores <= 1).all():
                raise ValueError("Probability calibration requires scores in [0, 1]")
            result["brier"] = float(np.mean((self.scores - self.labels) ** 2))
            bins = np.minimum(9, np.floor(self.scores * 10).astype(int))
            result["calibration_error"] = float(np.abs(np.bincount(
                bins, weights=self.scores - self.labels, minlength=10
            )).sum() / total)
        return result


def summarize(rows, calibrated=False):
    valid = [row for row in rows if row["uncertainty_score"] is not None]
    labels, scores = [r["is_error"] for r in valid], [r["uncertainty_score"] for r in valid]
    pooled = Ranked(labels, scores).metrics(calibrated)
    by_state = defaultdict(list)
    for row in valid:
        by_state[row["state_id"]].append(row)
    macro = [Ranked([r["is_error"] for r in items], [r["uncertainty_score"] for r in items]).discrimination()
             for items in by_state.values()]
    for idx, metric in enumerate(("auroc", "auprc")):
        use = [pair[idx] for pair in macro if pair[idx] is not None]
        pooled[f"macro_{metric}"] = float(np.mean(use)) if use else None
        pooled[f"macro_{metric}_states"] = len(use)
    return {"clusters": len({row["cluster"] for row in valid}), "states": len(by_state),
            "missing_scores": len(rows) - len(valid), **pooled}


def bootstrap(rows, baseline, count, seed):
    """Paired shared-token AUROC/AP differences resampling original documents."""
    valid = [r for r in rows if r["uncertainty_score"] is not None and row_key(r) in baseline]
    clusters = sorted({r["cluster"] for r in valid})
    if len(clusters) < 2:
        return {"clusters": len(clusters), "tokens": len(valid), "ci_missing": "fewer_than_two_clusters"}
    index = {key: idx for idx, key in enumerate(clusters)}
    ids, labels = [index[r["cluster"]] for r in valid], [r["is_error"] for r in valid]
    a = Ranked(labels, [r["uncertainty_score"] for r in valid], ids)
    b = Ranked(labels, [baseline[row_key(r)] for r in valid], ids)
    actual, reference = a.discrimination(), b.discrimination()
    resamples = np.random.default_rng(seed).multinomial(len(clusters), np.full(len(clusters), 1 / len(clusters)), size=count)
    deltas = [[], []]
    absolute = [[], []]
    for start in range(0, count, 32):
        weights = resamples[start:start + 32]
        paired = zip(a.batch_discrimination(weights), b.batch_discrimination(weights), strict=True)
        for idx, (x, y) in enumerate(paired):
            eligible = np.isfinite(x) & np.isfinite(y)
            deltas[idx].extend((x[eligible] - y[eligible]).tolist())
            absolute[idx].extend(x[eligible].tolist())
    result = {"clusters": len(clusters), "tokens": len(valid), "bootstrap_resamples": count}
    for idx, key in enumerate(("auroc", "auprc")):
        for name, values in ((key, absolute[idx]), (f"delta_{key}", deltas[idx])):
            lo, hi = np.quantile(values, (0.025, 0.975)) if values else (None, None)
            result[name + "_lo"] = None if lo is None else float(lo)
            result[name + "_hi"] = None if hi is None else float(hi)
        result[key] = actual[idx]
        result[f"delta_{key}"] = None if actual[idx] is None or reference[idx] is None else actual[idx] - reference[idx]
        result[f"{key}_valid_resamples"] = len(deltas[idx])
    return result


def normalized_ranks(values):
    a = np.asarray(values, dtype=float)
    order = np.argsort(a, kind="stable")
    _, starts, lengths = np.unique(a[order], return_index=True, return_counts=True)
    ranks = np.empty_like(a)
    ranks[order] = np.repeat(starts + (lengths - 1) / 2, lengths)
    return ranks / max(len(a) - 1, 1)


def logistic(x, y):
    center, scale = x.mean(axis=0), x.std(axis=0).clip(1e-6)
    standardized = (x - center) / scale
    design = np.c_[np.ones(len(x)), standardized]
    penalty = np.eye(design.shape[-1]) * 0.01
    penalty[0, 0] = 0
    beta = np.zeros(design.shape[-1])
    for _ in range(25):
        p = 1 / (1 + np.exp(-(design @ beta).clip(-35, 35)))
        grad = (design.T @ (p - y)) / len(x) + penalty @ beta
        hess = (design.T * (p * (1 - p))) @ design / len(x) + penalty
        step = np.linalg.solve(hess, grad)
        beta -= step
        if np.linalg.norm(step) < 1e-8:
            break
    return center, scale, beta


def fuse(rows, method):
    """Train once on exploration rows. Return new, separately labeled score rows."""
    valid = [r for r in rows if r["uncertainty_score"] is not None and r["partition"] != "legacy"]
    if not valid:
        return [], {}
    by_state = defaultdict(list)
    for row in valid:
        by_state[row["state_id"]].append(row)
    output, fits = [], {}
    for state in by_state.values():
        uncertainty = normalized_ranks([r["uncertainty_score"] for r in state])
        for prefix, base in (("confidence", [1 - r["confidence"] for r in state]),
                             ("margin", [-r["margin"] for r in state])):
            for row, score in zip(state, (normalized_ranks(base) + uncertainty) / 2, strict=True):
                output.append({**row, "readout_method": f"{prefix}_rank_fusion", "initialization_method":
                               f"{method[0]}:{method[-1]}", "uncertainty_score": float(score)})
    train = np.array([r["partition"] == "exploration" for r in valid])
    y = np.array([r["is_error"] for r in valid], dtype=float)
    if len(np.unique(y[train])) < 2 or len({r["cluster"] for r in valid if r["partition"] == "exploration"}) < 2:
        return output, fits
    info = np.array([[1 - r["confidence"], r["uncertainty_score"]] for r in valid])
    for name, x in (("logistic_fusion", info), ("logistic_confidence_only", info[:, :1])):
        center, scale, beta = logistic(x[train], y[train])
        fits[name] = {"mean": center.tolist(), "scale": scale.tolist(), "coefficients": beta.tolist(),
                      "train_clusters": len({r["cluster"] for r in valid if r["partition"] == "exploration"})}
        p = 1 / (1 + np.exp(-(np.c_[np.ones(len(x)), (x - center) / scale] @ beta).clip(-35, 35)))
        for row, score in zip(valid, p, strict=True):
            output.append({**row, "readout_method": name, "initialization_method": f"{method[0]}:{method[-1]}",
                           "uncertainty_score": float(score)})
    return output, fits
