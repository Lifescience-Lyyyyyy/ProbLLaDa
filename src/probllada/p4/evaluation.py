"""Frozen P4 development units, answer policies, and paired statistics."""

import json
import math
import random
import re
import statistics
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import chain

import numpy as np

from probllada.assets import RUNS
from probllada.p2fix.data import partitions
from probllada.p2fix.generation import NUMBER, numeric_answer as legacy_answer
from probllada.p2fix.statistics import bootstrap, summarize


def split_pool(pool, excluded, exploration=32, confirmation=256, seed=10417):
    unique = sorted(set(pool) - set(excluded))
    if exploration < 0 or confirmation < 0 or len(unique) < exploration + confirmation:
        raise ValueError("Insufficient untouched statistical units")
    selected = random.Random(seed).sample(unique, exploration + confirmation)
    return {"exploration": selected[:exploration], "confirmation": selected[exploration:]}


def development(seed=10417, *, runs=RUNS):
    tables, previous, docs = partitions()
    old_gsm = set().union(*previous["gsm8k"].values())
    old_wiki = {docs["wikitext103"][i] for group in previous["wikitext103"].values() for i in group}
    for pattern in ("p2fix-*/results/p2fix/manifest.jsonl", "p3-*/results/p2fix/manifest.jsonl"):
        for path in sorted(runs.glob(pattern)):
            for line in path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                dataset, sample = row.get("dataset"), row.get("sample_id")
                if sample is None:
                    continue
                if dataset == "gsm8k":
                    old_gsm.add(sample)
                elif dataset == "wikitext103":
                    old_wiki.add(docs[dataset][sample])
    folds = split_pool(range(len(tables["gsm8k"])), old_gsm, seed=seed)
    return tables, folds, {
        "seed": seed, "gsm8k_split": "train", "historical_gsm8k_units_excluded": len(old_gsm),
        "historical_wikitext_articles_excluded": len(old_wiki),
        "wikitext_p4_available": len(set(docs["wikitext103"].values()) - old_wiki - {-1}),
        "legacy_wiki_recovery": previous["wikitext103"]["legacy"],
        "legacy_wiki_article_ids": {str(i): docs["wikitext103"][i]
                                    for i in previous["wikitext103"]["legacy"]},
        "official_test": "sealed", "partitions": folds,
    }


def parse_number(text):
    match = re.fullmatch(r"\s*\$?\s*(" + NUMBER + r")(?:\s*/\s*(" + NUMBER + r"))?\s*[.!]?\s*", text)
    if match is None:
        return None
    try:
        value = Fraction(match[1].replace(",", ""))
        return str(value / Fraction(match[2].replace(",", ""))) if match[2] else str(value)
    except (ValueError, ZeroDivisionError):
        return None


def answer_extractors(text):
    upstream = re.search(r"#### (-?[0-9.,]+)", text)
    hashes = re.findall(r"(?m)^\s*####\s*([^\n]*)", text)
    explicit = re.finditer(
        r"(?im)^[ \t]*(?:(?:the[ \t]+)?(?:final[ \t]+answer|answer)[ \t]*(?:is\b[ \t]*[:=]?|[:=])"
        r"|(?:therefore|thus|hence|upon calculation,[ \t]*we find)[ \t]*:)[ \t]*([^\n]+)", text)
    boxed = re.finditer(r"\\boxed\{([^{}]+)\}", text)
    final = max(chain(explicit, boxed), key=lambda match: match.start(), default=None)
    marked = parse_number(hashes[-1]) if hashes else None
    answer = marked if marked is not None else parse_number(final[1]) if final is not None else None
    official = upstream[1].replace(",", "") if upstream else None
    return {"official_compatible": official, "explicit_final": answer, "legacy_last_number": legacy_answer(text)}


def answer_record(tokenizer, output, prompt_length, expected, *, eos_ids):
    output = output[prompt_length:].tolist()
    end = next((i for i, token in enumerate(output) if token in eos_ids), None)
    text = tokenizer.decode(output[:end], skip_special_tokens=True)
    versions = answer_extractors(text)
    ref_versions = answer_extractors(expected)
    reference = ref_versions["explicit_final"] or parse_number(expected)
    if reference is None:
        raise ValueError("Missing valid reference answer")
    scored = versions["explicit_final"]
    return {"generated_ids": output, "text": text, "reference_answer": reference, "answer": scored,
            "correct": scored == reference, "exact_match": int(scored == reference),
            "first_eos": end, "actual_length": len(output) if end is None else end,
            "truncated": end is None, "parse_failure": scored is None,
            "official_exact_match": (versions["official_compatible"] is not None and
                                     versions["official_compatible"] == ref_versions["official_compatible"]),
            "legacy_correct": versions["legacy_last_number"] == reference,
            "extractors_disagree": len({scored, versions["legacy_last_number"],
                                        parse_number(versions["official_compatible"] or "")}) > 1, **versions}


def exact_mcnemar(gained, lost):
    if min(gained, lost) < 0:
        raise ValueError("Discordant counts must be nonnegative")
    n = gained + lost
    # Exact Binomial(n, 1/2) tail using Python's arbitrary-precision integers.
    return min(1., (2 * sum(math.comb(n, i) for i in range(min(gained, lost) + 1))) / (1 << n))


def paired(rows, *, seed=42, resamples=2000):
    valid = [row for row in rows if row["baseline_correct"] is not None and row["method_correct"] is not None]
    if resamples < 1:
        raise ValueError("Bootstrap resample count must be positive")
    grouped = defaultdict(list)
    for row in valid:
        grouped[row["cluster"]].append(int(row["method_correct"]) - int(row["baseline_correct"]))
    gains = sum(d == 1 for v in grouped.values() for d in v)
    losses = sum(d == -1 for v in grouped.values() for d in v)
    result = {"pairs": len(valid), "missing_pairs": len(rows) - len(valid), "clusters": len(grouped),
              "incorrect_to_correct": gains, "correct_to_incorrect": losses,
              "paired_difference": (gains - losses) / len(valid) if valid else None,
              "mcnemar_exact_p": exact_mcnemar(gains, losses) if valid else None,
              "bootstrap_seed": seed, "bootstrap_resamples": resamples, "lo": None, "hi": None}
    if len(grouped) > 1:
        bins = sorted(grouped)
        counts = np.array([len(grouped[x]) for x in bins])
        totals = np.array([sum(grouped[x]) for x in bins])
        draws = np.random.default_rng(seed).multinomial(len(bins), np.full(len(bins), 1 / len(bins)), resamples)
        result["lo"], result["hi"] = np.quantile((draws @ totals) / (draws @ counts), (.025, .975)).tolist()
    return result


def utility_summary(rows, seed=42, resamples=2000):
    scored = paired(rows, seed=seed, resamples=resamples)
    valid = [r for r in rows if r["baseline_correct"] is not None and r["method_correct"] is not None]
    interventions = [r for r in valid if r.get("intervened", True)]
    gained, lost = scored["incorrect_to_correct"], scored["correct_to_incorrect"]
    latency = [r["extra_seconds"] for r in valid if r.get("extra_seconds") is not None]
    return {**scored, "beneficial_precision": gained / len(interventions) if interventions else None,
            "harmful_rate": lost / len(interventions) if interventions else None,
            "median_extra_seconds": statistics.median(latency) if latency else None}


def compare_scores(rows, baseline_by_token, *, seed, resamples):
    return {**summarize(rows), **bootstrap(rows, baseline_by_token, resamples, seed)}


def compute_matches(candidate, baseline):
    updates = ("length", "batch", "backend", "precision", "block")
    fixed = all(candidate.get(k) is not None and candidate.get(k) == baseline.get(k) for k in updates)
    elapsed = baseline.get("wall_seconds")
    ratio = candidate["wall_seconds"] / elapsed if elapsed else None
    return {"protocol_match": fixed, "same_steps": candidate.get("steps") == baseline.get("steps"),
            "same_forward_rows": candidate.get("forward_rows") == baseline.get("forward_rows"),
            "same_candidate_rows": candidate.get("candidate_rows") == baseline.get("candidate_rows"),
            "latency_ratio": ratio, "latency_within_10_percent": .9 <= ratio <= 1.1 if ratio is not None else None}


def diversity(rows):
    from .covariance import pass_at_k
    if not rows:
        raise ValueError("Expected generated candidates")
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    votes = Counter(r["answer"] for r in rows if r["answer"] is not None)
    majority = votes.most_common(1)[0][0] if votes else None
    differences = [
        sum(x != y for x, y in zip(a["generated_ids"], b["generated_ids"], strict=True))
        for i, a in enumerate(rows) for b in rows[i + 1:]
    ]
    return {**{f"pass_at_{k}": pass_at_k(n, correct, k) for k in (1, 4, 8) if k <= n},
            "candidate_count": n, "correct_candidates": correct, "unique_final_answers": len(votes),
            "unique_correct_solutions": len({r["text"] for r in rows if r["correct"]}),
            "mean_pairwise_token_difference": statistics.mean(differences) if differences else None,
            "majority_answer": majority, "majority_correct": majority == rows[0]["reference_answer"]}
