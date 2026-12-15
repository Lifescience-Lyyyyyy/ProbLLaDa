"""Versioned terminal extraction and the pinned GSM8K reference contract."""

import re
from dataclasses import replace

from .answer_extraction import (ExtractionResult, _CONCLUSION, _MARKER, _NATURAL, _SEPARATE,
                               _body, _calculation, _group, _number, _plain, answer_protocols)

VERSION = "p5-numeric-v2"
FINAL = re.compile(r"(?m)^\s*####[ \t]+([^\n]+?)\s*$")
CORRECTION = re.compile(r"(?i)^(?:correction|corrected(?: answer)?|actually|rather)\s*[:,]\s*")
INTRO = re.compile(r"(?i)^(?:after\s+[^,]{1,75},\s*|(?:therefore|so|hence|thus)[,:]?\s+)")


def reference(text):
    """Read the dataset's final official marker without prediction heuristics."""
    line = text.rstrip().splitlines()[-1] if text.strip() else ""
    match = FINAL.fullmatch(line)
    try:
        answer = str(_number(match[1].strip())) if match else None
    except ValueError:
        answer = None
    return {"original_reference": text, "canonical_reference": answer, "reference_valid": answer is not None,
            "reference_rule": "gsm8k_terminal_marker"}


def extract(text, *, contextual=False, truncated=False):
    segments = [line.strip() for line in _SEPARATE.split(text) if line.strip()]
    entries = []
    invalid_terminal = False
    for i, raw in enumerate(segments):
        piece = _plain(raw)
        corrected = bool(CORRECTION.match(piece))
        clean = CORRECTION.sub("", piece)
        candidates = []
        if piece.startswith("####"):
            candidates.append((5, "gsm8k_marker", piece[4:]))
        for token in re.finditer(r"\\boxed\s*", piece):
            value = _group(piece, token.end())
            if value:
                candidates.append((4, "latex_boxed", value[0]))
            elif i == len(segments) - 1:
                invalid_terminal = True
        for marker in _MARKER.finditer(clean):
            payload = clean[marker.end():]
            if not payload.lstrip("$ ").startswith(r"\boxed"):
                candidates.append((3, "answer_marker", payload))
        if lead := _CONCLUSION.match(clean):
            tail=clean[lead.end():]
            if _body(tail):
                candidates.append((2,"conclusion_marker",tail))
        for priority, rule, payload in candidates:
            value = _body(payload)
            if value:
                entries.append((priority, i, rule, value, raw, corrected))
            elif i == len(segments) - 1:
                invalid_terminal = True

    if not entries and segments and not invalid_terminal:
        raw = segments[-1]
        last = INTRO.sub("", _plain(raw))
        if not truncated or text.rstrip().endswith((".", "!", "?")):
            natural = _NATURAL.fullmatch(last)
            if natural and (value := _body(natural["value"])):
                entries.append((2, len(segments)-1, "terminal_natural_statement", value, raw, False))
            elif contextual:
                # An equation in prose must be the complement of a bounded concluding statement.
                expression = natural["value"] if natural else last
                if value := _calculation(expression):
                    entries.append((1, len(segments)-1, "verified_terminal_equality", value, raw, False))

    baseline = ExtractionResult(status="truncated" if truncated else "no_answer")
    if not entries:
        if invalid_terminal and not truncated:
            baseline = replace(baseline, status="invalid_number", source_span=segments[-1])
        return baseline, False

    priority, index, rule, (answer, unit), span, corrected = max(entries, key=lambda row: row[:2])
    alternatives = list(dict.fromkeys(row[3][0] for row in entries))
    units = {row[3][1] for row in entries if row[3][1]}
    conflict = len(alternatives) > 1 or len(units) > 1
    resolves = corrected or any(row[5] and row[3][0] == answer for row in entries)
    same_strength_conflict = len({
        (row[3][0], row[3][1]) for row in entries if row[0] == priority
    }) > 1
    newer_conflict = any(row[1] > index and row[3][0] != answer for row in entries)
    if invalid_terminal and index < len(segments)-1:
        return ExtractionResult(status="truncated" if truncated else "ambiguous", ambiguous=True,
                                source_span=segments[-1], alternatives=alternatives), conflict
    if conflict and (newer_conflict or (not resolves and (priority < 4 or same_strength_conflict))):
        return ExtractionResult(status="conflicting_answers", ambiguous=True, source_span=span,
                                extraction_rule=rule, alternatives=alternatives), True
    return ExtractionResult(answer, "parsed", span, rule, False, alternatives,
                            reason="explicit_self_correction" if resolves else None, unit=unit), conflict


def protocols(text, *, truncated=False):
    results = answer_protocols(text, truncated=truncated)
    conflicts = {}
    for key, contextual in (("E2", False), ("E3", True)):
        results[key], conflicts[key] = extract(text, contextual=contextual, truncated=truncated)
    return results, conflicts
