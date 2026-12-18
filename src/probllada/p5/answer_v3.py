"""Conservative terminal fallbacks for an offline E3 sensitivity analysis."""

import re
from dataclasses import replace

from . import answer_v2
from .answer_extraction import _NUMBER, _SEPARATE, _body, _calculation, _plain

VERSION = "p5-numeric-v3"
_LEAD = r"(?:therefore|thus|so|hence|in conclusion)\s*[,:]\s*"
_INLINE = re.compile(rf"^{_LEAD}.{{1,120}}?\s+####\s*(.+)$", re.I)
_PREFIX = re.compile(r"^(?:####\s*)?(?:the\s+)?final\s+(?:numerical\s+)?answer\s*[:=]{1,2}\s*(.+)$", re.I)
_BRACES = re.compile(r"^####\s*\{([^{}]+)\}[.!]?$")
_NATURAL = re.compile(
    rf"^{_LEAD}[a-z][a-z'’ -]{{0,110}}?\s+"
    r"(?:is|are|was|were|has|had|needs?|costs?|equals?|will (?:have|receive|pay|need))\s+"
    r"(?P<value>[$€£+\-\d\\].*)$", re.I)
_SALE = re.compile(r"\s+ready for sale(?: on (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))?[.!]?$", re.I)
_WEEKLY = re.compile(
    rf"^(?P<rate>{_NUMBER})\s+hours?\s*/\s*weeks?\s*\*\s*(?P<weeks>{_NUMBER})"
    rf"\s+weeks?\s*=\s*(?P<hours>{_NUMBER})\s+hours?[.!]?$", re.I)


def _natural(line):
    match = _NATURAL.fullmatch(_plain(line).replace("**", ""))
    return _body(_SALE.sub("", match["value"])) if match else None


def extract(text, *, truncated=False):
    result, conflict = answer_v2.extract(text, contextual=True, truncated=truncated)
    if result.answer is not None or conflict or result.status == "conflicting_answers":
        return result, conflict
    segments = [line.strip() for line in _SEPARATE.split(text) if line.strip()]
    if not segments:
        return result, conflict
    raw = segments[-1]
    last = _plain(raw).replace("**", "")
    for pattern, rule in ((_INLINE, "inline_terminal_marker"), (_PREFIX, "terminal_answer_prefix"),
                          (_BRACES, "braced_terminal_marker")):
        if (match := pattern.fullmatch(last)) and _body(match[1]):
            revised, disagreement = answer_v2.extract(
                "\n".join([*segments[:-1], f"#### {match[1]}"]), contextual=True, truncated=truncated)
            if revised.answer is not None and not disagreement:
                return replace(revised, source_span=raw, extraction_rule=rule), False
            return result, conflict
    if result.alternatives or (truncated and not last.endswith((".", "!", "?"))):
        return result, conflict
    parsed = _natural(raw)
    rule = "expanded_terminal_conclusion"
    if not parsed and (match := _WEEKLY.fullmatch(last)):
        parsed = _calculation(f"{match['rate']} * {match['weeks']} = {match['hours']} hours")
        rule = "verified_weekly_rate_equality"
    if not parsed and last.startswith("####") and len(segments) > 1:
        prior = _natural(segments[-2])
        numbers = [_body(number) for number in re.findall(_NUMBER, last)]
        if prior and all(number and number[0] == prior[0] for number in numbers):
            parsed, raw, rule = prior, segments[-2], "conclusion_before_damaged_marker"
    if not parsed:
        return result, conflict
    value, unit = parsed
    return replace(result, answer=value, status="parsed", source_span=raw, extraction_rule=rule,
                   ambiguous=False, alternatives=[value], reason=None, unit=unit), False
