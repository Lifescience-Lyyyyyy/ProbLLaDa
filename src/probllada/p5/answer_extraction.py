"""Numeric conclusion extraction. Extractors never see the reference."""

import ast
import operator
import re
from dataclasses import dataclass, field
from fractions import Fraction

VERSION = "p5-numeric-v1"
_NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d{1,3})?"
_VALUE = re.compile(rf"^([$€£])?\s*({_NUMBER})(?:\s*/\s*({_NUMBER}))?(?![\d.,/])")
_SEPARATE = re.compile(r"(?<=[.!?])\s+(?=[A-Z*\\])|\n+")
_MARKER = re.compile(
    r"(?i)(?:^|(?<=[\s,;]))(?:the\s+)?(?:final\s+(?:numerical\s+)?answer|answer)"
    r"\s*(?:(?:is\s*)+[:=]?|[:=])\s*"
)
_DECIMAL = re.compile(rf"^{_NUMBER}$")
_UNIT = re.compile(r"(?i)^(%|[a-z][a-z-]*(?:\s+[a-z][a-z-]*){0,3})$")
_NATURAL = re.compile(
    r"(?i)^(?:(?:so|therefore|thus|hence|in conclusion|in total)[,:]\s*)?"
    r"(?:[a-z][a-z'’-]*(?:\s+[a-z][a-z'’-]*){0,8})\s+"
    r"(?:needs?|has|have|had|is|are|was|were|gets?|costs?|earns?|uses?|"
    r"requires?|receives?|pays?|buys?|sells?|saves?|spends?|made|makes?|left|weighs?|"
    r"totals?|equals?|amounts?\s+to|will\s+(?:receive|pay|have|make|need|be))\s+(?:exactly\s+)?"
    r"(?P<value>[$€£+\-.\d\\].*)$"
)
_CONCLUSION = re.compile(r"(?i)^(?:therefore|thus|hence|so|in total|upon calculation,\s*we find)\s*:\s*")
_UNITS = {
    "$": "usd", "dollar": "usd", "usd": "usd", "€": "eur", "euro": "eur",
    "£": "gbp", "pound sterling": "gbp", "feet": "foot", "ft": "foot",
    "inches": "inch", "percent": "%", "percentage": "%", "hrs": "hour",
    "hr": "hour", "mins": "minute", "min": "minute", "secs": "second",
    "cm": "centimeter", "km": "kilometer", "m": "meter",
}


@dataclass(frozen=True)
class ExtractionResult:
    answer: str | None = None
    status: str = "no_answer"
    source_span: str | None = None
    extraction_rule: str = "none"
    ambiguous: bool = False
    alternatives: list[str] = field(default_factory=list)
    reason: str | None = None
    unit: str | None = None


def normalize_unit(unit):
    if not unit:
        return None
    unit = re.sub(r"\s+(?:in total|altogether|tall|long|wide|left|each|per person)$", "", unit.casefold().strip())
    stem = unit[:-1] if unit.endswith("s") and not unit.endswith("ss") else unit
    return _UNITS.get(unit, _UNITS.get(stem, stem))


def _plain(s):
    return (s.strip().strip(chr(96) + "* ").replace("−", "-").replace("×", "*").replace("÷", "/")
            .replace(r"\$", "$").replace(r"\(", "").replace(r"\)", "").replace(r"\[", "").replace(r"\]", ""))


def _group(s, start):
    if start >= len(s) or s[start] != "{":
        return None
    depth = 0
    for i in range(start, len(s)):
        depth += (s[i] == "{") - (s[i] == "}")
        if depth == 0:
            return s[start + 1:i], i + 1
    return None


def _number(s):
    if len(s) > 100 or not _DECIMAL.fullmatch(s):
        raise ValueError("unsupported number")
    return Fraction(s.replace(",", ""))


def _body(value):
    value = _plain(value).rstrip(" \t.!?").strip().replace("**", "")
    if value.startswith("$$") and value.endswith("$$"):
        value = value[2:-2].strip()
    elif value.startswith("$") and value.endswith("$") and len(value) > 2:
        value = value[1:-1].strip()
    value = re.sub(r"(?<=\d)\$(?=\s|$)", "", value)
    frac = re.match(r"\\(?:d|t)?frac\s*", value)
    parts = None
    if frac is not None:
        a = _group(value, frac.end())
        b = _group(value, a[1]) if a else None
        if a and b:
            parts = (None, a[0].strip(), b[0].strip(), value[b[1]:])
    else:
        match = _VALUE.match(value)
        if match:
            parts = (*match.groups(), value[match.end():])
    if not parts:
        return None
    currency, a, b, tail = parts
    tail = tail.strip().removeprefix(r"\text").strip("{} ")
    if tail and (not _UNIT.fullmatch(tail) or re.search(r"\b(?:and|or|if|when|plus|minus|then)\b", tail, re.I)):
        return None
    unit, cy = normalize_unit(tail), normalize_unit(currency)
    if cy and unit in {"usd", "eur", "gbp"} and unit != cy:
        return None
    try:
        result = _number(a)
        if b is not None:
            result /= _number(b)
    except (ZeroDivisionError, ValueError):
        return None
    return str(result), cy or unit


def _calculation(text):
    """Only verified terminal equalities with a printed numeric RHS qualify."""
    text = _plain(text).strip("$").strip()
    if len(text) > 120 or text.count("=") != 1:
        return None
    lhs, rhs = text.split("=")
    right = _body(rhs)
    if not right or not re.fullmatch(r"[\d.,+*/()\s-]+", lhs.strip()) or not re.search(r"[+*/]|\d\s*-", lhs):
        return None
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
    lhs = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", lhs.strip())

    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return _number(ast.get_source_segment(lhs, node))
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return (-1 if isinstance(node.op, ast.USub) else 1) * walk(node.operand)
        raise ValueError("unsupported terminal calculation")

    try:
        return right if str(walk(ast.parse(lhs, mode="eval").body)) == right[0] else None
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError):
        return None


def extract(text, *, contextual=False, truncated=False):
    entries, invalid = [], []
    pieces = [p for raw in _SEPARATE.split(text) if (p := _plain(raw).strip())]
    for piece in pieces:
        candidates = []
        if piece.startswith("####"):
            candidates.append(("gsm8k_marker", piece[4:]))
        marker = list(_MARKER.finditer(piece))
        for j, match in enumerate(marker):
            end = marker[j + 1].start() if j + 1 < len(marker) else len(piece)
            payload = piece[match.end():end].strip(" ;")
            if not payload.lstrip("$").startswith(r"\boxed"):
                candidates.append(("answer_marker", payload))
        if lead := _CONCLUSION.match(piece):
            candidates.append(("conclusion_marker", piece[lead.end():]))
        for match in re.finditer(r"\\boxed\s*", piece):
            if value := _group(piece, match.end()):
                candidates.append(("latex_boxed", value[0]))
        for rule, value in candidates:
            if parsed := _body(value):
                entries.append((parsed, rule, piece))
            else:
                invalid.append((rule, piece))

    if not entries and pieces:
        last = pieces[-1]
        if (not truncated or text.rstrip().endswith((".","!","?"))) and (
            got := _NATURAL.fullmatch(last)) and (parsed := _body(got["value"])):
            entries.append((parsed, "terminal_natural_statement", last))
        if contextual and not entries and (parsed := _calculation(_CONCLUSION.sub("", last, count=1))):
            entries.append((parsed, "verified_terminal_equality", last))

    values = list(dict.fromkeys(p[0] for p, _, _ in entries))
    units = {p[1] for p, _, _ in entries if p[1] is not None}
    if len(values) > 1 or len(units) > 1:
        return ExtractionResult(status="conflicting_answers", ambiguous=True, alternatives=values,
                                reason="conflicting labeled numerical conclusions or units")
    if entries:
        (value, unit), rule, piece = entries[-1]
        if invalid and pieces and pieces[-1] == invalid[-1][1] and pieces[-1] != piece:
            return ExtractionResult(status="truncated" if truncated else "ambiguous", source_span=pieces[-1],
                                    extraction_rule=invalid[-1][0], ambiguous=True, alternatives=values,
                                    reason="later labeled answer is incomplete or unsupported")
        return ExtractionResult(value, "parsed", piece, rule, False, values, unit=unit or next(iter(units), None))
    if invalid:
        rule, piece = invalid[-1]
        multiple = len(re.findall(_NUMBER, piece)) > 1 and not re.search(r"\\frac|/|\d,\d", piece)
        status = "truncated" if truncated else "ambiguous" if multiple else "invalid_number"
        return ExtractionResult(status=status, source_span=piece, extraction_rule=rule, ambiguous=multiple,
                                reason="terminal marker has no single valid numerical value")
    return ExtractionResult(status="truncated" if truncated else "no_answer",
                            reason="no explicit numerical conclusion")


def score(result, reference, *, reference_unit=None):
    if result.status != "parsed" or reference is None or result.answer != reference:
        return False
    return not (reference_unit and result.unit and normalize_unit(reference_unit) != result.unit)


def answer_protocols(text, *, truncated=False):
    from probllada.p4.evaluation import answer_extractors
    historical = answer_extractors(text)
    def old(key):
        answer = historical[key]
        return ExtractionResult(answer, "parsed" if answer is not None else (
            "truncated" if truncated else "no_answer"), extraction_rule=key)
    return {"E0": old("official_compatible"), "E1": old("explicit_final"),
            "E2": extract(text, truncated=truncated), "E3": extract(text, contextual=True, truncated=truncated),
            "E4": old("legacy_last_number"),
            "E5": ExtractionResult(status="manual_review_pending", reason="requires independent human review")}
