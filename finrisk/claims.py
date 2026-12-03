"""Claim extraction and verification.

See docs/design.md for details.
"""
from __future__ import annotations

import re

from .schema import Claim, Metric

_CITATION = re.compile(r"\[[a-z_]+-[0-9a-f]{8}\]")
_NUM = re.compile(
    r"(?P<neg>-)?(?P<usd>\$)?(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s*(?P<suffix>%|bp|[kKmMbB](?![a-zA-Z])|million|billion)?")
_SKIP_CONTEXT = re.compile(r"^-?(day|days|name|names|year|positions?|holdings?)\b", re.I)


def extract_numbers(text: str) -> list[tuple[str, float, str]]:
    text = _CITATION.sub("", text)
    out = []
    for m in _NUM.finditer(text):
        raw, num = m.group(0).strip(), float(m.group("num").replace(",", ""))
        suf = (m.group("suffix") or "").lower()
        after = text[m.end():m.end() + 12].lstrip()
        before = text[max(0, m.start() - 3):m.start()]
        if re.search(r"[A-Za-z_]\+?$", before):     # part of an identifier: TEC06, GFC_2008, X_+200BP
            continue
        if not m.group("usd") and not suf and _SKIP_CONTEXT.match(after):
            continue                                  # "10-day", "5 names"
        if suf in ("k",):
            num *= 1e3
        elif suf in ("m", "million"):
            num *= 1e6
        elif suf in ("b", "billion"):
            num *= 1e9
        if m.group("usd") or suf in ("k", "m", "b", "million", "billion"):
            unit = "usd"
        elif suf == "%":
            unit = "pct"
        elif suf == "bp":
            unit, num = "pct", num / 100
        else:
            unit = "number"
        out.append((raw, num, unit))
    return out


def _close(a: float, b: float, unit: str) -> bool:
    a, b = abs(a), abs(b)
    if unit == "pct":                     # percentage points
        return abs(a - b) <= max(0.051, 0.01 * b)
    if unit == "usd":
        return abs(a - b) <= max(1.0, 0.01 * b)
    return abs(a - b) <= max(0.0051, 0.01 * b)


def verify(narrative: str, metrics: list[Metric], params: dict) -> tuple[list[Claim], float | None]:
    facts: list[tuple[str, float, str, str | None]] = []
    for m in metrics:
        if m.unit == "pct":
            facts.append((m.name, m.value * 100, "pct", m.source_call_id))
            facts.append((m.name, m.value, "number", m.source_call_id))
        elif m.unit == "usd":
            facts.append((m.name, m.value, "usd", m.source_call_id))
        else:
            facts.append((m.name, m.value, "number", m.source_call_id))
            facts.append((m.name, m.value * 100, "pct", m.source_call_id))
    for k, v in params.items():                           # user-supplied parameters
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            facts += [(f"param:{k}", float(v), "number", None),
                      (f"param:{k}", float(v) * 100, "pct", None),
                      (f"param:{k}", float(v), "usd", None)]
        elif isinstance(v, dict):
            for kk, vv in v.items():
                facts += [(f"param:{k}.{kk}", float(vv) * 100, "pct", None),
                          (f"param:{k}.{kk}", float(vv), "number", None)]

    claims = []
    for raw, num, unit in extract_numbers(narrative):
        match = next((f for f in facts if f[2] == unit and _close(num, f[1], unit)), None)
        if match and match[0].startswith("param:") and match[3] is None:
            continue                       # restating the user's own parameter is not a claim
        claims.append(Claim(text=raw, value=num, unit=unit, supported=match is not None,
                            matched_metric=match[0] if match else None,
                            source_call_id=match[3] if match else None))
    rate = (sum(not c.supported for c in claims) / len(claims)) if claims else None
    return claims, rate
