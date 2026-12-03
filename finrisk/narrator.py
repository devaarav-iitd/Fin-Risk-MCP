"""Narrators turn sourced metrics into a written answer.

See docs/design.md for details.
"""
from __future__ import annotations

import json
import os

from .schema import Metric


def _fmt(m: Metric) -> str:
    if m.unit == "pct":
        return f"{m.value * 100:.2f}%"
    if m.unit == "usd":
        return f"${abs(m.value):,.0f}"
    return f"{m.value:.3f}"


class TemplateNarrator:
    name = "template"

    def narrate(self, task: str, question: str, metrics: list[Metric], extras: dict) -> str:
        by = {m.name: m for m in metrics}

        def c(n):
            m = by[n]
            return f"{_fmt(m)} [{m.source_call_id}]"

        if task == "var":
            s = (f"The VaR is {c('var_value')} ({c('var_pct')}) and the expected shortfall is "
                 f"{c('es_value')} ({c('es_pct')}). Confidence score {c('var_confidence')}.")
        elif task == "stress":
            worst = ", ".join(f"{w['ticker']} {w['contribution_pct'] * 100:.2f}% [{by['stress_pnl_pct'].source_call_id}]"
                              for w in extras.get("worst_contributors", []))
            s = (f"Under {extras.get('scenario_name')} the portfolio changes by {c('stress_pnl_pct')}, "
                 f"a P&L of {c('stress_pnl_value')}. Largest drags: {worst}.")
        elif task == "concentration":
            br = extras.get("breaches") or []
            b = "; ".join(f"{x['type']} limit breached by {x['name']} at {x['weight'] * 100:.2f}% "
                          f"[{by['hhi'].source_call_id}]" for x in br) or "no limits breached"
            s = (f"HHI is {c('hhi')} (effective N {c('effective_n')}); the top five holdings are "
                 f"{c('top5_share')} of the book. {b}.")
        else:
            s = (f"Gross exposure {c('gross')} and net {c('net')} "
                 f"({c('gross_value')} gross). Market beta {c('beta_MKT')}, rates beta {c('beta_RATES')}.")
        return s


class LLMNarrator:
    name = "llm_grounded"

    def __init__(self, model: str | None = None):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("FINRISK_MODEL", "claude-haiku-5-5")

    def narrate(self, task: str, question: str, metrics: list[Metric], extras: dict) -> str:
        facts = [{"name": m.name, "value": m.value, "unit": m.unit, "call_id": m.source_call_id,
                  "confidence": m.confidence} for m in metrics]
        prompt = (
            "You are a risk analyst. Answer the question in 2-4 sentences using ONLY the facts "
            "below. Every number you write must come from a fact, and must be followed by its "
            "call_id in square brackets. pct units are fractions (0.0244 = 2.44%). Do not "
            "compute new numbers.\n\n"
            f"Question: {question}\nFacts: {json.dumps(facts)}\nContext: {json.dumps(extras, default=str)}")
        r = self.client.messages.create(model=self.model, max_tokens=400,
                                        messages=[{"role": "user", "content": prompt}])
        return r.content[0].text


class UngroundedLLM:
    name = "llm_only"

    def __init__(self, model: str | None = None):
        import anthropic
        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("FINRISK_MODEL", "claude-haiku-5-5")

    def narrate(self, question: str, portfolio: dict) -> str:
        prompt = (
            "You are a risk analyst. Answer in 2-4 sentences with specific numbers.\n"
            f"Portfolio holdings (ticker: weight): {json.dumps(dict(zip(portfolio['tickers'], portfolio['weights'])))}\n"
            f"Portfolio value: ${portfolio['value']:,.0f}\nQuestion: {question}")
        r = self.client.messages.create(model=self.model, max_tokens=400,
                                        messages=[{"role": "user", "content": prompt}])
        return r.content[0].text
