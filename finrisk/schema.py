"""Schema-enforced, source-attributed response layer.

See docs/design.md for details.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class ToolSource(BaseModel):
    call_id: str
    tool: str
    args: dict
    latency_ms: float
    output_sha256: str


class Metric(BaseModel):
    name: str
    value: float
    unit: Literal["pct", "usd", "ratio", "count"]
    source_call_id: str
    confidence: float = Field(ge=0.0, le=1.0)


class Claim(BaseModel):
    text: str
    value: float
    unit: Literal["pct", "usd", "number"]
    supported: bool
    matched_metric: str | None = None
    source_call_id: str | None = None


class Timing(BaseModel):
    mode: Literal["parallel", "sequential"]
    wall_ms: float
    tool_calls: int


class RiskReport(BaseModel):
    scenario_id: str
    task: Literal["exposure", "var", "stress", "concentration"]
    question: str
    metrics: list[Metric]
    narrative: str
    narrator: str
    claims: list[Claim] = []
    unsupported_claim_rate: float | None = None
    sources: list[ToolSource]
    timing: Timing

    @model_validator(mode="after")
    def _every_metric_is_sourced(self):
        ids = {s.call_id for s in self.sources}
        missing = [m.name for m in self.metrics if m.source_call_id not in ids]
        if missing:
            raise ValueError(f"metrics without a tool-call source: {missing}")
        for c in self.claims:
            if c.supported and c.source_call_id not in ids:
                raise ValueError(f"supported claim cites unknown source: {c.text}")
        return self
