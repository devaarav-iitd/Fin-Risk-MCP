"""MCP orchestration layer.

See docs/design.md for details.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .claims import verify
from .narrator import TemplateNarrator
from .schema import Metric, RiskReport, Timing, ToolSource

SUPPORT_TOOL = {"var": "compute_exposure", "stress": "compute_exposure",
                "concentration": "compute_exposure", "exposure": "compute_concentration"}


@asynccontextmanager
async def connect(data_dir: str, io_ms: float = 120, risk_ms: float = 60):
    env = {**os.environ, "FINRISK_DATA": data_dir, "FINRISK_LATENCY_MS": str(io_ms),
           "FINRISK_RISK_LATENCY_MS": str(risk_ms)}
    params = StdioServerParameters(command=sys.executable, args=["-m", "finrisk.mcp_server"], env=env,
                                   cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as s:
            await s.initialize()
            yield s


async def _call(session: ClientSession, tool: str, args: dict) -> dict:
    res = await session.call_tool(tool, args)
    is_err = getattr(res, "is_error", None)
    if is_err is None:
        is_err = getattr(res, "isError", False)            # mcp 1.x
    if is_err:
        raise RuntimeError(f"{tool} failed: {res.content}")
    sc = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
    if sc and "source" in sc:
        return sc
    if sc and "result" in sc and isinstance(sc["result"], dict) and "source" in sc["result"]:
        return sc["result"]
    return json.loads(res.content[0].text)


def _primary_call(sc: dict) -> tuple[str, dict]:
    pid, p = sc["portfolio"]["id"], sc["params"]
    t = sc["task"]
    if t == "var":
        return "compute_var", {"portfolio_id": pid, "confidence": p["confidence"],
                               "horizon_days": p["horizon_days"], "method": p["method"],
                               "window": p["window"], "mc_seed": p["mc_seed"]}
    if t == "stress":
        return "run_stress_test", {"portfolio_id": pid, "shocks": p["shocks"], "name": p["name"]}
    if t == "concentration":
        return "compute_concentration", {"portfolio_id": pid, **p}
    return "compute_exposure", {"portfolio_id": pid}


async def gather_tools(session: ClientSession, sc: dict, mode: str) -> dict[str, dict]:
    pid = sc["portfolio"]["id"]
    ptool, pargs = _primary_call(sc)
    stool = SUPPORT_TOOL[sc["task"]]
    sargs = {"portfolio_id": pid}

    if mode == "sequential":
        port = await _call(session, "get_portfolio", {"portfolio_id": pid})
        mkt = await _call(session, "get_market_data", {"tickers": port["result"]["tickers"]})
        prim = await _call(session, ptool, pargs)
        sup = await _call(session, stool, sargs)
    else:
        async def port_then_mkt():
            p = await _call(session, "get_portfolio", {"portfolio_id": pid})
            m = await _call(session, "get_market_data", {"tickers": p["result"]["tickers"]})
            return p, m
        (port, mkt), prim, sup = await asyncio.gather(
            port_then_mkt(), _call(session, ptool, pargs), _call(session, stool, sargs))
    return {"portfolio": port, "market": mkt, "primary": prim, "support": sup}


def to_metrics(task: str, calls: dict) -> tuple[list[Metric], dict]:
    prim, sup = calls["primary"], calls["support"]
    pr, pid = prim["result"], prim["source"]["call_id"]
    ms: list[Metric] = []
    extras: dict = {}

    def add(name, value, unit, cid, conf=1.0):
        ms.append(Metric(name=name, value=float(value), unit=unit, source_call_id=cid,
                         confidence=max(0.0, min(1.0, conf))))

    if task == "var":
        conf = pr["confidence_score"]["score"]
        add("var_pct", pr["var_pct"], "pct", pid, conf)
        add("es_pct", pr["es_pct"], "pct", pid, conf)
        add("var_value", pr["var_value"], "usd", pid, conf)
        add("es_value", pr["es_value"], "usd", pid, conf)
        add("var_confidence", conf, "ratio", pid, 1.0)
    elif task == "stress":
        r2 = pr["factor_model_r2"]
        add("stress_pnl_pct", pr["pnl_pct"], "pct", pid, r2)
        add("stress_pnl_value", pr["pnl_value"], "usd", pid, r2)
        for i, w in enumerate(pr["worst_contributors"]):
            add(f"worst_{i + 1}_{w['ticker']}", w["contribution_pct"], "pct", pid, r2)
        extras = {"scenario_name": pr["scenario_name"], "worst_contributors": pr["worst_contributors"]}
    elif task == "concentration":
        add("hhi", pr["hhi"], "ratio", pid)
        add("effective_n", pr["effective_n"], "count", pid)
        add("top5_share", pr["top5_share"], "pct", pid)
        add("max_single_name", pr["max_single_name"]["weight"], "pct", pid)
        add("max_sector", pr["max_sector"]["weight"], "pct", pid)
        for k, v in pr["sector_weights"].items():
            add(f"sector_{k}", v, "pct", pid)
        extras = {"breaches": pr["breaches"]}
    else:
        for k in ("gross", "net", "long", "short"):
            add(k, pr[k], "pct", pid)
        add("gross_value", pr["gross_value"], "usd", pid)
        add("net_value", pr["net_value"], "usd", pid)
        for k, v in pr["factor_betas"].items():
            add(f"beta_{k}", v, "ratio", pid)

    # supporting context, also sourced
    sr, sid = sup["result"], sup["source"]["call_id"]
    if sup["source"]["tool"] == "compute_exposure":
        add("ctx_gross", sr["gross"], "pct", sid)
        add("ctx_net", sr["net"], "pct", sid)
        for k, v in sr["factor_betas"].items():
            add(f"ctx_beta_{k}", v, "ratio", sid)
    else:
        add("ctx_hhi", sr["hhi"], "ratio", sid)
        add("ctx_top5_share", sr["top5_share"], "pct", sid)
    return ms, extras


async def answer(session: ClientSession, sc: dict, mode: str = "parallel", narrator=None) -> RiskReport:
    narrator = narrator or TemplateNarrator()
    t0 = time.perf_counter()
    calls = await gather_tools(session, sc, mode)
    wall = (time.perf_counter() - t0) * 1000
    metrics, extras = to_metrics(sc["task"], calls)
    text = narrator.narrate(sc["task"], sc["question"], metrics, extras)
    params = {**{k: v for k, v in sc["params"].items() if k != "mc_seed"},
              "portfolio_value": sc["portfolio"]["value"]}
    claims, rate = verify(text, metrics, params)
    sources = [ToolSource(**{k: c["source"][k] for k in ToolSource.model_fields}) for c in calls.values()]
    return RiskReport(scenario_id=sc["scenario_id"], task=sc["task"], question=sc["question"],
                      metrics=metrics, narrative=text, narrator=narrator.name, claims=claims,
                      unsupported_claim_rate=rate, sources=sources,
                      timing=Timing(mode=mode, wall_ms=round(wall, 2), tool_calls=len(calls)))
