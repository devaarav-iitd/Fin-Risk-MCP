"""MCP server exposing market, portfolio and risk services as tools.

See docs/design.md for details.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import random
import time
import uuid

try:                                    # mcp >= 2.0
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:                     # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server

from . import engine
from .scenarios import load, portfolio_arrays

DATA_DIR = os.environ.get("FINRISK_DATA", os.path.join(os.path.dirname(__file__), "..", "data"))
IO_MS = float(os.environ.get("FINRISK_LATENCY_MS", "120"))
RISK_MS = float(os.environ.get("FINRISK_RISK_LATENCY_MS", "60"))

UNIVERSE, _SCENARIOS = load(DATA_DIR)
PORTFOLIOS = {s["portfolio"]["id"]: s["portfolio"] for s in _SCENARIOS}

mcp = _Server("finrisk")


async def _io(ms: float) -> None:
    if ms > 0:
        await asyncio.sleep(ms * random.uniform(0.8, 1.2) / 1000)


def _wrap(tool: str, args: dict, result, t0: float) -> dict:
    payload = json.dumps(result, sort_keys=True, default=float)
    return {"result": result,
            "source": {"call_id": f"{tool}-{uuid.uuid4().hex[:8]}", "tool": tool, "args": args,
                       "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
                       "output_sha256": hashlib.sha256(payload.encode()).hexdigest()[:16],
                       "data_seed": UNIVERSE.seed}}


def _port(pid: str):
    if pid not in PORTFOLIOS:
        raise ValueError(f"unknown portfolio_id {pid}")
    p = PORTFOLIOS[pid]
    idx, w = portfolio_arrays(UNIVERSE, p)
    return p, idx, w


@mcp.tool()
async def get_portfolio(portfolio_id: str) -> dict:
    """Portfolio service: holdings, weights and market value."""
    t0 = time.perf_counter()
    await _io(IO_MS)
    p, _, _ = _port(portfolio_id)
    return _wrap("get_portfolio", {"portfolio_id": portfolio_id}, p, t0)


@mcp.tool()
async def get_market_data(tickers: list[str], window: str = "full") -> dict:
    """Market-data service: return-history summary for the given tickers."""
    t0 = time.perf_counter()
    await _io(IO_MS)
    pos = {t: i for i, t in enumerate(UNIVERSE.tickers)}
    r = UNIVERSE.window(window)[:, [pos[t] for t in tickers]]
    res = {"window": window, "n_days": int(r.shape[0]),
           "ann_vol": {t: round(float(v), 6) for t, v in zip(tickers, r.std(axis=0) * 252 ** 0.5)},
           "sectors": {t: UNIVERSE.sectors[pos[t]] for t in tickers}}
    return _wrap("get_market_data", {"tickers": len(tickers), "window": window}, res, t0)


@mcp.tool()
async def compute_var(portfolio_id: str, confidence: float = 0.99, horizon_days: int = 1,
                      method: str = "historical", window: str = "full", mc_seed: int = 0) -> dict:
    """Risk service: VaR and expected shortfall plus a confidence score."""
    t0 = time.perf_counter()
    await _io(RISK_MS)
    p, idx, w = _port(portfolio_id)
    r = UNIVERSE.window(window)[:, idx]
    res = await asyncio.to_thread(engine.var_es, r, w, p["value"], confidence, horizon_days,
                                  method, 20_000, mc_seed)
    res["confidence_score"] = await asyncio.to_thread(engine.var_confidence_score, r, w,
                                                      confidence, horizon_days)
    args = dict(portfolio_id=portfolio_id, confidence=confidence, horizon_days=horizon_days,
                method=method, window=window, mc_seed=mc_seed)
    return _wrap("compute_var", args, res, t0)


@mcp.tool()
async def run_stress_test(portfolio_id: str, shocks: dict[str, float], name: str = "custom") -> dict:
    """Risk service: factor-shock stress test (MKT, RATES, CREDIT, OIL)."""
    t0 = time.perf_counter()
    await _io(RISK_MS)
    p, idx, w = _port(portfolio_id)
    res = await asyncio.to_thread(engine.stress_test, UNIVERSE, idx, w, p["value"], shocks)
    res["scenario_name"] = name
    return _wrap("run_stress_test", {"portfolio_id": portfolio_id, "name": name, "shocks": shocks}, res, t0)


@mcp.tool()
async def compute_concentration(portfolio_id: str, single_name_limit: float = 0.10,
                                sector_limit: float = 0.30) -> dict:
    """Risk service: HHI, effective N, top-5 share, sector weights, limit breaches."""
    t0 = time.perf_counter()
    await _io(RISK_MS)
    _, idx, w = _port(portfolio_id)
    res = engine.concentration(UNIVERSE, idx, w, single_name_limit, sector_limit)
    return _wrap("compute_concentration", {"portfolio_id": portfolio_id,
                 "single_name_limit": single_name_limit, "sector_limit": sector_limit}, res, t0)


@mcp.tool()
async def compute_exposure(portfolio_id: str) -> dict:
    """Risk service: gross/net/long/short, sector net and factor betas."""
    t0 = time.perf_counter()
    await _io(RISK_MS)
    p, idx, w = _port(portfolio_id)
    res = engine.exposure(UNIVERSE, idx, w, p["value"])
    return _wrap("compute_exposure", {"portfolio_id": portfolio_id}, res, t0)


if __name__ == "__main__":
    mcp.run()
