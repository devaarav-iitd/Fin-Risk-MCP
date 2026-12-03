"""Synthetic benchmark scenarios.

See docs/design.md for details.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import engine
from .market import FACTORS, SECTORS, MarketUniverse, generate_universe

TASKS = ["exposure", "var", "stress", "concentration"]
STYLES = ["diversified", "concentrated", "sector_tilt", "balanced", "long_short"]


def make_portfolio(u: MarketUniverse, rng: np.random.Generator, style: str) -> dict:
    n_all = u.n_assets
    sectors = np.array(u.sectors)
    if style == "diversified":
        k = int(rng.integers(25, 41))
        idx = rng.choice(n_all, k, replace=False)
        w = rng.dirichlet(np.full(k, 5.0))
    elif style == "concentrated":
        k = int(rng.integers(5, 13))
        idx = rng.choice(n_all, k, replace=False)
        w = rng.dirichlet(np.full(k, 0.3))
    elif style == "sector_tilt":
        tilt = rng.choice([s for s in SECTORS if s != "Bonds"])
        in_sec = np.where(sectors == tilt)[0]
        out_sec = np.where(sectors != tilt)[0]
        a = rng.choice(in_sec, int(rng.integers(3, len(in_sec) + 1)), replace=False)
        b = rng.choice(out_sec, int(rng.integers(5, 15)), replace=False)
        share = rng.uniform(0.60, 0.85)
        idx = np.concatenate([a, b])
        w = np.concatenate([rng.dirichlet(np.ones(len(a))) * share,
                            rng.dirichlet(np.ones(len(b))) * (1 - share)])
    elif style == "balanced":
        eq = np.where(sectors != "Bonds")[0]
        bd = np.where(sectors == "Bonds")[0]
        a = rng.choice(eq, int(rng.integers(10, 25)), replace=False)
        b = rng.choice(bd, int(rng.integers(3, len(bd) + 1)), replace=False)
        share = rng.uniform(0.5, 0.7)
        idx = np.concatenate([a, b])
        w = np.concatenate([rng.dirichlet(np.ones(len(a)) * 2) * share,
                            rng.dirichlet(np.ones(len(b)) * 2) * (1 - share)])
    elif style == "long_short":
        k_l, k_s = int(rng.integers(10, 20)), int(rng.integers(4, 10))
        idx = rng.choice(n_all, k_l + k_s, replace=False)
        w = np.concatenate([rng.dirichlet(np.ones(k_l) * 2) * 1.3,
                            -rng.dirichlet(np.ones(k_s) * 2) * 0.3])
    else:
        raise ValueError(style)
    value = float(np.round(np.exp(rng.uniform(np.log(1e6), np.log(5e8))), -3))
    order = np.argsort(idx)
    return {"tickers": [u.tickers[i] for i in idx[order]],
            "weights": [round(float(x), 6) for x in w[order]],
            "value": value, "style": style}


def portfolio_arrays(u: MarketUniverse, p: dict) -> tuple[np.ndarray, np.ndarray]:
    pos = {t: i for i, t in enumerate(u.tickers)}
    return (np.array([pos[t] for t in p["tickers"]]), np.array(p["weights"], dtype=float))


def hypothetical_shock(rng: np.random.Generator) -> dict:
    """Correlated crisis-style factor shock: equities down, credit widens with
    equities, rates either rally (flight to quality) or sell off (inflation)."""
    mkt = -rng.uniform(0.05, 0.45)
    credit = 0.35 * mkt + rng.normal(0, 0.02)
    rates = (rng.choice([1, -1], p=[0.6, 0.4])) * rng.uniform(0.01, 0.12)
    oil = rng.normal(0.6 * mkt, 0.15)
    return {k: round(float(v), 4) for k, v in zip(FACTORS, [mkt, rates, credit, oil])}


def sample_stress(rng: np.random.Generator) -> dict:
    kind = rng.choice(["historical", "rate_shock", "hypothetical"], p=[0.4, 0.2, 0.4])
    if kind == "historical":
        name = str(rng.choice(list(engine.HISTORICAL_STRESS)))
        return {"kind": kind, "name": name, "shocks": engine.HISTORICAL_STRESS[name]}
    if kind == "rate_shock":
        bp = int(rng.choice([100, 150, 200, 250, 300]))
        duration = 7.0  # duration of the RATES factor portfolio
        return {"kind": kind, "name": f"PARALLEL_+{bp}BP",
                "shocks": {"MKT": round(-0.02 * bp / 100, 4),
                           "RATES": round(-duration * bp / 10_000, 4),
                           "CREDIT": round(-0.01 * bp / 100, 4), "OIL": 0.0}}
    return {"kind": kind, "name": "HYPOTHETICAL", "shocks": hypothetical_shock(rng)}


def _question(task: str, params: dict, value: float) -> str:
    v = f"${value:,.0f}"
    if task == "var":
        return (f"What is the {params['horizon_days']}-day {params['confidence']:.0%} VaR "
                f"and expected shortfall of this {v} portfolio using the "
                f"{params['method'].replace('_', ' ')} method on the {params['window']} window?")
    if task == "stress":
        return f"How much would this {v} portfolio lose under the {params['name']} stress scenario, and which positions drive it?"
    if task == "concentration":
        return (f"Is this portfolio concentrated? Check against a {params['single_name_limit']:.0%} "
                f"single-name limit and a {params['sector_limit']:.0%} sector limit.")
    return f"Summarise the gross, net, sector and factor exposure of this {v} portfolio."


def ground_truth(u: MarketUniverse, sc: dict) -> dict:
    idx, w = portfolio_arrays(u, sc["portfolio"])
    p, value = sc["params"], sc["portfolio"]["value"]
    if sc["task"] == "var":
        return engine.var_es(u.window(p["window"])[:, idx], w, value, p["confidence"],
                             p["horizon_days"], p["method"], seed=p["mc_seed"])
    if sc["task"] == "stress":
        return engine.stress_test(u, idx, w, value, p["shocks"])
    if sc["task"] == "concentration":
        return engine.concentration(u, idx, w, p["single_name_limit"], p["sector_limit"])
    return engine.exposure(u, idx, w, value)


def generate_scenarios(n: int = 1200, seed: int = 42,
                       universe: MarketUniverse | None = None) -> tuple[MarketUniverse, list[dict]]:
    u = universe or generate_universe(seed=7)
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        task = TASKS[i % len(TASKS)]
        style = STYLES[int(rng.integers(len(STYLES)))]
        port = make_portfolio(u, rng, style)
        port["id"] = f"P{i:05d}"
        if task == "var":
            params = {"confidence": float(rng.choice([0.95, 0.99])),
                      "horizon_days": int(rng.choice([1, 10])),
                      "method": str(rng.choice(["historical", "parametric", "monte_carlo"])),
                      "window": str(rng.choice(["full", "recent_1y", "stressed"])),
                      "mc_seed": int(rng.integers(1_000_000))}
        elif task == "stress":
            params = sample_stress(rng)
        elif task == "concentration":
            params = {"single_name_limit": float(rng.choice([0.05, 0.10, 0.15])),
                      "sector_limit": float(rng.choice([0.25, 0.30, 0.40]))}
        else:
            params = {}
        sc = {"scenario_id": f"S{i:05d}", "task": task, "portfolio": port, "params": params}
        sc["question"] = _question(task, params, port["value"])
        sc["ground_truth"] = ground_truth(u, sc)
        out.append(sc)
    return u, out


def save(u: MarketUniverse, scenarios: list[dict], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "market.npz", returns=u.returns, factor_returns=u.factor_returns,
                        betas=u.betas, regime=u.regime)
    (out / "market_meta.json").write_text(json.dumps(
        {"tickers": u.tickers, "sectors": u.sectors, "seed": u.seed, "meta": u.meta}, indent=1), encoding="utf-8")
    with open(out / "scenarios.jsonl", "w", encoding="utf-8") as f:
        for sc in scenarios:
            f.write(json.dumps(sc) + "\n")


def load(data_dir: str | Path) -> tuple[MarketUniverse, list[dict]]:
    d = Path(data_dir)
    z = np.load(d / "market.npz")
    m = json.loads((d / "market_meta.json").read_text(encoding="utf-8"))
    u = MarketUniverse(tickers=m["tickers"], sectors=m["sectors"], betas=z["betas"],
                       returns=z["returns"], factor_returns=z["factor_returns"],
                       regime=z["regime"], seed=m["seed"], meta=m["meta"])
    scenarios = [json.loads(l) for l in open(d / "scenarios.jsonl", encoding="utf-8")]
    return u, scenarios
