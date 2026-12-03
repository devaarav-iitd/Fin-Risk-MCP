"""Deterministic risk engine.

Every number the LLM is allowed to state comes from here. All functions are
pure: same inputs (+ seed for Monte Carlo) -> same outputs.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .market import FACTORS, SECTORS, MarketUniverse

# Stylised factor shocks (factor-portfolio returns over the episode). Loosely
# shaped after well-known episodes; not a replay of real data.
HISTORICAL_STRESS = {
    "GFC_2008":        {"MKT": -0.40, "RATES": 0.08, "CREDIT": -0.15, "OIL": -0.55},
    "COVID_2020":      {"MKT": -0.30, "RATES": 0.05, "CREDIT": -0.08, "OIL": -0.60},
    "RATES_SHOCK_2022": {"MKT": -0.20, "RATES": -0.15, "CREDIT": -0.05, "OIL": 0.25},
    "DOTCOM_2000":     {"MKT": -0.35, "RATES": 0.06, "CREDIT": -0.03, "OIL": 0.05},
    "TAPER_2013":      {"MKT": -0.06, "RATES": -0.06, "CREDIT": -0.02, "OIL": 0.00},
}


def _portfolio_returns(returns: np.ndarray, w: np.ndarray) -> np.ndarray:
    return returns @ w


def var_es(returns: np.ndarray, w: np.ndarray, value: float,
           confidence: float = 0.99, horizon_days: int = 1,
           method: str = "historical", mc_paths: int = 20_000,
           seed: int = 0) -> dict:
    """Value-at-Risk and Expected Shortfall, reported as positive losses."""
    rp = _portfolio_returns(returns, w)
    scale = np.sqrt(horizon_days)
    alpha = 1 - confidence

    if method == "historical":
        q = np.quantile(rp, alpha)
        tail = rp[rp <= q]
        var_r, es_r = -q * scale, -tail.mean() * scale
    elif method == "parametric":
        mu, sd = rp.mean(), rp.std(ddof=1)
        z = stats.norm.ppf(alpha)
        var_r = -(mu * horizon_days + z * sd * scale)
        es_r = -(mu * horizon_days - sd * scale * stats.norm.pdf(z) / alpha)
    elif method == "monte_carlo":
        rng = np.random.default_rng(seed)
        mu = returns.mean(axis=0)
        cov = np.cov(returns, rowvar=False)
        df = 4.0
        z = rng.multivariate_normal(np.zeros(len(mu)), cov, size=mc_paths, method="cholesky")
        chi = rng.chisquare(df, size=(mc_paths, 1))
        sims = mu + z * np.sqrt((df - 2) / chi)         # unit-variance multivariate t
        sp = sims @ w
        q = np.quantile(sp, alpha)
        var_r, es_r = -q * scale, -sp[sp <= q].mean() * scale
    else:
        raise ValueError(f"unknown VaR method {method!r}")

    return {"method": method, "confidence": confidence, "horizon_days": horizon_days,
            "var_pct": float(var_r), "es_pct": float(es_r),
            "var_value": float(var_r * value), "es_value": float(es_r * value),
            "n_obs": int(len(rp)), "tail_obs": int(max(1, round(alpha * len(rp))))}


def var_confidence_score(returns: np.ndarray, w: np.ndarray, confidence: float,
                         horizon_days: int) -> dict:
    """Confidence in a VaR figure: how much the three methods agree, and
    whether there are enough tail observations. 1.0 = methods agree and
    >= 10 tail obs."""
    vals = [var_es(returns, w, 1.0, confidence, horizon_days, m, mc_paths=5000)["var_pct"]
            for m in ("historical", "parametric", "monte_carlo")]
    mean = float(np.mean(vals))
    dispersion = float((max(vals) - min(vals)) / mean) if mean > 0 else 1.0
    tail_obs = (1 - confidence) * len(returns)
    score = (1 - min(1.0, dispersion)) * min(1.0, tail_obs / 10)
    return {"score": round(float(score), 3), "method_dispersion": round(dispersion, 3),
            "tail_obs": round(float(tail_obs), 1),
            "by_method": dict(zip(("historical", "parametric", "monte_carlo"),
                                  [round(v, 6) for v in vals]))}


def stress_test(u: MarketUniverse, idx: np.ndarray, w: np.ndarray, value: float,
                shocks: dict[str, float]) -> dict:
    """Factor-shock stress test: asset P&L = beta_i . factor_shock."""
    f = np.array([shocks.get(k, 0.0) for k in FACTORS])
    asset_ret = u.betas[idx] @ f
    contrib = w * asset_ret
    pnl_pct = float(contrib.sum())

    # Fit quality of the factor model on this portfolio -> confidence score.
    rp = u.returns[:, idx] @ w
    fp = u.factor_returns
    X = np.column_stack([np.ones(len(fp)), fp])
    coef, *_ = np.linalg.lstsq(X, rp, rcond=None)
    resid = rp - X @ coef
    r2 = float(1 - resid.var() / rp.var()) if rp.var() > 0 else 0.0

    order = np.argsort(contrib)
    worst = [{"ticker": u.tickers[idx[i]], "contribution_pct": float(contrib[i])}
             for i in order[:3]]
    return {"shocks": shocks, "pnl_pct": pnl_pct, "pnl_value": pnl_pct * value,
            "worst_contributors": worst, "factor_model_r2": round(r2, 3)}


def concentration(u: MarketUniverse, idx: np.ndarray, w: np.ndarray,
                  single_name_limit: float = 0.10, sector_limit: float = 0.30) -> dict:
    aw = np.abs(w) / np.abs(w).sum()
    hhi = float((aw ** 2).sum())
    top5 = float(np.sort(aw)[::-1][:5].sum())
    sec = {}
    for i, a in zip(idx, aw):
        sec[u.sectors[i]] = sec.get(u.sectors[i], 0.0) + float(a)
    sector_hhi = float(sum(v ** 2 for v in sec.values()))
    max_i = int(np.argmax(aw))
    max_sector = max(sec, key=sec.get)
    breaches = []
    if aw[max_i] > single_name_limit:
        breaches.append({"type": "single_name", "name": u.tickers[idx[max_i]],
                         "weight": float(aw[max_i]), "limit": single_name_limit})
    if sec[max_sector] > sector_limit:
        breaches.append({"type": "sector", "name": max_sector,
                         "weight": sec[max_sector], "limit": sector_limit})
    return {"hhi": hhi, "effective_n": 1 / hhi, "top5_share": top5,
            "max_single_name": {"ticker": u.tickers[idx[max_i]], "weight": float(aw[max_i])},
            "sector_weights": {k: round(v, 6) for k, v in sorted(sec.items())},
            "sector_hhi": sector_hhi, "max_sector": {"sector": max_sector, "weight": sec[max_sector]},
            "breaches": breaches}


def exposure(u: MarketUniverse, idx: np.ndarray, w: np.ndarray, value: float) -> dict:
    long_ = float(w[w > 0].sum())
    short = float(abs(w[w < 0].sum()))
    sec_net = {s: 0.0 for s in SECTORS}
    for i, wi in zip(idx, w):
        sec_net[u.sectors[i]] += float(wi)
    sec_net = {k: round(v, 6) for k, v in sec_net.items() if abs(v) > 1e-12}
    fbeta = (w @ u.betas[idx])
    return {"gross": long_ + short, "net": long_ - short, "long": long_, "short": short,
            "gross_value": (long_ + short) * value, "net_value": (long_ - short) * value,
            "sector_net": sec_net,
            "factor_betas": {k: float(b) for k, b in zip(FACTORS, fbeta)}}
