"""Synthetic market universe.

See docs/design.md for details.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FACTORS = ["MKT", "RATES", "CREDIT", "OIL"]
SECTORS = ["Tech", "Financials", "Energy", "Healthcare", "Industrials",
           "Consumer", "Utilities", "Bonds"]

# Annualised factor vols (calm regime) and typical betas per sector.
FACTOR_VOL = np.array([0.16, 0.07, 0.05, 0.30])
SECTOR_BETAS = {           # MKT  RATES CREDIT OIL
    "Tech":         [1.25, -0.30, 0.20, -0.05],
    "Financials":   [1.10, -0.50, 0.60, 0.05],
    "Energy":       [0.90, -0.10, 0.30, 0.70],
    "Healthcare":   [0.75, 0.10, 0.10, -0.05],
    "Industrials":  [1.05, -0.20, 0.35, 0.15],
    "Consumer":     [0.95, -0.15, 0.25, -0.10],
    "Utilities":    [0.55, 0.60, 0.15, 0.05],
    "Bonds":        [0.05, 1.00, 0.40, 0.00],
}
TRADING_DAYS = 252


@dataclass
class MarketUniverse:
    tickers: list[str]
    sectors: list[str]                 # sector per asset
    betas: np.ndarray                  # (N, K) factor loadings
    returns: np.ndarray                # (T, N) daily simple returns
    factor_returns: np.ndarray         # (T, K)
    regime: np.ndarray                 # (T,) 0 = calm, 1 = stressed
    seed: int
    meta: dict = field(default_factory=dict)

    @property
    def n_assets(self) -> int:
        return len(self.tickers)

    def window(self, name: str) -> np.ndarray:
        """Return-history window used for a calculation."""
        if name == "full":
            return self.returns
        if name == "recent_1y":
            return self.returns[-TRADING_DAYS:]
        if name == "stressed":
            mask = self.regime == 1
            return self.returns[mask] if mask.sum() >= 60 else self.returns
        raise ValueError(f"unknown window {name!r}")

    def to_dict(self) -> dict:
        return {"tickers": self.tickers, "sectors": self.sectors,
                "betas": self.betas.round(4).tolist(), "seed": self.seed,
                "n_days": int(self.returns.shape[0]), "meta": self.meta}


def _student_t(rng: np.random.Generator, size, df: float = 4.0) -> np.ndarray:
    # Unit-variance Student-t draws.
    return rng.standard_t(df, size=size) / np.sqrt(df / (df - 2))


def generate_universe(n_per_sector: int = 8, n_days: int = 756,
                      seed: int = 7) -> MarketUniverse:
    rng = np.random.default_rng(seed)
    tickers, sectors, betas = [], [], []
    for s in SECTORS:
        base = np.array(SECTOR_BETAS[s])
        for j in range(n_per_sector):
            tickers.append(f"{s[:3].upper()}{j + 1:02d}")
            sectors.append(s)
            betas.append(base + rng.normal(0, 0.12, size=len(FACTORS)))
    betas = np.array(betas)
    n = len(tickers)

    # Regime path: P(calm->stress)=1.5%, P(stress->calm)=6% per day.
    regime = np.zeros(n_days, dtype=int)
    for t in range(1, n_days):
        p = 0.015 if regime[t - 1] == 0 else 0.94
        regime[t] = int(rng.random() < p)
    vol_mult = np.where(regime == 1, 2.5, 1.0)

    daily_fvol = FACTOR_VOL / np.sqrt(TRADING_DAYS)
    f = _student_t(rng, (n_days, len(FACTORS))) * daily_fvol * vol_mult[:, None]
    # In stress, a common shock is added to MKT and CREDIT (correlation spike).
    common = _student_t(rng, n_days) * daily_fvol[0] * 0.8 * regime
    f[:, 0] += common
    f[:, 2] += 0.4 * common
    f[:, 0] += 0.07 / TRADING_DAYS          # equity drift

    sec_idx = np.array([SECTORS.index(s) for s in sectors])
    sec_f = _student_t(rng, (n_days, len(SECTORS))) * (0.08 / np.sqrt(TRADING_DAYS))
    sec_f *= vol_mult[:, None]
    idio_vol = np.where(sec_idx == SECTORS.index("Bonds"), 0.02, 0.18) / np.sqrt(TRADING_DAYS)
    eps = _student_t(rng, (n_days, n)) * idio_vol * vol_mult[:, None]

    returns = f @ betas.T + sec_f[:, sec_idx] + eps
    return MarketUniverse(tickers=tickers, sectors=sectors, betas=betas,
                          returns=returns, factor_returns=f, regime=regime,
                          seed=seed,
                          meta={"factors": FACTORS, "sector_list": SECTORS,
                                "stressed_days": int(regime.sum())})
