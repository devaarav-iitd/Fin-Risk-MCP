import json
import numpy as np
import pytest

from finrisk import engine
from finrisk.claims import extract_numbers, verify
from finrisk.market import generate_universe
from finrisk.scenarios import generate_scenarios
from finrisk.schema import Metric


@pytest.fixture(scope="module")
def u():
    return generate_universe(seed=1, n_days=500)


def test_historical_var_matches_numpy_quantile():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, size=(1000, 3))
    w = np.array([0.5, 0.3, 0.2])
    out = engine.var_es(r, w, 1_000_000, 0.99, 1, "historical")
    assert out["var_pct"] == pytest.approx(-np.quantile(r @ w, 0.01))
    assert out["es_pct"] >= out["var_pct"]


def test_parametric_var_close_to_normal_theory():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, size=(200_000, 1))
    out = engine.var_es(r, np.array([1.0]), 1.0, 0.99, 1, "parametric")
    assert out["var_pct"] == pytest.approx(2.326 * 0.01, rel=0.02)
    # 10-day scales with sqrt(10)
    ten = engine.var_es(r, np.array([1.0]), 1.0, 0.99, 10, "parametric")
    assert ten["var_pct"] == pytest.approx(out["var_pct"] * np.sqrt(10), rel=0.01)


def test_monte_carlo_deterministic_with_seed(u):
    w = np.full(5, 0.2)
    r = u.returns[:, :5]
    a = engine.var_es(r, w, 1.0, 0.95, 1, "monte_carlo", seed=3)
    b = engine.var_es(r, w, 1.0, 0.95, 1, "monte_carlo", seed=3)
    assert a == b


def test_stress_is_linear_in_shocks(u):
    idx, w = np.arange(4), np.full(4, 0.25)
    s1 = engine.stress_test(u, idx, w, 1.0, {"MKT": -0.1})["pnl_pct"]
    s2 = engine.stress_test(u, idx, w, 1.0, {"MKT": -0.2})["pnl_pct"]
    assert s2 == pytest.approx(2 * s1)
    assert s1 == pytest.approx(float(w @ u.betas[idx, 0]) * -0.1)


def test_concentration_equal_weights(u):
    idx, w = np.arange(10), np.full(10, 0.1)
    c = engine.concentration(u, idx, w, single_name_limit=0.15)
    assert c["hhi"] == pytest.approx(0.1)
    assert c["effective_n"] == pytest.approx(10)
    assert not [b for b in c["breaches"] if b["type"] == "single_name"]


def test_exposure_long_short(u):
    idx, w = np.arange(4), np.array([0.8, 0.5, -0.2, -0.1])
    e = engine.exposure(u, idx, w, 100.0)
    assert e["gross"] == pytest.approx(1.6) and e["net"] == pytest.approx(1.0)
    assert e["short"] == pytest.approx(0.3)


def test_scenarios_reproducible_and_balanced():
    _, a = generate_scenarios(40, seed=5)
    _, b = generate_scenarios(40, seed=5)
    assert json.dumps(a) == json.dumps(b)
    assert {s["task"] for s in a} == {"exposure", "var", "stress", "concentration"}
    for s in a:
        assert sum(s["portfolio"]["weights"]) == pytest.approx(1.0, abs=1e-4)


def test_claim_checker_flags_invented_numbers():
    m = [Metric(name="var_value", value=27919.5, unit="usd", source_call_id="compute_var-aaaaaaaa", confidence=0.9),
         Metric(name="var_pct", value=0.0244, unit="pct", source_call_id="compute_var-aaaaaaaa", confidence=0.9)]
    good, rg = verify("VaR is $27,920 [compute_var-aaaaaaaa], i.e. 2.44% of the 10-day book.", m, {})
    bad, rb = verify("VaR is roughly $45,000, about 3.5%.", m, {})
    assert rg == 0.0 and rb == 1.0
    assert [x[2] for x in extract_numbers("$1.2M and 150bp")] == ["usd", "pct"]
