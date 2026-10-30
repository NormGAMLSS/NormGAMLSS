"""Shared simulated data for the tests (no real participants).

y ~ NO(mu, sigma) with a known truth:
  mu    = 3 + 0.6 sin(age/14) - 0.004 age + 0.15 [male] + site effect + 0.002 euler_no
  sigma = exp(-2.3 + 0.008 age)
"""
import io
import contextlib

import numpy as np
import pandas as pd
import pytest

SITES = ["S1", "S2", "S3", "S4", "S5", "S6"]
SITE_EFFECT = dict(zip(SITES, [-0.30, -0.10, 0.00, 0.10, 0.20, 0.30]))
X_VALS = ["age", "sex", "site", "euler_no"]
MODEL_CODE = """model <- gamlss(y ~ pb(age) + as.factor(sex) + re(random=~1|as.factor(site)) + euler_no,
                       sigma.formula = ~ pb(age), family = NO(), method = RS(50), trace = FALSE)"""


def simulate(n, seed, sites=SITES, site_effect=None):
    rng = np.random.default_rng(seed)
    site_effect = SITE_EFFECT if site_effect is None else site_effect
    d = pd.DataFrame({"age": rng.uniform(5, 80, n), "sex": rng.choice(["female", "male"], n),
                      "site": rng.choice(sites, n), "euler_no": rng.normal(-50, 20, n)})
    mu = (3 + 0.6 * np.sin(d["age"] / 14) - 0.004 * d["age"] + 0.15 * (d["sex"] == "male")
          + d["site"].map(site_effect) + 0.002 * d["euler_no"])
    d["y"] = mu + np.exp(-2.3 + 0.008 * d["age"]) * rng.standard_normal(n)
    return d


@pytest.fixture(scope="session")
def train():
    return simulate(1200, seed=1)


@pytest.fixture(scope="session")
def test_data():
    return simulate(300, seed=2)


@pytest.fixture(scope="session")
def fitted(train):
    """One fitted model shared by the tests that only read from it."""
    from normgamlss import Gamlss
    g = Gamlss("ci_main", X_VALS, "y")
    with contextlib.redirect_stdout(io.StringIO()):
        g.fit(MODEL_CODE, train)
    return g


@pytest.fixture
def quiet():
    """Silence the package's progress printing inside a test."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield
