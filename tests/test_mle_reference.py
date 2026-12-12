"""GLM and discrete-choice inference checked outside Trex."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import torch
from numpy.testing import assert_allclose
from scipy.special import log_ndtr
from trex import LogisticRegression, PoissonRegression
from trex.choice import BinaryLogit, BinaryProbit, LowRankLogit, MultinomialLogit

DATA = Path(__file__).parent / "data"
pytestmark = pytest.mark.reference


@pytest.mark.parametrize(
    "kind,cls,response,family",
    [
        ("logistic", LogisticRegression, "binary", sm.families.Binomial()),
        ("poisson", PoissonRegression, "count", sm.families.Poisson()),
    ],
)
def test_glm_r_and_python(kind, cls, response, family):
    d = pd.read_csv(DATA / "r_regression_input.csv")
    x = sm.add_constant(d[["x1", "x2"]]).to_numpy()
    y = d[response].to_numpy(dtype=float)
    m = cls(device="cpu", tol=1e-10, maxiter=100).fit(torch.tensor(x), torch.tensor(y))
    reference = sm.GLM(y, x, family=family).fit(tol=1e-12)
    r = json.loads((DATA / "r_regression_reference.json").read_text())[kind]
    assert_allclose(m.params["coef"], reference.params, atol=2e-7)
    assert_allclose(m.params["coef"], r["coef"], atol=2e-7)
    assert_allclose(m.params["vcov"], r["covariance"], atol=1e-6)


def test_multinomial_coefs_and_information_against_statsmodels(capsys):
    rng = np.random.default_rng(719)
    x = np.column_stack([np.ones(1000), rng.normal(size=(1000, 2))])
    beta = np.array([[0.2, -0.3], [0.7, 0.1], [-0.2, 0.5]])
    from scipy.special import softmax

    p = softmax(np.column_stack([x @ beta, np.zeros(len(x))]), axis=1)
    y = np.array([rng.choice(3, p=row) for row in p])
    # Statsmodels base is its first category; Trex base is its last.
    sm_y = (y + 1) % 3
    r = sm.MNLogit(sm_y, x).fit(disp=0, tol=1e-12)
    m = MultinomialLogit(device="cpu", tol=1e-10, maxiter=100).fit(
        torch.tensor(x), torch.nn.functional.one_hot(torch.tensor(y), 3).double()
    )
    assert_allclose(m.params["coef"], r.params, atol=2e-6)
    permutation = np.arange(6).reshape(2, 3).T.ravel()
    cov = r.cov_params()[np.ix_(permutation, permutation)]
    assert_allclose(m.params["vcov"], cov, atol=1e-7)
    m.summary()
    summary = capsys.readouterr().out
    assert "const[0]" in summary and "x2[1]" in summary and "P>|z|" in summary


def test_summary_does_not_label_a_slope_as_an_intercept(capsys):
    x = torch.arange(1, 11, dtype=torch.float64)[:, None]
    m = LogisticRegression(device="cpu").fit(x, x[:, 0] % 2)
    m.summary()
    summary = capsys.readouterr().out
    assert "x0" in summary and "const" not in summary


def test_probit_tail_likelihood_and_gradient():
    m = BinaryProbit(device="cpu")
    b = torch.tensor([40.0], dtype=torch.float64, requires_grad=True)
    x = torch.ones((1, 1), dtype=torch.float64)
    y = torch.zeros(1, dtype=torch.float64)
    loss = m._negative_log_likelihood(b, x, y)
    assert_allclose(loss.detach(), -log_ndtr(-40.0), atol=1e-10)
    loss.backward()
    assert b.grad.item() > 40
    assert torch.isfinite(m._compute_fisher_information(b, x, y)).all()


def test_probit_coefs_expected_information_against_glm():
    d = pd.read_csv(DATA / "r_regression_input.csv")
    x = sm.add_constant(d[["x1", "x2"]]).to_numpy()
    y = d.binary.to_numpy(dtype=float)
    r = sm.GLM(y, x, family=sm.families.Binomial(link=sm.families.links.Probit())).fit(
        tol=1e-12
    )
    m = BinaryProbit(device="cpu", tol=1e-10, maxiter=100).fit(
        torch.tensor(x), torch.tensor(y)
    )
    assert_allclose(m.params["coef"], r.params, atol=1e-6)
    assert_allclose(m.params["vcov"], r.cov_params(), atol=1e-7)


def test_low_rank_logit_does_not_fabricate_information():
    m = LowRankLogit(1, 3, 2, device="cpu")
    with pytest.raises(NotImplementedError, match="standard errors"):
        m._compute_fisher_information(torch.zeros(5), torch.arange(3), torch.zeros(3))


@pytest.mark.parametrize("cls", [BinaryLogit, BinaryProbit])
def test_binary_column_response_and_prediction_dtype(cls):
    # Two covariate cells with observed success rates 1/4 and 3/4.
    x = torch.column_stack([torch.ones(8), torch.arange(8) // 4]).double()
    y = torch.tensor([0, 0, 0, 1, 0, 1, 1, 1])
    model = cls(device="cpu").fit(x, y[:, None])
    assert_allclose(model.predict_proba(x.float()), [0.25] * 4 + [0.75] * 4, atol=1e-7)
    with pytest.raises(ValueError, match="Binary"):
        model.fit(x, y[:, None].expand(-1, 2))
    with pytest.raises(ValueError, match="Binary"):
        model.fit(x, y * 2)


def test_tail_probability_and_choice_support():
    m = BinaryProbit(device="cpu")
    m.params = {"coef": torch.ones(1, dtype=torch.float64)}
    assert_allclose(
        m.predict_proba(torch.tensor([[-10.0]])),
        [np.exp(log_ndtr(-10))],
        rtol=1e-12,
        atol=0,
    )
    with pytest.raises(ValueError, match="one-hot"):
        MultinomialLogit(device="cpu").fit(torch.ones(2, 1), torch.ones(2, 2))
    model = LowRankLogit(1, 1, 2, device="cpu", maxiter=2)
    users = torch.zeros(2, dtype=torch.long)
    items = torch.tensor([0, 1])
    mask = torch.eye(2)
    with pytest.raises(ValueError, match="available"):
        model.fit(users, items.flip(0), mask)
    model.fit(users, items, mask)
    assert_allclose(model.predict_proba(users, mask), mask)
    for invalid in (torch.zeros(2, 2), torch.ones(1, 2), torch.full((2, 2), 0.5)):
        with pytest.raises(ValueError, match="assortment"):
            model.predict_proba(users, invalid)
    with pytest.raises(ValueError, match="indices"):
        model.predict_proba([-1])


@pytest.mark.parametrize("hdfe", [None, 0, 1])
@pytest.mark.parametrize(
    "cls,family",
    [
        (LogisticRegression, sm.families.Binomial()),
        (PoissonRegression, sm.families.Poisson()),
    ],
)
def test_glm_two_way_effects_and_prediction_alignment(cls, family, hdfe):
    rng = np.random.default_rng(83)
    n = 480
    group = np.arange(n) % 4
    period = np.arange(n) // 4 % 3
    x = np.column_stack([np.ones(n), rng.normal(size=n)])
    dummies = np.column_stack([np.eye(4)[group, 1:], np.eye(3)[period, 1:]])
    design = np.column_stack([x, dummies])
    offset = rng.normal(scale=0.2, size=n)
    mu = family.link.inverse(design @ [0.3, -0.2, 0.15, -0.5, 0.4, 0.2, 0.1] + offset)
    y = rng.binomial(1, mu) if cls is LogisticRegression else rng.poisson(mu)
    oracle = sm.GLM(y, design, offset=offset, family=family).fit(tol=1e-12)
    m = cls(device="cpu", maxiter=80, tol=1e-10).fit(
        x, y, fe=[group, period], hdfe_index=hdfe, offset=offset[:, None]
    )
    assert_allclose(m.params["coef"], oracle.params[:2], atol=2e-6)
    assert_allclose(m.params["vcov"], oracle.cov_params()[:2, :2], atol=2e-7)
    for i, sl in enumerate([slice(2, 5), slice(5, 7)]):
        se = m.params["fe_se_diag"] if hdfe == i else m.params["fe_se"][i]
        assert_allclose(se[1:], oracle.bse[sl], atol=2e-6)
    pred = m.predict_proba if cls is LogisticRegression else m.predict
    assert_allclose(pred(x), oracle.fittedvalues, atol=2e-6)
    order = rng.permutation(n)
    with pytest.raises(ValueError, match="offset"):
        pred(x[order], fe=[group[order], period[order]])
    with pytest.raises(ValueError, match="fe"):
        pred(x[order], offset=offset[order])
    actual = pred(
        x[order], fe=[group[order], period[order]], offset=offset[order, None]
    )
    assert_allclose(actual, oracle.fittedvalues[order], atol=2e-6)
    with pytest.raises(ValueError, match="offset"):
        pred(x, offset=np.zeros((n, 2)))
