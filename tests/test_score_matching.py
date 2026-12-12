import numpy as np
import torch

from trex import (
    AntitonicScore,
    AntitonicScoreMatchingRegression,
    estimate_antitonic_score,
)


def test_estimate_antitonic_score_is_decreasing():
    rng = np.random.default_rng(0)
    residuals = rng.standard_t(df=3, size=180)

    score = estimate_antitonic_score(
        residuals,
        symmetric=False,
        k=360,
        kernel_grid_size=512,
    )

    grid = np.linspace(np.quantile(residuals, 0.05), np.quantile(residuals, 0.95), 64)
    values = score(grid)

    assert np.all(np.diff(values) <= 1e-8)
    assert np.all(np.isfinite(values))


def test_antitonic_score_matching_regression_smoke_fit_predict_and_infer():
    rng = np.random.default_rng(1)
    n = 160
    X = rng.normal(size=(n, 2))
    beta = np.array([1.5, -0.75])
    y = 0.4 + X @ beta + rng.standard_t(df=3, size=n) * 0.25

    model = AntitonicScoreMatchingRegression(
        pilot="lad",
        alt_iter=1,
        k=360,
        kernel_grid_size=512,
        max_iter=40,
        device="cpu",
    ).fit(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))

    pred = model.predict(X[:5])
    ci = model.confidence_interval()

    assert pred.shape == (5,)
    assert ci.shape == (3, 2)
    assert np.all(np.isfinite(model.beta_))
    assert np.all(np.isfinite(model.std_errors_))
    assert np.linalg.norm(model.coef_ - beta) < 0.35
    assert model.converged_
    design = np.column_stack([np.ones(n), X.astype(np.float32)])
    np.testing.assert_allclose(
        design.T @ model.score_(model.residuals_) / n, 0, atol=2e-8
    )


def test_gaussian_score_solves_least_squares_from_nonoptimal_start():
    x = np.column_stack([np.ones(6), np.arange(6)])
    y = np.array([1.0, 2.0, 6.0, 7.0, 9.0, 10.0])
    # psi(r) = -r over the entire range visited by Newton's method.
    score = AntitonicScore(
        np.array([-20.0, 20.0]), np.array([20.0, -20.0]), np.array([-1.0])
    )
    np.testing.assert_array_equal(
        score.derivative([-21.0, 2.0, 21.0]), [0.0, -1.0, 0.0]
    )
    model = AntitonicScoreMatchingRegression(device="cpu", max_iter=1, ridge=0)
    beta, converged = model._solve_for_beta(x, y, np.zeros(2), score)
    assert converged
    np.testing.assert_allclose(beta, np.linalg.lstsq(x, y, rcond=None)[0], atol=1e-12)
