import numpy as np
import pandas as pd
import pytest
import torch
from trex import TabularDiffusion, TabularWGAN, TabularPTGAN
from numpy.testing import assert_allclose
from scipy.stats import wasserstein_distance
from trex.simdgp import (
    TabularTransformer,
    distribution_metrics,
    sliced_wasserstein_distance,
)

pytestmark = pytest.mark.reference


@pytest.mark.parametrize("n,m", [(2, 5), (20, 300), (30, 30)])
def test_sliced_w1_unequal_samples_scipy(n, m):
    rng = np.random.default_rng(5)
    a = rng.normal(size=(n, 3))
    b = rng.normal(size=(m, 3)) + 2
    directions = np.random.default_rng(11).normal(size=(17, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    reference = np.mean([wasserstein_distance(a @ v, b @ v) for v in directions])
    assert_allclose(
        sliced_wasserstein_distance(a, b, seed=11, n_projections=17),
        reference,
        atol=1e-14,
    )
    assert_allclose(
        sliced_wasserstein_distance(b, a, seed=11, n_projections=17),
        reference,
        atol=1e-14,
    )


def test_transform_rejects_swapped_columns_and_invalid_values():
    d = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [0, 1, 0]})
    t = TabularTransformer(binary_columns=["b"]).fit(d)
    assert_allclose(t.inverse_transform(t.transform(d)), d, atol=1e-6)
    with pytest.raises(ValueError, match="order"):
        t.transform(d[["b", "a"]])
    with pytest.raises(ValueError, match="order"):
        t.inverse_transform(d[["b", "a"]])
    with pytest.raises(ValueError):
        t.inverse_transform(np.ones((3, 1)))
    with pytest.raises(ValueError):
        TabularTransformer(binary_columns=[5]).fit(d)
    with pytest.raises(ValueError):
        TabularTransformer(binary_columns=["a"]).fit(d)
    with pytest.raises(ValueError):
        distribution_metrics(np.empty((0, 2)), np.ones((2, 2)))
    with pytest.raises(ValueError):
        sliced_wasserstein_distance(np.ones((2, 1)), np.ones((3, 1)), n_projections=0)


@pytest.mark.parametrize("cls", [TabularWGAN, TabularPTGAN, TabularDiffusion])
def test_context_width_and_refit_history(cls):
    opts = {"n_timesteps": 3} if cls is TabularDiffusion else {"critic_steps": 1}
    model = cls(device="cpu", hidden_dims=(4,), max_steps=1, **opts)
    data = torch.randn(8, 2)
    model.fit(data, context=data[:, 0])
    for context in (None, data[:3], data[:2, 0]):
        with pytest.raises(ValueError, match="[Cc]ontext"):
            model.sample(3, context=context)
    assert torch.isfinite(model.sample(3, context=data[:3, 0])).all()
    model.fit(data)
    assert all(len(v) == 1 for v in model.history.values())
    assert torch.isfinite(model.sample(3)).all()
    with pytest.raises(ValueError, match="finite"):
        model.fit(data * torch.nan)


@pytest.mark.parametrize("cls", [TabularWGAN, TabularPTGAN, TabularDiffusion])
def test_float32_training_under_double_default(cls):
    opts = (
        {"n_timesteps": 3}
        if cls is TabularDiffusion
        else {"critic_steps": 1, "gp_weight": 1.0}
    )
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        model = cls(device="cpu", hidden_dims=(4,), max_steps=1, **opts)
        model.fit(torch.randn(8, 2))
        assert model.sample(3).dtype == torch.float32
    finally:
        torch.set_default_dtype(previous)
