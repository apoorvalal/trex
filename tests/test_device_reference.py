"""CPU/CUDA parity for corrected numerical paths; CPU CI skips this module."""

import numpy as np
import pytest
import torch
from numpy.testing import assert_allclose
from trex import LinearRegression
from trex.choice import MultinomialLogit
from trex.choice.dynamic import HotzMillerCCP, ReplacementUtility
from trex.choice.ccp_estimators import estimate_ccps
from trex.gmm.gmm import GMMEstimator, GMMEstimatorTorch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
]


def test_weighted_fe_cpu_cuda():
    rng = np.random.default_rng(61)
    x = rng.normal(size=(120, 2))
    y = x @ [0.4, 1.2] + rng.normal(size=120)
    w = np.exp(x[:, 0])
    fe = [np.arange(120) // 6, np.arange(120) % 6]
    cpu = LinearRegression(device="cpu").fit(x, y, weights=w, fe=fe, se="HC1")
    gpu = LinearRegression(device="cuda").fit(x, y, weights=w, fe=fe, se="HC1")
    for key in ("coef", "vcov"):
        assert_allclose(gpu.params[key].cpu(), cpu.params[key], atol=1e-9)
    cpu.to("cuda")
    assert cpu.fitted_values_.is_cuda and cpu.residuals_.is_cuda
    assert_allclose(cpu.fitted_values_.cpu(), gpu.fitted_values_.cpu(), atol=1e-9)


def test_panel_device_transfer_and_default_matrix_completion():
    from trex import SyntheticDID, matrix_completion_estimate

    y = torch.tensor(
        [[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [2.0, 3.0, 7.0]], dtype=torch.float64
    )
    att, mc = matrix_completion_estimate(y, 2, 2, lambda_L=100)
    assert att.is_cuda
    assert_allclose(att.cpu(), 3.0, atol=1e-6)
    sdid = SyntheticDID(device="cpu").fit(y, 2, 2)
    for model in (mc, sdid):
        original = model.predict().cpu()
        for device in ("cuda", "cpu"):
            model.to(device)
            assert model.predict().device.type == device
            assert_allclose(model.predict().cpu(), original)
            for v in vars(model.result_).values():
                if isinstance(v, torch.Tensor):
                    assert v.device.type == device


def test_multinomial_cpu_cuda():
    rng = np.random.default_rng(42)
    x = torch.tensor(np.column_stack([np.ones(120), rng.normal(size=120)]))
    y = torch.nn.functional.one_hot(torch.tensor(rng.integers(0, 3, 120)), 3).double()
    a = MultinomialLogit(device="cpu", tol=1e-10, maxiter=60).fit(x, y)
    b = MultinomialLogit(device="cuda", tol=1e-10, maxiter=60).fit(x, y)
    assert_allclose(a.params["coef"], b.params["coef"].cpu(), atol=1e-6)
    assert_allclose(a.params["vcov"], b.params["vcov"].cpu(), atol=1e-7)
    assert_allclose(
        b.predict_proba(x.float()).cpu(), a.predict_proba(x.float()), atol=1e-6
    )


def test_binary_prediction_and_transition_data_on_cuda():
    from trex.choice import (
        BinaryLogit,
        BinaryProbit,
        discretize_state,
        estimate_transition_matrix,
    )

    x = torch.ones(8, 1, dtype=torch.float64)
    y = torch.arange(8) < 2
    for cls in (BinaryLogit, BinaryProbit):
        model = cls(device="cpu").fit(x, y).to("cuda")
        assert_allclose(model.predict_proba(x.float()).cpu(), 0.25, atol=1e-6)
    states = discretize_state(torch.arange(4, device="cuda", dtype=torch.float64), 2)
    table = estimate_transition_matrix(
        states, torch.tensor([0, 0, 0, 1]), torch.tensor([1, 0, 1, 0]), 2, 2
    )
    assert table.is_cuda
    assert_allclose(table.cpu(), [[[0.5, 0.5], [0.5, 0.5]], [[0, 1], [1, 0]]])
    utility = ReplacementUtility(device="cpu").to("cuda")
    utility.set_params(2.0, torch.tensor(5.0))
    assert utility.theta_maintenance.is_cuda and utility.theta_replacement_cost.is_cuda
    assert_allclose(
        utility(states).detach().cpu(), [[0, -5], [0, -5], [-2, -5], [-2, -5]]
    )


@pytest.mark.parametrize("name", ["TabularWGAN", "TabularPTGAN", "TabularDiffusion"])
def test_tabular_generator_transfer(name):
    import trex

    opts = {"n_timesteps": 3} if name == "TabularDiffusion" else {"critic_steps": 1}
    x = torch.randn(12, 2)
    context = torch.arange(12) % 2
    model = getattr(trex, name)(device="cpu", hidden_dims=(4,), max_steps=1, **opts)
    model.fit(x, context)
    for device in ("cuda", "cpu"):
        model.to(device)
        sample = model.sample(3, context[:3])
        assert sample.shape == (3, 2) and torch.isfinite(sample).all()
        assert sample.device.type == "cpu"


def test_grouped_fe_and_conditional_moments_follow_device():
    from trex import KNNGroupedFixedEffects, SieveMinimumDistance

    x = torch.randn(24, 1)
    y = x[:, 0] + torch.randn(24)
    fe = KNNGroupedFixedEffects(2, n_neighbors=2, use_flash_kmeans=False, device="cpu")
    fe.fit(x, y, torch.arange(24) // 3, torch.arange(24) % 3)
    original = fe.predict(x)
    assert fe.to("cuda").predict(x).is_cuda and fe.group_ids_.is_cuda
    assert_allclose(fe.predict(x).cpu(), original)
    model = SieveMinimumDistance(
        torch.nn.Linear(1, 1), lambda p, y: p - y, device="cpu"
    )
    model.fit(x, y, x).to("cuda")
    assert model.predict(x).is_cuda and model.z_scale_.is_cuda
    assert model.weighting_matrix_ is model.params["weighting_matrix"]


def test_hm_first_stage_gpu_and_gmm():
    states = torch.tensor([0, 0, 1, 1, 1], device="cuda")
    actions = torch.tensor([0, 1, 1, 0, 1], device="cuda")
    c = estimate_ccps(states, actions, 3, 2)
    assert c.device.type == "cuda"
    assert_allclose(c.cpu(), [[0.5, 0.5], [1 / 3, 2 / 3], [0.5, 0.5]], atol=1e-7)
    m = HotzMillerCCP(3, 2, 0.9, device="cuda")
    m.set_transition_probabilities(
        torch.eye(3, dtype=torch.float64)[:, None, :].repeat(1, 2, 1)
    )
    m.set_flow_utility(ReplacementUtility(device="cuda"))
    m.ccp_hat = c
    m._precompute_inversion_matrices()
    assert torch.isfinite(
        m.invert_ccps(torch.zeros((3, 2), device="cuda", dtype=torch.float64))
    ).all()
    x = np.column_stack([np.ones(100), np.linspace(-1, 1, 100)])
    y = x @ [1.0, 2.0] + np.sin(np.arange(100)) * 0.1
    r = GMMEstimator(GMMEstimatorTorch.iv_moment, backend="torch", device="cuda").fit(
        x, y, x
    )
    assert_allclose(r.theta_, np.linalg.lstsq(x, y, rcond=None)[0], atol=1e-6)
