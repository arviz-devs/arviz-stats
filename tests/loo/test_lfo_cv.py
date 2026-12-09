"""Tests for LFO-CV (leave-future-out cross-validation)."""

# pylint: disable=redefined-outer-name
from types import SimpleNamespace

import numpy as np
import pytest

from ..helpers import importorskip

azb = importorskip("arviz_base")
xr = importorskip("xarray")

from arviz_stats import lfo_cv
from arviz_stats.utils import ELPDDataLFO


@pytest.mark.parametrize("method", ["exact", "approx"])
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_lfo_cv_constant_log_likelihood(constant_lfo_wrapper, lfo_constant_data, method):
    min_obs, horizon = 5, 3
    n_time = lfo_constant_data.log_likelihood["obs"].sizes["time"]
    const = constant_lfo_wrapper.const
    n_origins = n_time - horizon - min_obs + 1

    result = lfo_cv(
        lfo_constant_data,
        constant_lfo_wrapper,
        min_observations=min_obs,
        forecast_horizon=horizon,
        method=method,
        pointwise=True,
    )

    assert isinstance(result, ELPDDataLFO)
    assert result.kind == "lfo_cv"
    assert result.n_data_points == n_origins
    assert result.elpd_i.sizes["time"] == n_origins
    np.testing.assert_array_equal(result.observed, lfo_constant_data.observed_data["obs"])
    np.testing.assert_allclose(result.elpd_i.values, horizon * const)
    assert np.isclose(result.elpd, n_origins * horizon * const)
    assert np.isclose(result.se, 0.0)
    assert np.isclose(result.p, 0.0)


def test_lfo_cv_exact_refits_each_origin(constant_lfo_wrapper, lfo_constant_data):
    min_obs, horizon = 5, 3
    n_time = lfo_constant_data.log_likelihood["obs"].sizes["time"]
    expected_cutoffs = list(range(min_obs, n_time - horizon + 1))

    result = lfo_cv(
        lfo_constant_data,
        constant_lfo_wrapper,
        min_observations=min_obs,
        forecast_horizon=horizon,
        method="exact",
    )

    assert constant_lfo_wrapper.fit_count == len(expected_cutoffs)
    assert constant_lfo_wrapper.cutoffs == expected_cutoffs
    assert result.n_refits == len(expected_cutoffs)
    np.testing.assert_array_equal(result.refits, expected_cutoffs)


@pytest.mark.parametrize("horizon", [1, 2, 4])
def test_lfo_cv_forecast_horizon(constant_lfo_wrapper, lfo_constant_data, horizon):
    min_obs = 5
    n_time = lfo_constant_data.log_likelihood["obs"].sizes["time"]

    result = lfo_cv(
        lfo_constant_data,
        constant_lfo_wrapper,
        min_observations=min_obs,
        forecast_horizon=horizon,
        method="exact",
        pointwise=True,
    )

    assert result.n_data_points == n_time - horizon - min_obs + 1
    np.testing.assert_allclose(result.elpd_i.values, horizon * constant_lfo_wrapper.const)


@pytest.mark.parametrize("min_obs", [4, 6, 8])
def test_lfo_cv_min_observations(constant_lfo_wrapper, lfo_constant_data, min_obs):
    horizon = 2
    n_time = lfo_constant_data.log_likelihood["obs"].sizes["time"]

    result = lfo_cv(
        lfo_constant_data,
        constant_lfo_wrapper,
        min_observations=min_obs,
        forecast_horizon=horizon,
        method="exact",
    )

    assert result.n_data_points == n_time - horizon - min_obs + 1


def test_lfo_cv_single_forecast_origin(constant_lfo_wrapper, lfo_constant_data):
    n_time = lfo_constant_data.log_likelihood["obs"].sizes["time"]
    horizon = 3
    min_obs = n_time - horizon

    result = lfo_cv(
        lfo_constant_data,
        constant_lfo_wrapper,
        min_observations=min_obs,
        forecast_horizon=horizon,
        method="exact",
        pointwise=True,
    )

    assert result.n_data_points == 1
    assert result.elpd_i.sizes["time"] == 1
    assert result.se == 0.0
    np.testing.assert_allclose(result.elpd, horizon * constant_lfo_wrapper.const)


def test_lfo_cv_custom_time_dim(custom_dim_lfo_wrapper, lfo_custom_dim_data):
    min_obs, horizon = 5, 2
    n_time = lfo_custom_dim_data.log_likelihood["obs"].sizes["week"]

    result = lfo_cv(
        lfo_custom_dim_data,
        custom_dim_lfo_wrapper,
        min_observations=min_obs,
        forecast_horizon=horizon,
        time_dim="week",
        method="exact",
        pointwise=True,
    )

    assert result.kind == "lfo_cv"
    assert result.n_data_points == n_time - horizon - min_obs + 1
    assert "week" in result.elpd_i.dims


def test_lfo_cv_elpd_and_se(varying_lfo_wrapper, lfo_varying_data):
    result = lfo_cv(
        lfo_varying_data,
        varying_lfo_wrapper,
        min_observations=8,
        forecast_horizon=2,
        method="exact",
        pointwise=True,
    )

    elpd_i = result.elpd_i.values
    assert np.isclose(elpd_i.sum(), result.elpd)
    assert np.isclose(result.se, np.sqrt(result.n_data_points * np.var(elpd_i, ddof=1)))


def test_lfo_cv_p_nonzero(constant_lfo_wrapper, lfo_constant_data):
    log_lik = lfo_constant_data.log_likelihood["obs"]
    n_chains, n_draws = log_lik.sizes["chain"], log_lik.sizes["draw"]
    n_time = log_lik.sizes["time"]
    data = azb.from_dict(
        {
            "posterior": {"mu": np.zeros((n_chains, n_draws))},
            "log_likelihood": {"obs": np.full((n_chains, n_draws, n_time), -2.0)},
            "observed_data": {"obs": np.arange(n_time, dtype=float)},
        },
        dims={"obs": ["time"]},
        coords={"time": np.arange(n_time)},
    )
    min_obs, horizon = 5, 3
    n_origins = n_time - horizon - min_obs + 1

    result = lfo_cv(
        data,
        constant_lfo_wrapper,
        min_observations=min_obs,
        forecast_horizon=horizon,
        method="exact",
        pointwise=True,
    )

    expected_p = n_origins * horizon * (-2.0 - constant_lfo_wrapper.const)
    assert not np.isclose(result.p, 0.0)
    assert np.isclose(result.p, expected_p)


def test_lfo_cv_approx_tracks_exact(varying_lfo_wrapper, lfo_varying_data):
    exact = lfo_cv(
        lfo_varying_data,
        varying_lfo_wrapper,
        min_observations=8,
        forecast_horizon=2,
        method="exact",
        pointwise=True,
    )
    approx = lfo_cv(
        lfo_varying_data,
        varying_lfo_wrapper,
        min_observations=8,
        forecast_horizon=2,
        method="approx",
        pointwise=True,
    )

    np.testing.assert_allclose(approx.elpd_i.values, exact.elpd_i.values, atol=0.1)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_lfo_cv_forced_refit_matches_exact(varying_lfo_wrapper, lfo_varying_data):
    exact = lfo_cv(
        lfo_varying_data,
        varying_lfo_wrapper,
        min_observations=8,
        forecast_horizon=2,
        method="exact",
        pointwise=True,
    )
    forced = lfo_cv(
        lfo_varying_data,
        varying_lfo_wrapper,
        min_observations=8,
        forecast_horizon=2,
        method="approx",
        k_threshold=-100.0,
        pointwise=True,
    )

    np.testing.assert_allclose(forced.elpd_i.values, exact.elpd_i.values, atol=1e-10)


def test_lfo_cv_multichain_refits(multichain_lfo_wrapper, lfo_varying_data):
    result = lfo_cv(
        lfo_varying_data,
        multichain_lfo_wrapper,
        min_observations=8,
        forecast_horizon=2,
        method="approx",
        pointwise=True,
    )

    assert np.isfinite(result.elpd)
    assert np.all(np.isfinite(result.elpd_i.values))
    finite_k = result.pareto_k.values[np.isfinite(result.pareto_k.values)]
    assert finite_k.size > 0


def test_lfo_cv_approx_skips_refits(varying_lfo_wrapper, lfo_varying_data):
    result = lfo_cv(
        lfo_varying_data,
        varying_lfo_wrapper,
        min_observations=3,
        forecast_horizon=2,
        method="approx",
        k_threshold=0.5,
        pointwise=True,
    )

    assert 0 < result.n_refits < result.n_data_points
    assert result.pareto_k.sizes["time"] == result.n_data_points
    np.testing.assert_array_equal(
        result.pareto_k.coords["time"].values, result.elpd_i.coords["time"].values
    )
    assert np.isnan(result.pareto_k.values[0])
    above = result.pareto_k.coords["time"].values[result.pareto_k.values > 0.5]
    np.testing.assert_array_equal(above, result.refits)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_lfo_cv_pointwise_false(constant_lfo_wrapper, lfo_constant_data):
    result = lfo_cv(
        lfo_constant_data,
        constant_lfo_wrapper,
        min_observations=5,
        forecast_horizon=3,
        method="approx",
        pointwise=False,
    )

    assert result.elpd_i is None
    assert result.pareto_k is None
    assert result.p_lfo_i is None


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_lfo_cv_metadata(constant_lfo_wrapper, lfo_constant_data):
    result = lfo_cv(
        lfo_constant_data,
        constant_lfo_wrapper,
        min_observations=5,
        forecast_horizon=3,
        method="approx",
    )

    assert result.forecast_horizon == 3
    assert result.min_observations == 5
    assert result.good_k == 0.7
    assert isinstance(result.refits, np.ndarray)


def test_lfo_cv_exact_has_no_pareto_k(constant_lfo_wrapper, lfo_constant_data):
    result = lfo_cv(
        lfo_constant_data,
        constant_lfo_wrapper,
        min_observations=5,
        forecast_horizon=3,
        method="exact",
        pointwise=True,
    )

    assert result.pareto_k is None
    assert result.good_k is None


def test_lfo_cv_invalid_method(constant_lfo_wrapper, lfo_constant_data):
    with pytest.raises(ValueError, match="method must be 'exact' or 'approx'"):
        lfo_cv(
            lfo_constant_data,
            constant_lfo_wrapper,
            min_observations=5,
            forecast_horizon=3,
            method="bogus",
        )


def test_lfo_cv_invalid_parameters(constant_lfo_wrapper, lfo_constant_data):
    with pytest.raises(ValueError, match="min_observations must be a positive integer"):
        lfo_cv(
            lfo_constant_data,
            constant_lfo_wrapper,
            min_observations=0,
            forecast_horizon=2,
        )


def test_lfo_cv_requires_wrapper_or_model(lfo_constant_data):
    with pytest.raises(ValueError, match="Either `wrapper` or `model` must be provided"):
        lfo_cv(
            lfo_constant_data,
            min_observations=5,
            forecast_horizon=2,
        )


def test_lfo_cv_wrapper_takes_precedence_over_model(constant_lfo_wrapper, lfo_constant_data):
    expected = lfo_cv(
        lfo_constant_data,
        wrapper=constant_lfo_wrapper,
        min_observations=5,
        forecast_horizon=2,
        method="exact",
    )
    result = lfo_cv(
        lfo_constant_data,
        wrapper=constant_lfo_wrapper,
        min_observations=5,
        forecast_horizon=2,
        method="exact",
        model=object(),
    )

    np.testing.assert_allclose(result.elpd, expected.elpd)


def test_lfo_cv_pymc_model_matches_analytic():
    pm = importorskip("pymc")
    sp = importorskip("scipy")

    y = np.array([0.1, -0.4, 0.3, 0.2, -0.1, 0.5, 0.0, 2.1, 2.6, 1.9])
    n_time = len(y)
    rng = np.random.default_rng(0)
    post_var = 1 / (1 / 100 + n_time)
    mu = rng.normal(post_var * y.sum(), np.sqrt(post_var), (2, 500))
    data = azb.from_dict(
        {
            "posterior": {"mu": mu},
            "log_likelihood": {"y": sp.stats.norm.logpdf(y, mu[..., None], 1.0)},
            "observed_data": {"y": y},
        },
        dims={"y": ["time"]},
        coords={"time": np.arange(n_time)},
    )
    with pm.Model(coords={"time": np.arange(n_time)}) as model:
        mu_rv = pm.Normal("mu", 0, 10)
        pm.Normal("y", mu_rv, 1.0, observed=y, dims="time")

    result = lfo_cv(
        data,
        min_observations=7,
        forecast_horizon=1,
        method="exact",
        model=model,
        sample_kwargs={
            "draws": 2000,
            "tune": 500,
            "chains": 2,
            "cores": 1,
            "random_seed": 0,
            "progressbar": False,
        },
    )

    cutoffs = np.arange(7, n_time)
    prefix_var = 1 / (1 / 100 + cutoffs)
    prefix_mean = prefix_var * np.cumsum(y)[cutoffs - 1]
    expected = sp.stats.norm.logpdf(y[cutoffs], prefix_mean, np.sqrt(1 + prefix_var)).sum()
    np.testing.assert_allclose(result.elpd, expected, atol=0.1)


def test_lfo_cv_bambi_model_uses_backend():
    pm = importorskip("pymc")

    y = np.array([0.1, -0.4, 0.3, 0.2, -0.1, 0.5, 0.0, 2.1])
    n_time = len(y)
    rng = np.random.default_rng(0)
    data = azb.from_dict(
        {
            "posterior": {"mu": rng.normal(0.3, 0.3, (2, 100))},
            "log_likelihood": {"y": rng.normal(-1.4, 0.1, (2, 100, n_time))},
            "observed_data": {"y": y},
        },
        dims={"y": ["time"]},
        coords={"time": np.arange(n_time)},
    )
    with pm.Model(coords={"time": np.arange(n_time)}) as model:
        mu_rv = pm.Normal("mu", 0, 10)
        pm.Normal("y", mu_rv, 1.0, observed=y, dims="time")
    bambi_model = SimpleNamespace(backend=SimpleNamespace(model=model))
    sample_kwargs = {
        "draws": 200,
        "tune": 200,
        "chains": 2,
        "cores": 1,
        "random_seed": 0,
        "progressbar": False,
    }

    result = lfo_cv(
        data,
        min_observations=7,
        forecast_horizon=1,
        method="exact",
        model=bambi_model,
        sample_kwargs=sample_kwargs,
    )
    expected = lfo_cv(
        data,
        min_observations=7,
        forecast_horizon=1,
        method="exact",
        model=model,
        sample_kwargs=sample_kwargs,
    )

    np.testing.assert_allclose(result.elpd, expected.elpd)


def test_lfo_cv_pymc_approx_matches_analytic():
    pm = importorskip("pymc")
    sp = importorskip("scipy")

    y = np.array([2, 3, 2, 3, 2, 3, 5, 5, 6, 5])
    a0, b0 = 2.0, 1.0
    n_time = len(y)
    years = np.arange(2000, 2000 + n_time)
    min_obs, horizon = 6, 2
    rng = np.random.default_rng(0)
    rate_draws = rng.gamma(a0 + y.sum(), 1.0 / (b0 + n_time), size=(2, 200))
    data = azb.from_dict(
        {
            "posterior": {"rate": rate_draws},
            "log_likelihood": {"y": sp.stats.poisson.logpmf(y, rate_draws[..., None])},
            "observed_data": {"y": y},
        },
        dims={"y": ["year"]},
        coords={"year": years},
    )
    with pm.Model() as model:
        rate = pm.Gamma("rate", alpha=a0, beta=b0)
        pm.Poisson("y", mu=rate, observed=y)

    result = lfo_cv(
        data,
        min_observations=min_obs,
        forecast_horizon=horizon,
        time_dim="year",
        method="approx",
        pointwise=True,
        model=model,
        sample_kwargs={
            "draws": 4000,
            "tune": 500,
            "chains": 2,
            "cores": 1,
            "random_seed": 0,
            "progressbar": False,
        },
    )

    cutoffs = np.arange(min_obs, n_time - horizon + 1)
    expected_elpd_i = np.array(
        [
            sp.special.gammaln(a0 + y[:c].sum() + y[c : c + horizon].sum())
            - sp.special.gammaln(a0 + y[:c].sum())
            + (a0 + y[:c].sum()) * np.log(b0 + c)
            - (a0 + y[:c].sum() + y[c : c + horizon].sum()) * np.log(b0 + c + horizon)
            - sp.special.gammaln(y[c : c + horizon] + 1).sum()
            for c in cutoffs
        ]
    )

    np.testing.assert_array_equal(result.elpd_i.coords["year"].values, years[cutoffs])
    assert np.isnan(result.pareto_k.values[0])
    assert np.all(np.isfinite(result.pareto_k.values[1:]))
    np.testing.assert_allclose(result.elpd_i.values, expected_elpd_i, atol=0.05)
    np.testing.assert_allclose(result.elpd, expected_elpd_i.sum(), atol=0.1)


def test_lfo_cv_pymc_potential_name_collision():
    pm = importorskip("pymc")

    y = np.array([0.1, -0.4, 0.3, 0.2, -0.1, 0.5, 0.0, 2.1])
    n_time = len(y)
    rng = np.random.default_rng(0)
    data = azb.from_dict(
        {
            "posterior": {"mu": rng.normal(0.3, 0.3, (2, 50))},
            "log_likelihood": {"y": rng.normal(-1.4, 0.1, (2, 50, n_time))},
            "observed_data": {"y": y},
        },
        dims={"y": ["time"]},
        coords={"time": np.arange(n_time)},
    )
    with pm.Model(coords={"time": np.arange(n_time)}) as model:
        pm.Data("y_train", np.zeros(n_time))
        mu_rv = pm.Normal("mu", 0, 10)
        pm.Normal("y", mu_rv, 1.0, observed=y, dims="time")

    result = lfo_cv(
        data,
        min_observations=7,
        forecast_horizon=1,
        method="exact",
        model=model,
        sample_kwargs={
            "draws": 50,
            "tune": 50,
            "chains": 2,
            "cores": 1,
            "random_seed": 0,
            "progressbar": False,
        },
    )

    assert np.isfinite(result.elpd)


def test_lfo_cv_pymc_rejects_non_1d_logp():
    pm = importorskip("pymc")

    y = np.array([0.1, -0.4, 0.3, 0.2, -0.1, 0.5, 0.0, 0.2])
    n_time = len(y)
    rng = np.random.default_rng(0)
    data = azb.from_dict(
        {
            "posterior": {"rho": rng.uniform(-0.5, 0.5, (2, 20))},
            "log_likelihood": {"y": rng.normal(-1.0, 0.1, (2, 20, n_time))},
            "observed_data": {"y": y},
        },
        dims={"y": ["time"]},
        coords={"time": np.arange(n_time)},
    )
    with pm.Model(coords={"time": np.arange(n_time)}) as ar_model:
        rho = pm.Uniform("rho", -0.9, 0.9)
        sigma = pm.HalfNormal("sigma", 1.0)
        pm.AR("y", rho=rho, sigma=sigma, init_dist=pm.Normal.dist(0, 1), observed=y, dims="time")

    with pytest.raises(ValueError, match="1D pointwise log likelihood"):
        lfo_cv(data, min_observations=5, forecast_horizon=1, model=ar_model)
