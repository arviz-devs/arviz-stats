"""Test PSIS-LOO-CV."""

# pylint: disable=redefined-outer-name, unused-argument
import pytest
from numpy.testing import assert_allclose, assert_almost_equal, assert_array_equal

from ..helpers import importorskip

azb = importorskip("arviz_base")
xr = importorskip("xarray")
sp = importorskip("scipy")
np = importorskip("numpy")

from arviz_stats import loo, loo_i
from arviz_stats.utils import ELPDDataLOO


@pytest.mark.parametrize("pointwise", [True, False])
def test_loo(centered_eight, pointwise):
    loo_data = loo(centered_eight, pointwise=pointwise)
    assert isinstance(loo_data, ELPDDataLOO)
    assert_almost_equal(loo_data.elpd, -30.78, decimal=1)
    assert_almost_equal(loo_data.p, 0.94, decimal=1)
    assert_almost_equal(loo_data.se, 1.34, decimal=1)
    assert_almost_equal(loo_data.good_k, 0.69, decimal=1)
    assert_almost_equal(loo_data.n_data_points, 8)
    assert_almost_equal(loo_data.n_samples, 2000)
    assert loo_data.warning is False
    assert loo_data.kind == "loo"
    assert loo_data.scale == "log"
    assert loo_data.log_weights is not None
    assert loo_data.log_weights.shape == (8, 4, 500)

    if pointwise:
        assert_almost_equal(
            loo_data.pareto_k, [0.30, 0.50, 0.31, 0.60, 0.57, 0.58, 0.36, 0.27], decimal=1
        )
        assert loo_data.elpd_i.shape == (8,)


def test_log_weights_storage(centered_eight):
    loo_pw_true = loo(centered_eight, pointwise=True)
    assert loo_pw_true.log_weights is not None
    assert loo_pw_true.log_weights.shape == (8, 4, 500)

    loo_pw_false = loo(centered_eight, pointwise=False)
    assert loo_pw_false.log_weights is not None
    assert loo_pw_false.log_weights.shape == (8, 4, 500)

    loo_with_weights = loo(
        centered_eight,
        pointwise=True,
        log_weights=loo_pw_true.log_weights,
        pareto_k=loo_pw_true.pareto_k,
    )
    assert loo_with_weights.log_weights is not None
    assert_array_equal(loo_with_weights.log_weights.values, loo_pw_true.log_weights.values)


def test_log_weights_reuse(centered_eight):
    loo_result = loo(centered_eight, pointwise=True)
    assert loo_result.log_weights is not None
    assert loo_result.log_weights.shape == (8, 4, 500)
    assert loo_result.log_weights.values.shape == (8, 4, 500)


def test_loo_i(centered_eight):
    loo_full = loo(centered_eight, pointwise=True)

    result_0 = loo_i(0, centered_eight)
    assert isinstance(result_0, type(loo_full))
    assert result_0.kind == "loo"
    assert result_0.n_data_points == 1
    assert result_0.n_samples == 2000
    assert_almost_equal(result_0.elpd, loo_full.elpd_i[0].item(), decimal=10)
    assert_almost_equal(result_0.pareto_k.item(), loo_full.pareto_k[0].item(), decimal=10)

    result_7 = loo_i(7, centered_eight)
    assert_almost_equal(result_7.elpd, loo_full.elpd_i[7].item(), decimal=10)
    assert_almost_equal(result_7.pareto_k.item(), loo_full.pareto_k[7].item(), decimal=10)

    schools = centered_eight.observed_data["obs"].coords["school"].values
    label0 = schools[0].item() if hasattr(schools[0], "item") else schools[0]

    result_label = loo_i({"school": label0}, centered_eight)
    assert_almost_equal(result_label.elpd, loo_full.elpd_i[0].item(), decimal=10)
    assert_almost_equal(result_label.pareto_k.item(), loo_full.pareto_k[0].item(), decimal=10)

    result_scalar = loo_i(label0, centered_eight)
    assert_almost_equal(result_scalar.elpd, loo_full.elpd_i[0].item(), decimal=10)
    assert_almost_equal(result_scalar.pareto_k.item(), loo_full.pareto_k[0].item(), decimal=10)

    with pytest.raises(IndexError):
        loo_i(-1, centered_eight)

    with pytest.raises(IndexError):
        loo_i(len(schools), centered_eight)

    with pytest.raises(KeyError):
        loo_i(3.5, centered_eight)

    with pytest.raises(ValueError, match=r"Provide selections for all observation dims:.*"):
        loo_i({"student": 1}, centered_eight)

    with pytest.raises(ValueError, match=r"Provide selections for all observation dims:.*"):
        loo_i({"school": label0, "student": 123}, centered_eight)

    with pytest.raises(KeyError):
        loo_i((), centered_eight)


def test_loo_i_with_log_lik_fn(centered_eight):
    sigma = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])
    sigma_da = xr.DataArray(
        sigma, dims=["school"], coords={"school": centered_eight.observed_data.school.values}
    )
    centered_eight["constant_data"] = (
        centered_eight["constant_data"].to_dataset().assign(sigma=sigma_da)
    )

    def custom_log_lik(observed_i, data):
        school_coord = observed_i.coords["school"].values.item()
        y_value = observed_i.values.item()
        theta_samples = data.posterior["theta"].sel(school=school_coord)
        obs_sd = data.constant_data["sigma"].sel(school=school_coord).values

        return sp.stats.norm.logpdf(y_value, theta_samples.values, obs_sd)

    result_standard = loo_i(0, centered_eight, var_name="obs")
    result_custom = loo_i(0, centered_eight, var_name="obs", log_lik_fn=custom_log_lik)
    assert_almost_equal(result_standard.elpd, result_custom.elpd, decimal=10)
    assert_almost_equal(result_standard.pareto_k, result_custom.pareto_k, decimal=10)

    result_standard = loo_i({"school": "Choate"}, centered_eight, var_name="obs")
    result_custom = loo_i(
        {"school": "Choate"}, centered_eight, var_name="obs", log_lik_fn=custom_log_lik
    )
    assert_almost_equal(result_standard.elpd, result_custom.elpd, decimal=10)
    assert_almost_equal(result_standard.pareto_k, result_custom.pareto_k, decimal=10)

    def bad_log_lik_wrong_type(observed_i, data):
        return np.array([1, 2, 3])

    with pytest.raises(ValueError, match="dims and shape should match"):
        loo_i(0, centered_eight, var_name="obs", log_lik_fn=bad_log_lik_wrong_type)

    def bad_log_lik_wrong_dims(observed_i, data):
        return xr.DataArray(np.ones((10, 20)), dims=["wrong1", "wrong2"])

    with pytest.raises(ValueError, match="`log_lik_fn` must return DataArray with dimensions"):
        loo_i(0, centered_eight, var_name="obs", log_lik_fn=bad_log_lik_wrong_dims)

    with pytest.raises(TypeError, match="log_lik_fn must be a callable"):
        loo_i(0, centered_eight, var_name="obs", log_lik_fn="not a function")


@pytest.mark.parametrize("drop_log_likelihood", [False, True])
def test_loo_with_log_lik_fn(centered_eight_with_sigma, drop_log_likelihood):
    reference_data = centered_eight_with_sigma.copy(deep=True)
    target_data = reference_data.copy(deep=True)
    if drop_log_likelihood:
        del target_data["log_likelihood"]

    def normal_log_lik_fn(observed, data):
        theta = data.posterior["theta"]
        obs_sd = data.constant_data["sigma"]
        return sp.stats.norm.logpdf(observed, loc=theta, scale=obs_sd)

    result_standard = loo(reference_data, var_name="obs", pointwise=True)
    result_custom = loo(
        target_data,
        var_name="obs",
        pointwise=True,
        log_lik_fn=normal_log_lik_fn,
    )

    assert_almost_equal(result_standard.elpd, result_custom.elpd, decimal=10)
    assert_almost_equal(result_standard.se, result_custom.se, decimal=10)
    assert_almost_equal(result_standard.p, result_custom.p, decimal=10)
    assert_array_equal(result_standard.pareto_k.values, result_custom.pareto_k.values)


def test_loo_with_log_lik_fn_not_callable(centered_eight):
    with pytest.raises(TypeError, match="`log_lik_fn` must be a callable"):
        loo(centered_eight, var_name="obs", log_lik_fn="not a function")


def test_loo_with_log_lik_fn_wrong_dims(centered_eight, wrong_dims_ll):
    with pytest.raises(ValueError, match="`log_lik_fn` must return an object with dims"):
        loo(centered_eight, var_name="obs", log_lik_fn=wrong_dims_ll)


def test_loo_with_log_lik_fn_raises(centered_eight, failing_ll):
    with pytest.raises(ZeroDivisionError, match="boom"):
        loo(centered_eight, var_name="obs", log_lik_fn=failing_ll)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_loo_with_log_lik_fn_returns_dataarray(centered_eight_with_sigma):
    reference_data = centered_eight_with_sigma.copy(deep=True)

    def dataarray_log_lik_fn(observed, data):
        theta = data.posterior["theta"]
        obs_sd = data.constant_data["sigma"]
        values = sp.stats.norm.logpdf(observed.values, loc=theta.values, scale=obs_sd.values)
        return xr.DataArray(values, dims=theta.dims, coords=theta.coords)

    result_standard = loo(reference_data, var_name="obs", pointwise=True)
    result_custom = loo(
        reference_data,
        var_name="obs",
        pointwise=True,
        log_lik_fn=dataarray_log_lik_fn,
    )

    assert_almost_equal(result_standard.elpd, result_custom.elpd, decimal=10)
    assert_almost_equal(result_standard.se, result_custom.se, decimal=10)
    assert_array_equal(result_standard.pareto_k.values, result_custom.pareto_k.values)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_loo_with_log_lik_fn_multidim():
    rng = np.random.default_rng(42)
    n_chains, n_draws, n_y0, n_y1 = 2, 50, 3, 4
    mu = rng.normal(size=(n_chains, n_draws))
    observed = rng.normal(size=(n_y0, n_y1))
    ll = sp.stats.norm.logpdf(
        observed[np.newaxis, np.newaxis, :, :], loc=mu[:, :, np.newaxis, np.newaxis]
    )

    data = azb.from_dict(
        {
            "posterior": {"mu": mu},
            "log_likelihood": {"y": ll},
            "observed_data": {"y": observed},
        }
    )

    def custom_ll(obs, dt):
        mu_vals = dt.posterior["mu"]
        return sp.stats.norm.logpdf(
            obs.values[np.newaxis, np.newaxis, :, :],
            loc=mu_vals.values[:, :, np.newaxis, np.newaxis],
        )

    result_standard = loo(data, var_name="y", pointwise=True)
    result_custom = loo(data, var_name="y", pointwise=True, log_lik_fn=custom_ll)

    assert_almost_equal(result_standard.elpd, result_custom.elpd, decimal=10)
    assert_almost_equal(result_standard.se, result_custom.se, decimal=10)
    assert result_custom.elpd_i.shape == (n_y0, n_y1)


def test_loo_i_numpy(centered_eight):
    xre = importorskip("xarray_einstats")

    data = centered_eight.copy(deep=True)
    del data["log_likelihood"]

    def numpy_log_lik(observed_i, datatree):
        school = observed_i.coords["school"].values.item()
        theta = datatree.posterior["theta"].sel(school=school)
        y_val = observed_i.values.item()
        return sp.stats.norm.logpdf(y_val, theta.values, scale=12.5)

    result = loo_i({"school": "Choate"}, data, var_name="obs", log_lik_fn=numpy_log_lik)

    assert isinstance(result, type(loo(centered_eight, pointwise=True)))
    assert result.log_weights.dims == ("chain", "draw")

    observed = data.observed_data["obs"].sel({"school": "Choate"})
    theta = data.posterior["theta"].sel({"school": "Choate"})
    log_lik_array = numpy_log_lik(observed, data)
    log_lik_da = xr.DataArray(
        log_lik_array,
        dims=("chain", "draw"),
        coords={"chain": theta.coords["chain"], "draw": theta.coords["draw"]},
    )

    expected_elpd = xre.stats.logsumexp(
        result.log_weights + log_lik_da, dims=["chain", "draw"]
    ).item()

    assert_almost_equal(result.elpd, expected_elpd, decimal=10)


def test_loo_jacobian(centered_eight):
    loo_no_jacobian = loo(centered_eight, pointwise=True)

    y_obs = centered_eight.observed_data["obs"].values
    y_positive = y_obs + np.abs(y_obs.min()) + 1

    log_jacobian_values = -np.log(2) - 0.5 * np.log(y_positive)
    log_jacobian = xr.DataArray(
        log_jacobian_values,
        dims=["school"],
        coords={"school": centered_eight.observed_data["obs"].coords["school"]},
    )
    loo_with_jacobian = loo(centered_eight, pointwise=True, log_jacobian=log_jacobian)

    elpd_i_no_jac = loo_no_jacobian.elpd_i.values
    elpd_i_with_jac = loo_with_jacobian.elpd_i.values
    expected_elpd_i = elpd_i_no_jac + log_jacobian_values
    assert_allclose(elpd_i_with_jac, expected_elpd_i, rtol=1e-10)

    expected_elpd = loo_no_jacobian.elpd + np.sum(log_jacobian_values)
    assert_almost_equal(loo_with_jacobian.elpd, expected_elpd, decimal=10)

    n_obs = len(y_obs)
    elpd_se_adjusted = (n_obs * np.var(elpd_i_with_jac, ddof=1)) ** 0.5

    assert_almost_equal(loo_with_jacobian.se, elpd_se_adjusted, decimal=10)
    assert_almost_equal(loo_with_jacobian.p, loo_no_jacobian.p, decimal=10)

    jacobian_da_reordered = xr.DataArray(
        log_jacobian_values[::-1],
        dims=["school"],
        coords={"school": centered_eight.log_likelihood["obs"].coords["school"][::-1]},
    )
    loo_with_jacobian_reordered = loo(
        centered_eight, pointwise=True, log_jacobian=jacobian_da_reordered
    )
    assert_allclose(loo_with_jacobian_reordered.elpd_i.values, expected_elpd_i, rtol=1e-10)

    assert loo_with_jacobian.elpd != loo_no_jacobian.elpd

    loo_no_pointwise = loo(centered_eight, pointwise=False, log_jacobian=log_jacobian)
    assert_almost_equal(loo_no_pointwise.elpd, expected_elpd, decimal=10)

    wrong_type_jacobian = np.ones(8)
    with pytest.raises(TypeError, match="log_jacobian must be an xarray.DataArray"):
        loo(centered_eight, pointwise=True, log_jacobian=wrong_type_jacobian)

    wrong_dims_jacobian = xr.DataArray(
        np.ones(5),
        dims=["wrong_dim"],
        coords={"wrong_dim": np.arange(5)},
    )
    with pytest.raises(ValueError, match="Missing dimensions"):
        loo(centered_eight, pointwise=True, log_jacobian=wrong_dims_jacobian)

    nan_jacobian = xr.DataArray(
        np.array([np.nan] + [0.1] * 7),
        dims=["school"],
        coords={"school": centered_eight.observed_data["obs"].coords["school"]},
    )
    with pytest.raises(ValueError, match="must contain only finite values"):
        loo(centered_eight, pointwise=True, log_jacobian=nan_jacobian)


def test_loo_log_weights_pareto_k_mismatch(centered_eight):
    loo_result = loo(centered_eight, pointwise=True)

    with pytest.raises(ValueError, match="Both log_weights and pareto_k must be provided together"):
        loo(centered_eight, log_weights=loo_result.log_weights, pareto_k=None)

    with pytest.raises(ValueError, match="Both log_weights and pareto_k must be provided together"):
        loo(centered_eight, log_weights=None, pareto_k=loo_result.pareto_k)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_loo_single_chain():
    rng = np.random.default_rng(42)

    single_chain_data = azb.from_dict(
        {
            "posterior": {"theta": rng.normal(size=(1, 100, 8))},
            "log_likelihood": {"obs": rng.normal(size=(1, 100, 8))},
            "observed_data": {"obs": rng.normal(size=8)},
        }
    )

    result = loo(single_chain_data, pointwise=True)

    assert result.n_samples == 100
    assert result.elpd is not None
    assert result.pareto_k is not None
    assert result.p is not None


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("reff_value", [0.5, 0.8, 1.0])
def test_loo_custom_reff(centered_eight, reff_value):
    result = loo(centered_eight, reff=reff_value, pointwise=True)

    assert result.elpd is not None
    assert result.p is not None
    assert result.kind == "loo"
    assert result.pareto_k is not None


def test_loo_i_with_precomputed_weights(centered_eight):
    loo_full = loo(centered_eight, pointwise=True)

    i = 3
    result_with_weights = loo_i(
        i, centered_eight, log_weights=loo_full.log_weights, pareto_k=loo_full.pareto_k
    )

    result_direct = loo_i(i, centered_eight)

    assert_almost_equal(result_with_weights.elpd, result_direct.elpd, decimal=10)
    assert_almost_equal(result_with_weights.pareto_k, result_direct.pareto_k, decimal=10)


def test_loo_i_jacobian(centered_eight):
    y_obs = centered_eight.observed_data["obs"].values
    y_positive = y_obs + np.abs(y_obs.min()) + 1

    log_jacobian_values = -np.log(2) - 0.5 * np.log(y_positive)
    log_jacobian = xr.DataArray(
        log_jacobian_values,
        dims=["school"],
        coords={"school": centered_eight.observed_data["obs"].coords["school"]},
    )

    result_no_jac = loo_i(0, centered_eight)
    result_with_jac = loo_i(0, centered_eight, log_jacobian=log_jacobian)

    expected_elpd = result_no_jac.elpd + log_jacobian_values[0]
    assert_almost_equal(result_with_jac.elpd, expected_elpd, decimal=10)
    assert_almost_equal(result_with_jac.p, result_no_jac.p, decimal=10)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_loo_multidimensional_observations():
    rng = np.random.default_rng(42)

    multi_dim_data = azb.from_dict(
        {
            "posterior": {"mu": rng.normal(size=(4, 100))},
            "log_likelihood": {"y": rng.normal(size=(4, 100, 3, 4))},
            "observed_data": {"y": rng.normal(size=(3, 4))},
        }
    )

    result = loo(multi_dim_data, pointwise=True)

    assert result.n_data_points == 12
    assert result.elpd_i.shape == (3, 4)
    assert result.pareto_k.shape == (3, 4)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_loo_i_multidimensional_indexing():
    rng = np.random.default_rng(42)

    multi_dim_data = azb.from_dict(
        {
            "posterior": {"mu": rng.normal(size=(4, 100))},
            "log_likelihood": {"y": rng.normal(size=(4, 100, 3, 4))},
            "observed_data": {"y": rng.normal(size=(3, 4))},
        }
    )

    result_int = loo_i(5, multi_dim_data)
    assert result_int.n_data_points == 1
    assert result_int.elpd is not None

    result_dict = loo_i({"y_dim_0": 1, "y_dim_1": 2}, multi_dim_data)
    assert result_dict.n_data_points == 1
    assert result_dict.elpd is not None

    loo_full = loo(multi_dim_data, pointwise=True)
    expected_elpd = loo_full.elpd_i.isel(y_dim_0=1, y_dim_1=2).item()
    assert_almost_equal(result_dict.elpd, expected_elpd, decimal=10)


def test_loo_var_name_explicit(centered_eight):
    result_explicit = loo(centered_eight, var_name="obs", pointwise=True)
    result_auto = loo(centered_eight, pointwise=True)

    assert_almost_equal(result_explicit.elpd, result_auto.elpd, decimal=10)
    assert_array_equal(result_explicit.pareto_k.values, result_auto.pareto_k.values)


def test_loo_consistency_between_pointwise_modes(centered_eight):
    result_pointwise_true = loo(centered_eight, pointwise=True)
    result_pointwise_false = loo(centered_eight, pointwise=False)

    assert_almost_equal(result_pointwise_true.elpd, result_pointwise_false.elpd, decimal=10)
    assert_almost_equal(result_pointwise_true.p, result_pointwise_false.p, decimal=10)
    assert_almost_equal(result_pointwise_true.se, result_pointwise_false.se, decimal=10)

    assert result_pointwise_true.elpd_i is not None
    assert result_pointwise_true.pareto_k is not None
    assert result_pointwise_false.elpd_i is None
    assert result_pointwise_false.pareto_k is None


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_loo_with_extreme_values():
    rng = np.random.default_rng(42)

    extreme_data = azb.from_dict(
        {
            "posterior": {"theta": rng.normal(size=(2, 50, 5))},
            "log_likelihood": {"obs": rng.normal(size=(2, 50, 5)) * 10 - 100},
            "observed_data": {"obs": rng.normal(size=5)},
        }
    )

    result = loo(extreme_data, pointwise=True)

    assert np.isfinite(result.elpd)
    assert np.all(np.isfinite(result.elpd_i.values))
    assert np.all(np.isfinite(result.pareto_k.values))


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_loo_i_with_different_var_names():
    rng = np.random.default_rng(42)

    multi_var_data = azb.from_dict(
        {
            "posterior": {"mu": rng.normal(size=(2, 50))},
            "log_likelihood": {
                "y1": rng.normal(size=(2, 50, 5)),
                "y2": rng.normal(size=(2, 50, 3)),
            },
            "observed_data": {
                "y1": rng.normal(size=5),
                "y2": rng.normal(size=3),
            },
        }
    )

    result_y1 = loo_i(0, multi_var_data, var_name="y1")
    assert result_y1.n_data_points == 1
    assert result_y1.elpd is not None

    result_y2 = loo_i(0, multi_var_data, var_name="y2")
    assert result_y2.n_data_points == 1
    assert result_y2.elpd is not None

    assert result_y1.elpd != result_y2.elpd


def test_loo_mixture(centered_eight):
    result_psis = loo(centered_eight, pointwise=True)

    with pytest.warns(UserWarning, match="mixture=True assumes"):
        result_mix = loo(centered_eight, mixture=True, pointwise=True)

    assert result_mix.kind == "loo"
    assert result_mix.scale == "log"
    assert result_mix.n_samples == result_psis.n_samples
    assert result_mix.n_data_points == result_psis.n_data_points
    assert_array_equal(result_mix.observed, centered_eight.observed_data["obs"])

    assert result_mix.elpd != result_psis.elpd
    assert not np.array_equal(result_mix.elpd_i.values, result_psis.elpd_i.values)

    assert_almost_equal(result_mix.elpd, result_mix.elpd_i.sum().item(), decimal=10)
    assert_almost_equal(result_psis.elpd, result_psis.elpd_i.sum().item(), decimal=10)

    assert np.isfinite(result_mix.elpd)
    assert np.all(np.isfinite(result_mix.elpd_i.values))
    assert np.all(np.isfinite(result_mix.pareto_k.values))


def test_loo_mixture_pareto_k_right_tail():
    rng = np.random.default_rng(42)
    noise = rng.normal(size=(4, 1000))
    log_x = np.log(rng.pareto(1 / 0.9, size=(4, 1000)) + 1)
    data = azb.from_dict(
        {
            "posterior": {"mu": rng.normal(size=(4, 1000))},
            "log_likelihood": {"y": np.stack([noise + log_x, noise], axis=-1)},
        }
    )
    with pytest.warns(UserWarning, match="mixture=True assumes"):
        result = loo(data, mixture=True, pointwise=True)
    assert np.all(result.pareto_k.values < 0)


@pytest.mark.parametrize("dim_order", [("school", "chain", "draw"), ("chain", "school", "draw")])
def test_loo_mixture_dim_order(centered_eight, dim_order):
    data = centered_eight.copy()
    data["log_likelihood"] = data.log_likelihood.dataset.transpose(*dim_order)

    with pytest.warns(UserWarning, match="mixture=True assumes"):
        expected = loo(centered_eight, mixture=True, pointwise=True)
    with pytest.warns(UserWarning, match="mixture=True assumes"):
        result = loo(data, mixture=True, pointwise=True)

    assert_almost_equal(result.elpd, expected.elpd)
    assert_almost_equal(result.p, expected.p)
    assert_allclose(result.elpd_i.values, expected.elpd_i.values)


def test_loo_mixture_p_loo():
    rng = np.random.default_rng(42)
    y = np.array([-1.2, -0.8, -0.5, -0.2, 0.0, 0.2, 0.4, 0.7, 1.1, 3.0])
    n = len(y)
    sigma2 = 1.0
    tau0_2 = 100.0

    v_post = 1.0 / (1.0 / tau0_2 + n / sigma2)
    m_post = v_post * (np.sum(y) / sigma2)
    lppd_true = sp.stats.norm.logpdf(y, loc=m_post, scale=np.sqrt(sigma2 + v_post))

    v_loo = 1.0 / (1.0 / tau0_2 + (n - 1) / sigma2)
    m_loo = v_loo * ((np.sum(y) - y) / sigma2)
    elpd_true = sp.stats.norm.logpdf(y, loc=m_loo, scale=np.sqrt(sigma2 + v_loo))
    p_loo_true = lppd_true - elpd_true

    log_pi = -elpd_true
    pi = np.exp(log_pi - np.max(log_pi))
    pi /= pi.sum()

    n_chains, n_draws = 4, 5000
    comp = rng.choice(n, size=n_chains * n_draws, p=pi)
    mu_mix = rng.normal(loc=m_loo[comp], scale=np.sqrt(v_loo))
    log_lik = sp.stats.norm.logpdf(y[None, :], loc=mu_mix[:, None], scale=np.sqrt(sigma2))
    data = azb.from_dict(
        {
            "posterior": {"mu": mu_mix.reshape(n_chains, n_draws)},
            "log_likelihood": {"y": log_lik.reshape(n_chains, n_draws, n)},
        }
    )

    with pytest.warns(UserWarning, match="mixture=True assumes"):
        result = loo(data, mixture=True, pointwise=True)

    _, p_loo_i, _ = data.log_likelihood["y"].azstats.loo_mixture()

    assert_allclose(result.elpd, elpd_true.sum(), atol=0.05)
    assert_allclose(result.p, p_loo_true.sum(), atol=0.05)
    assert_allclose(p_loo_i.values, p_loo_true, atol=0.02)
    assert np.all(p_loo_i.values >= 0)


def test_loo_mixture_log_weights(centered_eight):
    with pytest.warns(UserWarning, match="mixture=True assumes"):
        mix = loo(centered_eight, mixture=True, pointwise=True)

    log_norm = sp.special.logsumexp(mix.log_weights.values, axis=(0, 1))
    assert_allclose(log_norm, 0.0, atol=1e-12)

    reused = loo(
        centered_eight,
        pointwise=True,
        log_weights=mix.log_weights,
        pareto_k=mix.pareto_k,
    )
    assert_allclose(reused.elpd_i.values, mix.elpd_i.values)
    assert_allclose(reused.elpd, mix.elpd)
    assert_allclose(reused.se, mix.se)

    reused_i = loo_i(
        0,
        centered_eight,
        log_weights=mix.log_weights,
        pareto_k=mix.pareto_k,
    )
    assert_allclose(reused_i.elpd, mix.elpd_i.isel(school=0).item())


def test_loo_jax_arrays(centered_eight):
    """loo() must not raise when log_likelihood contains JAX arrays (immutability regression)."""
    jnp = importorskip("jax.numpy")

    # Copy first: centered_eight is a session-scoped fixture and must not be mutated.
    data = centered_eight.copy()
    # Replace the log_likelihood group values with JAX arrays to simulate a JAX backend.
    obs = data.log_likelihood["obs"]
    data.log_likelihood["obs"] = xr.DataArray(
        jnp.asarray(obs.values), dims=obs.dims, coords=obs.coords
    )

    result = loo(data, pointwise=True)
    assert np.isfinite(result.elpd)
    assert np.all(np.isfinite(result.pareto_k.values))
