"""Test re-loo for PSIS-LOO-CV."""

# pylint: disable=redefined-outer-name, no-self-use, unused-argument
import warnings
from copy import deepcopy

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_almost_equal

from ..helpers import importorskip

azb = importorskip("arviz_base")
xr = importorskip("xarray")

from arviz_stats import loo, reloo
from arviz_stats.loo.wrapper import SamplingWrapper
from arviz_stats.utils import ELPDDataLOO, ELPDDataLOOKFold


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo(mock_wrapper_reloo, high_k_loo_data):
    result = reloo(
        mock_wrapper_reloo,
        loo_orig=high_k_loo_data,
        k_threshold=0.7,
    )
    assert isinstance(result, ELPDDataLOO)
    assert result.kind == "loo"
    assert result.pareto_k.values[0] == 0.0
    assert result.pareto_k.values[2] == 0.0
    assert result.pareto_k.values[5] == 0.0
    assert result.pareto_k.values[1] == high_k_loo_data.pareto_k.values[1]
    assert result.pareto_k.values[3] == high_k_loo_data.pareto_k.values[3]
    assert result.pareto_k.values[4] == high_k_loo_data.pareto_k.values[4]
    assert result.pareto_k.values[6] == high_k_loo_data.pareto_k.values[6]
    assert result.pareto_k.values[7] == high_k_loo_data.pareto_k.values[7]


def test_reloo_wrapper_validation():
    with pytest.raises(TypeError, match="wrapper must be an instance of SamplingWrapper"):
        reloo("not_a_wrapper")

    class IncompleteSamplingWrapper(SamplingWrapper):  # pylint: disable=abstract-method
        def sel_observations(self, idx):
            return None, None

    incomplete_wrapper = IncompleteSamplingWrapper(model=None)
    with pytest.raises(TypeError, match="does not implement all methods required"):
        reloo(incomplete_wrapper)

    class NoLogLikWrapper(SamplingWrapper):  # pylint: disable=abstract-method
        def sel_observations(self, idx):
            return None, None

        def sample(self, modified_observed_data):
            return None

        def get_inference_data(self, fitted_model):
            return None

    no_log_lik_wrapper = NoLogLikWrapper(model=None)
    assert no_log_lik_wrapper.check_implemented_methods(
        ["sel_observations", "sample", "get_inference_data", "log_likelihood__i"]
    ) == ["log_likelihood__i"]
    with pytest.raises(TypeError, match="log_likelihood__i"):
        reloo(no_log_lik_wrapper)


def test_sampling_wrapper_log_lik_fun_init():
    def log_lik(y, mu):
        return -0.5 * (y - mu) ** 2

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wrapper = SamplingWrapper(model=None, log_lik_fun=log_lik, posterior_vars=["mu"])
    assert not any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert wrapper.check_implemented_methods(["log_likelihood__i"]) == []

    empty_vars_wrapper = SamplingWrapper(model=None, log_lik_fun=log_lik, posterior_vars=[])
    assert empty_vars_wrapper.posterior_vars == []

    with pytest.raises(ValueError, match="posterior_vars"):
        SamplingWrapper(model=None, log_lik_fun=log_lik)

    with pytest.raises(TypeError, match="log_lik_fun must be a callable object or None"):
        SamplingWrapper(model=None, log_lik_fun="not_callable")

    with pytest.warns(DeprecationWarning, match="is_ufunc"):
        SamplingWrapper(model=None, log_lik_fun=log_lik, is_ufunc=True, posterior_vars=["mu"])


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_with_log_lik_fun(mock_wrapper_reloo, non_centered_eight, high_k_loo_data):
    class LogLikFunWrapper(SamplingWrapper):  # pylint: disable=abstract-method
        def sel_observations(self, idx):
            obs_data = self.idata_orig.observed_data["obs"]
            all_indices = list(range(len(obs_data)))
            all_indices.remove(idx)
            return obs_data.isel(school=all_indices), obs_data.isel(school=idx)

        def sample(self, modified_observed_data):
            obs_schools = set(self.idata_orig.observed_data.school.values)
            kept_schools = set(modified_observed_data.school.values)
            (excluded_school,) = obs_schools - kept_schools
            return {"excluded_school": excluded_school}

        def get_inference_data(self, fitted_model):
            return self.idata_orig.assign(
                posterior=self.idata_orig.posterior.sel(school=fitted_model["excluded_school"])
            )

    def normal_log_lik(y, theta, sigma=12.5):
        return -0.5 * np.log(2 * np.pi * sigma**2) - 0.5 * ((y - theta) / sigma) ** 2

    wrapper = LogLikFunWrapper(
        model=None,
        idata_orig=non_centered_eight,
        log_lik_fun=normal_log_lik,
        posterior_vars=["theta"],
        log_lik_kwargs={"sigma": 12.5},
    )
    assert (
        wrapper.check_implemented_methods(
            ["sel_observations", "sample", "get_inference_data", "log_likelihood__i"]
        )
        == []
    )

    expected = reloo(mock_wrapper_reloo, loo_orig=high_k_loo_data, k_threshold=0.7)
    result = reloo(wrapper, loo_orig=high_k_loo_data, k_threshold=0.7)

    assert_allclose(result.elpd, expected.elpd)
    assert_allclose(result.elpd_i, expected.elpd_i)
    assert_allclose(result.pareto_k, expected.pareto_k)


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_multidimensional(mock_2d_data, mock_wrapper_2d):
    loo_orig = loo(mock_2d_data, pointwise=True, var_name="log_lik")
    loo_modified = ELPDDataLOO(
        elpd=loo_orig.elpd,
        se=loo_orig.se,
        p=loo_orig.p,
        good_k=loo_orig.good_k,
        n_samples=loo_orig.n_samples,
        n_data_points=loo_orig.n_data_points,
        warning=True,
        scale=loo_orig.scale,
        elpd_i=loo_orig.elpd_i.copy(),
        pareto_k=loo_orig.pareto_k.copy(),
    )

    high_k_locations = [
        {"school": "school_0", "measurement": "meas_1"},
        {"school": "school_1", "measurement": "meas_2"},
        {"school": "school_2", "measurement": "meas_0"},
    ]

    for loc in high_k_locations:
        loo_modified.pareto_k.loc[loc] = 0.85

    result = reloo(mock_wrapper_2d, loo_orig=loo_modified, k_threshold=0.7)

    for loc in high_k_locations:
        assert result.pareto_k.loc[loc] == 0.0

    unchanged_loc = {"school": "school_0", "measurement": "meas_0"}
    assert result.pareto_k.loc[unchanged_loc] == loo_modified.pareto_k.loc[unchanged_loc]


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_with_log_weights(mock_wrapper_reloo):
    loo_result = loo(mock_wrapper_reloo.idata_orig, pointwise=True, var_name="obs")

    result_with_weights = reloo(
        mock_wrapper_reloo,
        loo_orig=loo_result,
        k_threshold=0.7,
        pointwise=True,
        var_name="obs",
    )

    assert result_with_weights.elpd is not None and not np.isnan(result_with_weights.elpd)
    assert result_with_weights.se is not None and not np.isnan(result_with_weights.se)
    assert result_with_weights.p is not None and not np.isnan(result_with_weights.p)


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_log_weights_storage(mock_wrapper_reloo, high_k_loo_data):
    result_pw_true = reloo(
        mock_wrapper_reloo, loo_orig=high_k_loo_data, k_threshold=0.7, pointwise=True
    )

    assert result_pw_true.log_weights is not None
    bad_k_mask = high_k_loo_data.pareto_k > 0.7
    assert np.all(np.isnan(result_pw_true.log_weights.values[bad_k_mask]))
    good_k_mask = ~bad_k_mask
    assert_array_almost_equal(
        result_pw_true.log_weights.values[good_k_mask],
        high_k_loo_data.log_weights.values[good_k_mask],
    )

    result_pw_false = reloo(
        mock_wrapper_reloo, loo_orig=high_k_loo_data, k_threshold=0.7, pointwise=False
    )

    assert result_pw_false.log_weights is not None
    assert_array_almost_equal(
        result_pw_false.log_weights.values, high_k_loo_data.log_weights.values
    )


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_loo_orig_none(mock_wrapper_reloo):
    result = reloo(mock_wrapper_reloo, loo_orig=None, k_threshold=0.7, var_name="obs")
    assert isinstance(result, ELPDDataLOO)
    assert result.kind == "loo"
    assert result.elpd is not None
    assert result.se is not None


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_loo_orig_none_elpd_data_input(mock_wrapper_reloo, high_k_loo_data):
    result = reloo(mock_wrapper_reloo, log_weights=high_k_loo_data, k_threshold=0.7)
    assert isinstance(result, ELPDDataLOO)
    assert result.pareto_k is not None


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_missing_pointwise_data(mock_wrapper_reloo):
    loo_data_no_pointwise = loo(mock_wrapper_reloo.data, pointwise=False, var_name="obs")
    with pytest.raises(ValueError, match="reloo requires pointwise LOO results"):
        reloo(mock_wrapper_reloo, loo_orig=loo_data_no_pointwise)


def test_reloo_invalid_loo_orig_type(mock_wrapper_reloo):
    with pytest.raises(TypeError, match="loo_orig must be an ELPDDataLOO object"):
        reloo(mock_wrapper_reloo, loo_orig="not_elpd_data")


def test_reloo_rejects_kfold_result(mock_wrapper_reloo):
    kfold_result = ELPDDataLOOKFold(
        elpd=-30.0,
        se=2.0,
        p=3.0,
        n_samples=100,
        n_data_points=8,
        scale="log",
        warning=False,
        good_k=None,
        n_folds=4,
    )
    with pytest.raises(TypeError, match="loo_orig must be an ELPDDataLOO object"):
        reloo(mock_wrapper_reloo, loo_orig=kfold_result)


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_no_bad_observations(mock_wrapper_reloo, high_k_loo_data):
    result = reloo(mock_wrapper_reloo, loo_orig=high_k_loo_data, k_threshold=1.5)
    assert isinstance(result, ELPDDataLOO)
    assert_array_almost_equal(result.pareto_k.values, high_k_loo_data.pareto_k.values)
    assert_array_almost_equal(result.elpd_i.values, high_k_loo_data.elpd_i.values)


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_no_bad_observations_pointwise_false(mock_wrapper_reloo, high_k_loo_data):
    result = reloo(mock_wrapper_reloo, loo_orig=high_k_loo_data, k_threshold=1.5, pointwise=False)
    assert isinstance(result, ELPDDataLOO)
    assert result.elpd_i is None
    assert result.pareto_k is None


@pytest.mark.parametrize("k_threshold", [0.5, 0.7, 0.9, 1.0])
@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_k_threshold_values(mock_wrapper_reloo, high_k_loo_data, k_threshold):
    result = reloo(mock_wrapper_reloo, loo_orig=high_k_loo_data, k_threshold=k_threshold)
    assert isinstance(result, ELPDDataLOO)
    if k_threshold < 0.8:
        bad_k_count = np.sum(high_k_loo_data.pareto_k.values > k_threshold)
        refitted_count = np.sum(result.pareto_k.values == 0.0)
        assert refitted_count == bad_k_count


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_k_threshold_none(mock_wrapper_reloo, high_k_loo_data):
    result = reloo(mock_wrapper_reloo, loo_orig=high_k_loo_data, k_threshold=None)
    assert isinstance(result, ELPDDataLOO)


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_var_name(mock_wrapper_reloo):
    result = reloo(mock_wrapper_reloo, loo_orig=None, var_name="obs", k_threshold=0.7)
    assert isinstance(result, ELPDDataLOO)
    assert result.kind == "loo"


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_pointwise_false(mock_wrapper_reloo, high_k_loo_data):
    result = reloo(mock_wrapper_reloo, loo_orig=high_k_loo_data, k_threshold=0.7, pointwise=False)
    assert isinstance(result, ELPDDataLOO)
    assert result.elpd_i is None
    assert result.pareto_k is None


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_updates_summary_statistics(mock_wrapper_reloo, high_k_loo_data):
    result = reloo(mock_wrapper_reloo, loo_orig=high_k_loo_data, k_threshold=0.7)
    assert result.elpd != high_k_loo_data.elpd
    assert result.se != high_k_loo_data.se
    assert result.p != high_k_loo_data.p


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_warning_flag(mock_wrapper_reloo, high_k_loo_data):
    result_high_threshold = reloo(mock_wrapper_reloo, loo_orig=high_k_loo_data, k_threshold=1.5)
    assert result_high_threshold.warning is True

    result_low_threshold = reloo(mock_wrapper_reloo, loo_orig=high_k_loo_data, k_threshold=0.5)
    max_k = np.max(result_low_threshold.pareto_k.values)
    if max_k <= result_low_threshold.good_k:
        assert not result_low_threshold.warning


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_p_loo_i_computation(mock_wrapper_reloo, high_k_loo_data):
    loo_data_no_p_loo = deepcopy(high_k_loo_data)
    loo_data_no_p_loo.p_loo_i = None
    result = reloo(mock_wrapper_reloo, loo_orig=loo_data_no_p_loo, k_threshold=0.7)
    assert result.p_loo_i is not None


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_preserves_good_k_values(mock_wrapper_reloo, high_k_loo_data):
    result = reloo(mock_wrapper_reloo, loo_orig=high_k_loo_data, k_threshold=0.7)
    good_k_mask = high_k_loo_data.pareto_k <= 0.7
    good_k_indices = np.where(good_k_mask.values)
    for idx in zip(*good_k_indices):
        assert result.pareto_k.values[idx] == high_k_loo_data.pareto_k.values[idx]


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_elpd_data_without_log_weights(mock_wrapper_reloo):
    loo_result = loo(mock_wrapper_reloo.data, pointwise=True, var_name="obs")
    loo_result_no_weights = ELPDDataLOO(
        elpd=loo_result.elpd,
        se=loo_result.se,
        p=loo_result.p,
        good_k=loo_result.good_k,
        n_samples=loo_result.n_samples,
        n_data_points=loo_result.n_data_points,
        warning=loo_result.warning,
        scale=loo_result.scale,
        elpd_i=loo_result.elpd_i,
        pareto_k=loo_result.pareto_k,
        log_weights=None,
    )
    with pytest.raises(ValueError, match="ELPDData object does not contain log_weights"):
        reloo(mock_wrapper_reloo, log_weights=loo_result_no_weights)


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_dataset_log_weights(mock_2d_data, mock_wrapper_2d):
    loo_orig = loo(mock_2d_data, pointwise=True, var_name="log_lik")
    loo_modified = ELPDDataLOO(
        elpd=loo_orig.elpd,
        se=loo_orig.se,
        p=loo_orig.p,
        good_k=loo_orig.good_k,
        n_samples=loo_orig.n_samples,
        n_data_points=loo_orig.n_data_points,
        warning=True,
        scale=loo_orig.scale,
        elpd_i=loo_orig.elpd_i.copy(),
        pareto_k=loo_orig.pareto_k.copy(),
    )
    loo_modified.pareto_k.loc[{"school": "school_0", "measurement": "meas_0"}] = 0.85
    result = reloo(mock_wrapper_2d, loo_orig=loo_modified, k_threshold=0.7)
    assert result.pareto_k.loc[{"school": "school_0", "measurement": "meas_0"}] == 0.0


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_se_uses_sample_variance(mock_wrapper_reloo, high_k_loo_data):
    result = reloo(mock_wrapper_reloo, loo_orig=high_k_loo_data, k_threshold=0.7, pointwise=True)
    expected_se = np.sqrt(result.n_data_points * np.var(result.elpd_i.values, ddof=1))
    assert_allclose(result.se, expected_se)


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_log_weights_obs_dim_last(mock_wrapper_reloo, high_k_loo_data):
    loo_orig = deepcopy(high_k_loo_data)
    loo_orig.log_weights = loo_orig.log_weights.transpose("chain", "draw", "school")

    result = reloo(mock_wrapper_reloo, loo_orig=loo_orig, k_threshold=0.7, pointwise=True)

    bad_k_mask = high_k_loo_data.pareto_k.values > 0.7
    all_nan_per_obs = np.isnan(result.log_weights).all(dim=("chain", "draw")).values
    assert np.array_equal(all_nan_per_obs, bad_k_mask)
    assert not np.isnan(result.log_weights).all(dim=("draw", "school")).values.any()


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_dataset_log_weights_pointwise(mock_wrapper_reloo, high_k_loo_data):
    loo_orig = deepcopy(high_k_loo_data)
    loo_orig.log_weights = xr.Dataset({"obs": loo_orig.log_weights})

    result = reloo(
        mock_wrapper_reloo, loo_orig=loo_orig, var_name="obs", k_threshold=0.7, pointwise=True
    )

    bad_k_mask = high_k_loo_data.pareto_k.values > 0.7
    assert isinstance(result.log_weights, xr.DataArray)
    assert np.all(np.isnan(result.log_weights.values[bad_k_mask]))
    assert not np.any(np.isnan(result.log_weights.values[~bad_k_mask]))


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_log_likelihood_shape_error(mock_wrapper_reloo, high_k_loo_data):
    class BadLogLikWrapper(type(mock_wrapper_reloo)):
        def log_likelihood__i(self, excluded_obs, idata__i):
            log_lik = super().log_likelihood__i(excluded_obs, idata__i)
            return xr.concat([log_lik, log_lik], dim="extra")

    wrapper = BadLogLikWrapper(None, idata_orig=mock_wrapper_reloo.idata_orig)
    with pytest.raises(ValueError, match="log_likelihood__i"):
        reloo(wrapper, loo_orig=high_k_loo_data, k_threshold=0.7)


def test_reloo_requires_idata_orig(mock_wrapper_reloo, high_k_loo_data):
    wrapper = type(mock_wrapper_reloo)(None, idata_orig=None)

    with pytest.raises(ValueError, match="idata_orig"):
        reloo(wrapper, loo_orig=high_k_loo_data, k_threshold=0.7)


def test_reloo_loo_orig_size_mismatch(mock_wrapper_reloo, high_k_loo_data):
    idata_subset = mock_wrapper_reloo.idata_orig.isel(school=slice(0, 7))
    wrapper = type(mock_wrapper_reloo)(None, idata_orig=idata_subset)

    with pytest.raises(ValueError, match="do not match"):
        reloo(wrapper, loo_orig=high_k_loo_data, k_threshold=0.7)


def test_reloo_log_jacobian(mock_wrapper_reloo, non_centered_eight):
    log_jacobian = xr.DataArray(
        np.linspace(0.5, 1.5, 8),
        dims="school",
        coords={"school": non_centered_eight.observed_data.school},
    )
    loo_orig = loo(non_centered_eight, pointwise=True)
    loo_orig_jacobian = loo(non_centered_eight, pointwise=True, log_jacobian=log_jacobian)

    result = reloo(mock_wrapper_reloo, loo_orig=loo_orig, k_threshold=0.6)
    result_jacobian = reloo(mock_wrapper_reloo, loo_orig=loo_orig_jacobian, k_threshold=0.6)

    expected = result.elpd_i + log_jacobian
    assert_allclose(result_jacobian.elpd_i, expected)
    assert_allclose(result_jacobian.elpd, expected.sum())
    assert_allclose(result_jacobian.se, np.sqrt(8 * expected.var(ddof=1)))
    assert_allclose(result_jacobian.p, result.p)


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_reloo_repeated_obs_labels(non_centered_eight):
    class Wrapper(SamplingWrapper):  # pylint: disable=abstract-method
        def sel_observations(self, idx):
            obs = self.idata_orig.observed_data["obs"]
            return obs.drop_isel(school=idx), obs.isel(school=idx)

        def sample(self, modified_observed_data):
            return None

        def get_inference_data(self, fitted_model):
            return self.idata_orig

        def log_likelihood__i(self, excluded_obs, idata__i):
            return xr.full_like(idata__i.posterior["mu"], -1.0)

    data = non_centered_eight.copy()
    log_lik = data.log_likelihood.to_dataset()
    data["log_likelihood"] = log_lik.assign_coords(school=["a", "b", "c", "d"] * 2)
    loo_orig = loo(data, pointwise=True)
    loo_orig.pareto_k.values[:] = [0.1, 0.1, 0.1, 0.1, 0.1, 0.9, 0.1, 0.1]

    result = reloo(Wrapper(model=None, idata_orig=data), loo_orig=loo_orig, k_threshold=0.7)

    assert_allclose(result.pareto_k.values, [0.1, 0.1, 0.1, 0.1, 0.1, 0.0, 0.1, 0.1])
    assert_allclose(result.elpd_i.values[5], -1.0)
    assert_allclose(result.elpd_i.values[1], loo_orig.elpd_i.values[1])
    assert_allclose(result.log_weights.isel(school=1), loo_orig.log_weights.isel(school=1))
