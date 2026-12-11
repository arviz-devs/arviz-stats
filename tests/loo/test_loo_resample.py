"""Test loo_resample."""

# pylint: disable=redefined-outer-name
import numpy as np
import pytest

from ..helpers import importorskip

azb = importorskip("arviz_base")
xr = importorskip("xarray")

from arviz_stats import loo, loo_expectations, loo_resample


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_loo_resample_basic(centered_eight):
    res = loo_resample(centered_eight)
    assert isinstance(res, xr.DataTree)
    assert set(res.children) == {"posterior_predictive", "observed_data"}

    pp = res.posterior_predictive["obs"]
    orig_pp = centered_eight.posterior_predictive["obs"]
    n_draws = orig_pp.sizes["chain"] * orig_pp.sizes["draw"]
    assert pp.dims == ("chain", "draw", "school")
    assert pp.shape == (1, n_draws, orig_pp.sizes["school"])
    xr.testing.assert_equal(pp.coords["school"], orig_pp.coords["school"])
    xr.testing.assert_equal(res.observed_data["obs"], centered_eight.observed_data["obs"])

    loo_mean, _ = loo_expectations(centered_eight, kind="mean")
    np.testing.assert_allclose(pp.mean(("chain", "draw")), loo_mean, atol=1)


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_loo_resample_var_names_and_seed(centered_eight):
    res1 = loo_resample(centered_eight, var_names="obs", random_state=123)
    res2 = loo_resample(centered_eight, var_names=["obs"], random_state=np.random.default_rng(123))
    res3 = loo_resample(centered_eight, var_names="obs", random_state=456)

    xr.testing.assert_equal(res1.posterior_predictive["obs"], res2.posterior_predictive["obs"])
    assert not res1.posterior_predictive["obs"].equals(res3.posterior_predictive["obs"])


def test_loo_resample_precomputed_log_weights(centered_eight):
    orig_pp = centered_eight.posterior_predictive["obs"]
    schools = np.arange(orig_pp.sizes["school"])
    lw = xr.full_like(orig_pp, -1000.0)
    lw.values[0, schools, schools] = 0.0

    res = loo_resample(centered_eight, log_weights=lw)
    resampled = res.posterior_predictive["obs"].values[0]
    expected = np.broadcast_to(orig_pp.values[0, schools, schools], resampled.shape)
    np.testing.assert_array_equal(resampled, expected)


def test_loo_resample_multidimensional_obs():
    rng = np.random.default_rng(7)
    pp = xr.DataArray(
        rng.normal(size=(2, 50, 3, 4)),
        dims=["chain", "draw", "school", "measurement"],
        coords={"chain": [0, 1], "draw": np.arange(50), "school": ["a", "b", "c"]},
    )
    obs = xr.DataArray(
        rng.normal(size=(3, 4)),
        dims=["school", "measurement"],
        coords={"school": ["a", "b", "c"]},
    )
    lw = xr.zeros_like(pp)
    dt = xr.DataTree.from_dict(
        {
            "posterior_predictive": xr.Dataset({"y": pp}),
            "observed_data": xr.Dataset({"y": obs}),
        }
    )

    res = loo_resample(dt, log_weights=lw)
    assert res.posterior_predictive["y"].dims == ("chain", "draw", "school", "measurement")
    assert res.posterior_predictive["y"].shape == (1, 100, 3, 4)


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_loo_resample_dataarray_accessor(centered_eight):
    pp = centered_eight.posterior_predictive["obs"]
    expected = loo_resample(centered_eight).posterior_predictive["obs"]

    lw = loo(centered_eight, pointwise=True, var_name="obs").log_weights
    resampled = pp.azstats.loo_resample(lw)
    xr.testing.assert_equal(resampled, expected)
    assert resampled.name == "obs"

    lw_transposed = lw.transpose("school", "draw", "chain")
    resampled_t = pp.azstats.loo_resample(lw_transposed)
    xr.testing.assert_equal(resampled_t, expected)


def test_loo_resample_sample_dims(centered_eight):
    orig_pp = centered_eight.posterior_predictive["obs"]
    schools = np.arange(orig_pp.sizes["school"])
    lw = xr.full_like(orig_pp, -1000.0)
    lw.values[0, schools, schools] = 0.0

    pp_stacked = orig_pp.stack(sample=("chain", "draw"))
    lw_stacked = lw.stack(sample=("chain", "draw"))

    resampled = pp_stacked.azstats.loo_resample(lw_stacked, sample_dims="sample")
    assert resampled.dims == ("sample", "school")
    assert resampled.shape == (orig_pp.sizes["chain"] * orig_pp.sizes["draw"], 8)
    xr.testing.assert_equal(resampled.coords["school"], orig_pp.coords["school"])
    np.testing.assert_array_equal(resampled.coords["sample"].values, np.arange(resampled.shape[0]))
    expected = np.broadcast_to(orig_pp.values[0, schools, schools], resampled.shape)
    np.testing.assert_array_equal(resampled.values, expected)

    with azb.rc_context(rc={"data.sample_dims": ["sample"]}):
        resampled_rc = pp_stacked.azstats.loo_resample(lw_stacked)
    xr.testing.assert_equal(resampled_rc, resampled)

    pp_custom = orig_pp.rename({"chain": "c", "draw": "d"})
    lw_custom = lw.rename({"chain": "c", "draw": "d"})
    resampled_custom = pp_custom.azstats.loo_resample(lw_custom, sample_dims=["c", "d"])
    assert resampled_custom.dims == ("c", "d", "school")
    assert resampled_custom.shape == (1, 2000, 8)
    np.testing.assert_array_equal(resampled_custom.values[0], expected)


def test_loo_resample_dataarray_no_obs_dims(centered_eight):
    mu = centered_eight.posterior["mu"]
    lw = xr.zeros_like(mu)
    resampled = mu.azstats.loo_resample(lw, random_state=42)
    assert resampled.dims == ("chain", "draw")
    assert resampled.shape == (1, mu.sizes["chain"] * mu.sizes["draw"])
    assert resampled.name == "mu"
