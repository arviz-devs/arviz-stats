"""Test loo_resample."""

# pylint: disable=redefined-outer-name
import numpy as np
import pytest

from ..helpers import importorskip

azb = importorskip("arviz_base")
xr = importorskip("xarray")

from arviz_stats import loo, loo_resample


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


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_loo_resample_var_names_and_seed(centered_eight):
    res1 = loo_resample(centered_eight, var_names="obs", random_state=123)
    res2 = loo_resample(centered_eight, var_names=["obs"], random_state=np.random.default_rng(123))
    res3 = loo_resample(centered_eight, var_names="obs", random_state=456)

    xr.testing.assert_equal(res1.posterior_predictive["obs"], res2.posterior_predictive["obs"])
    assert not res1.posterior_predictive["obs"].equals(res3.posterior_predictive["obs"])


@pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
def test_loo_resample_precomputed_log_weights(centered_eight):
    orig_pp = centered_eight.posterior_predictive["obs"]
    lw = xr.full_like(orig_pp, -1000.0)
    lw.loc[{"chain": 0, "draw": 0}] = 0.0

    res_da = loo_resample(centered_eight, var_names="obs", log_weights=lw)
    expected = orig_pp.sel(chain=0, draw=0)
    assert np.all(res_da.posterior_predictive["obs"].values == expected.values)

    lw_ds = loo(centered_eight, pointwise=True, var_name="obs").log_weights.to_dataset(name="obs")
    res_ds = loo_resample(centered_eight, log_weights=lw_ds)
    assert res_ds.posterior_predictive["obs"].shape == (
        1,
        orig_pp.sizes["chain"] * orig_pp.sizes["draw"],
        orig_pp.sizes["school"],
    )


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


def test_loo_resample_missing_groups(centered_eight):
    dt_no_pp = xr.DataTree.from_dict({"observed_data": centered_eight.observed_data})
    with pytest.raises(ValueError, match="posterior_predictive"):
        loo_resample(dt_no_pp)

    dt_no_obs = xr.DataTree.from_dict({"posterior_predictive": centered_eight.posterior_predictive})
    with pytest.raises(ValueError, match="observed_data"):
        loo_resample(dt_no_obs)
