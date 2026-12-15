"""Test thinning function."""

# pylint: disable=redefined-outer-name
import numpy as np
import pytest

from .helpers import importorskip

xr = importorskip("xarray")
azb = importorskip("arviz_base")


from arviz_stats.manipulation import thin, weight_predictions


@pytest.mark.parametrize("factor", [2, 5, 10])
def test_thin_numpy(factor):
    rng = np.random.default_rng(42)
    data = rng.normal(size=(4, 100, 3))
    thinned = thin(data, factor=factor, chain_axis=0, draw_axis=1)
    assert thinned.shape == (4, 100 // factor, 3)


def test_thin_numpy_large_factor():
    rng = np.random.default_rng(42)
    data = rng.normal(size=(4, 100, 3))
    thinned = thin(data, factor=200, chain_axis=0, draw_axis=1)
    assert thinned.shape == (4, 1, 3)


def test_thin_numpy_list():
    data = [[1, 2, 3, 4], [5, 6, 7, 8]]
    thinned = thin(data, factor=2, chain_axis=0, draw_axis=1)
    assert thinned.shape == (2, 2)


def test_thin_numpy_tuple():
    data = ((1, 2, 3, 4), (5, 6, 7, 8))
    thinned = thin(data, factor=2, chain_axis=0, draw_axis=1)
    assert thinned.shape == (2, 2)


def test_thin_ndarray_ci_prob(centered_eight):
    da = centered_eight.posterior["mu"]
    with azb.rc_context(rc={"stats.ci_prob": 0.7}):
        assert thin(da.values).shape == da.azstats.thin().shape


@pytest.mark.parametrize("factor", [2, 5, 10])
def test_thin_dataarray(datatree, factor):
    data = datatree.posterior.theta
    thinned = thin(data, factor=factor)
    assert thinned.sizes["chain"] == data.sizes["chain"]
    assert thinned.sizes["draw"] == data.sizes["draw"] // factor


def test_thin_dataarray_with_coords(datatree):
    data = datatree.posterior.theta
    hierarchies = [0, 4]
    thinned = thin(data, factor=5, coords={"hierarchy": hierarchies})
    assert thinned.sizes["hierarchy"] == 2
    assert all(h in thinned.hierarchy.values for h in hierarchies)


@pytest.mark.parametrize("factor", [2, 5, 10])
def test_thin_dataset(datatree, factor):
    data = datatree.posterior
    thinned = thin(data, factor=factor)
    assert thinned.sizes["chain"] == data.sizes["chain"]
    assert thinned.sizes["draw"] == data.sizes["draw"] // factor
    for var in data.data_vars:
        assert var in thinned


def test_thin_dataset_with_coords(datatree):
    data = datatree.posterior
    hierarchies = [0, 4]
    thinned = thin(data, factor=5, coords={"hierarchy": hierarchies})
    assert thinned.sizes["hierarchy"] == 2


@pytest.mark.parametrize("factor", [2, 5, 10])
def test_thin_datatree(datatree, factor):
    original_draws = datatree.posterior.sizes["draw"]
    thinned = thin(datatree, factor=factor)
    expected_draws = original_draws // factor
    assert thinned.sizes["draw"] == expected_draws
    assert thinned.sizes["chain"] == datatree.posterior.sizes["chain"]


def test_thin_datatree_with_coords(datatree):
    hierarchies = [0, 4]
    thinned = thin(datatree, factor=5, coords={"hierarchy": hierarchies})
    assert thinned.sizes["hierarchy"] == 2
    assert all(h in thinned.hierarchy.values for h in hierarchies)


def test_thin_datatree_var_names(datatree):
    var_names = ["mu", "tau"]
    thinned = thin(datatree, factor=5, var_names=var_names)
    for var in var_names:
        assert var in thinned
    for var in datatree.posterior.data_vars:
        if var not in var_names:
            assert var not in thinned


def test_thin_datatree_single_var(datatree):
    thinned = thin(datatree, factor=5, var_names="mu")
    assert "mu" in thinned
    assert "tau" not in thinned


def test_thin_auto_factor(datatree):
    thinned = thin(datatree, factor="auto")
    assert thinned.sizes["draw"] <= datatree.posterior.sizes["draw"]


def test_thin_different_sample_dims(datatree):
    thinned = thin(datatree.posterior, factor=2, sample_dims=["draw"])
    assert thinned.sizes["draw"] == datatree.posterior.sizes["draw"] // 2


def test_thin_invalid_factor(datatree):
    data = datatree.posterior["mu"]
    with pytest.raises(ValueError, match="factor must be greater than 1"):
        thin(data, factor=0)


def test_weight_predictions_preserves_coords():
    dt = azb.load_arviz_data("centered_eight")

    # Add NON-index coordinate to all groups
    dt = dt.map_over_datasets(
        lambda ds: ds.assign_coords(school=("school", ["a", "b", "c", "d", "e", "f", "g", "h"]))
    )

    out = weight_predictions([dt, dt])

    # ---- observed_data ----
    for coord in dt.observed_data.coords:
        assert coord in out.observed_data.coords
        assert (out.observed_data.coords[coord] == dt.observed_data.coords[coord]).all()

    # ---- posterior_predictive ----
    for coord in dt.posterior_predictive.coords:
        assert coord in out.posterior_predictive.coords


@pytest.mark.parametrize(
    ("sample_dims", "shape", "out_dim"),
    [
        (["iteration", "walker"], (4, 25), "sample"),
        (["draw"], (100,), "draw"),
        (["sample"], (100,), "sample"),
    ],
)
def test_weight_predictions_sample_dims(sample_dims, shape, out_dim):
    dts = [
        xr.DataTree.from_dict(
            {
                "posterior_predictive": xr.Dataset(
                    {"y": ([*sample_dims, "obs"], np.full((*shape, 3), value, dtype=float))}
                ),
                "observed_data": xr.Dataset({"y": ("obs", np.zeros(3))}),
            }
        )
        for value in (0, 1)
    ]

    out = weight_predictions(dts, weights=[0.25, 0.75], sample_dims=sample_dims, random_seed=0)

    y = out.posterior_predictive["y"]
    assert dict(y.sizes) == {out_dim: 100, "obs": 3}
    assert y.mean().item() == pytest.approx(0.75)
