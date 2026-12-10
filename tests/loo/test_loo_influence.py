"""Test loo_influence function for PSIS-LOO-CV."""

# pylint: disable=redefined-outer-name, unused-argument
import pytest

from ..helpers import importorskip

np = importorskip("numpy")
azb = importorskip("arviz_base")
xr = importorskip("xarray")

from numpy.testing import assert_array_equal

from arviz_stats.loo import loo_influence


def test_loo_influential_invalid_kind(centered_eight):
    with pytest.raises(ValueError, match="kind must be one of"):
        loo_influence(centered_eight, kind="invalid")


def test_loo_influential_invalid_group(centered_eight):
    with pytest.raises(ValueError, match="group must be either"):
        loo_influence(centered_eight, group="invalid_group")


def test_loo_influential_quantile_without_probs(centered_eight):
    with pytest.raises(ValueError, match="probs must be provided when kind is 'quantile'"):
        loo_influence(centered_eight, kind="quantile")


def test_loo_influential_invalid_var_name(centered_eight):
    with pytest.raises(KeyError):
        loo_influence(centered_eight, var_names="nonexistent")


@pytest.mark.parametrize("kind", ["mean", "median", "sd", "var"])
def test_loo_influential_basic(centered_eight, kind):
    shift, khat = loo_influence(centered_eight, kind=kind)

    assert shift["obs"].shape == (8,)
    assert np.all(np.isfinite(shift["obs"].values))
    assert np.all(shift["obs"].values >= 0)

    assert np.all(np.isfinite(khat.values))
    assert khat.shape == (8,)


def test_loo_influential_standardize_mean(centered_eight):
    shift_std, _ = loo_influence(centered_eight, kind="mean", standardize=True)
    shift_raw, _ = loo_influence(centered_eight, kind="mean", standardize=False)

    assert not np.allclose(shift_std["obs"].values, shift_raw["obs"].values)
    assert np.all(shift_std["obs"].values >= 0)
    assert np.all(shift_raw["obs"].values >= 0)


def test_loo_influential_standardize_median(centered_eight):
    shift_std, _ = loo_influence(centered_eight, kind="median", standardize=True)
    shift_raw, _ = loo_influence(centered_eight, kind="median", standardize=False)

    assert not np.allclose(shift_std["obs"].values, shift_raw["obs"].values)
    assert np.all(shift_std["obs"].values >= 0)
    assert np.all(shift_raw["obs"].values >= 0)


@pytest.mark.parametrize("kind", ["sd", "var"])
def test_loo_influential_standardize_applied_for_sd_var(centered_eight, kind):
    """Standardization should change the shift for sd/var, but khat is unaffected."""
    shift_std, khat_std = loo_influence(centered_eight, kind=kind, standardize=True)
    shift_raw, khat_raw = loo_influence(centered_eight, kind=kind, standardize=False)

    assert not np.allclose(shift_std["obs"].values, shift_raw["obs"].values)
    assert np.all(shift_std["obs"].values >= 0)
    assert np.all(shift_raw["obs"].values >= 0)
    assert_array_equal(khat_std.values, khat_raw.values)


def test_loo_influential_quantile(centered_eight):
    shift, _ = loo_influence(centered_eight, kind="quantile", probs=[0.25, 0.75])

    assert shift.shape == (8,)
    assert np.all(np.isfinite(shift.values))
    assert np.all(shift.values >= 0)


@pytest.mark.parametrize("scalar_prob", [0.5, np.float64(0.5)])
def test_loo_influential_quantile_scalar_probs(centered_eight, scalar_prob):
    shift_scalar, khat_scalar = loo_influence(centered_eight, kind="quantile", probs=scalar_prob)
    shift_list, khat_list = loo_influence(centered_eight, kind="quantile", probs=[0.5])

    xr.testing.assert_identical(shift_scalar, shift_list)
    xr.testing.assert_identical(khat_scalar, khat_list)


def test_loo_influential_quantile_scalar_probs_dataset(centered_eight):
    shift_scalar, khat_scalar = loo_influence(
        centered_eight, group="posterior", kind="quantile", probs=0.5
    )
    shift_list, khat_list = loo_influence(
        centered_eight, group="posterior", kind="quantile", probs=[0.5]
    )

    xr.testing.assert_identical(shift_scalar, shift_list)
    xr.testing.assert_identical(khat_scalar, khat_list)


def test_loo_influential_octiles(centered_eight):
    shift, _ = loo_influence(centered_eight, kind="octiles")

    assert shift.shape == (8,)
    assert np.all(np.isfinite(shift.values))
    assert np.all(shift.values >= 0)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("kind", ["mean", "median", "sd", "var"])
def test_loo_influential_khat(centered_eight, kind):
    _, khat = loo_influence(centered_eight, kind=kind)

    assert np.all(np.isfinite(khat.values))
    assert np.all(khat.values >= -0.5) and np.all(khat.values <= 1.5)
    assert len(np.unique(khat.values.flatten())) > 1


def test_loo_influential_explicit_var_name(centered_eight):
    shift_explicit, khat_explicit = loo_influence(centered_eight, var_names="obs", kind="mean")
    shift_auto, khat_auto = loo_influence(centered_eight, kind="mean")

    assert_array_equal(shift_explicit["obs"].values, shift_auto["obs"].values)
    assert_array_equal(khat_explicit.values, khat_auto.values)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_loo_influential_multidimensional():
    rng = np.random.default_rng(42)

    multi_dim_data = azb.from_dict(
        {
            "posterior": {
                "mu": rng.normal(size=(2, 50)),
                "coef": rng.normal(size=(2, 50, 3, 4, 2)),
            },
            "posterior_predictive": {"y": rng.normal(size=(2, 50, 3, 4))},
            "log_likelihood": {"y": rng.normal(size=(2, 50, 3, 4))},
            "observed_data": {"y": rng.normal(size=(3, 4))},
        },
        dims={"y": ["d1", "d2"], "coef": ["d1", "d2", "coef_dim"]},
    )

    shift, _ = loo_influence(multi_dim_data, kind="mean")
    assert shift["y"].shape == (3, 4)
    assert np.all(np.isfinite(shift["y"].values))
    assert np.all(shift["y"].values >= 0)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_loo_influential_posterior_group(centered_eight):
    shift, _ = loo_influence(centered_eight, group="posterior", var_names="mu", kind="mean")

    assert shift["mu"].shape == (8,)
    assert np.all(np.isfinite(shift["mu"].values))
    assert np.all(shift["mu"].values >= 0)


@pytest.mark.parametrize("kind", ["sd", "var"])
def test_loo_influence_standardize_scale_invariant(kind, centered_eight):
    """Standardized loo_influence for std/var should be scale-invariant.

    For std: dividing shift by std makes the influence dimensionless —
    scaling data by b scales both numerator and denominator by b.
    For var: dividing shift by var makes the influence dimensionless —
    scaling data by b scales both numerator and denominator by b².
    """
    scale = 3.0
    result_orig, _ = loo_influence(centered_eight, kind=kind, standardize=True)

    idata_scaled = centered_eight.copy()
    for group in ("posterior", "observed_data"):
        if hasattr(idata_scaled, group):
            grp = getattr(idata_scaled, group)
            for var in grp.data_vars:
                grp[var] = grp[var] * scale

    result_scaled, _ = loo_influence(idata_scaled, kind=kind, standardize=True)

    xr.testing.assert_allclose(result_orig, result_scaled, atol=1e-5)
