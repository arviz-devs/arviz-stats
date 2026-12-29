"""Test posterior predictive check diagnostics."""

# pylint: disable=redefined-outer-name
import numpy as np
import pytest
from scipy.stats import norm

from .helpers import importorskip

azb = importorskip("arviz_base")
xr = importorskip("xarray")

from arviz_stats.ppc import get_ppc_pit, text_loo_pit, text_ppc_pit


def _ppc_data(offset=0.0):
    """Build synthetic posterior predictive and observed data."""
    rng = np.random.default_rng(371)
    predictive = {
        "y": rng.normal(size=(2, 500, 100)),
        "z": rng.normal(size=(2, 500, 100)),
    }
    observed = {"y": rng.normal(size=100) + offset, "z": rng.normal(size=100) + offset}
    posterior = rng.normal(0, 1, size=(2, 500, 100))
    log_likelihood = norm(posterior, 1).logpdf(observed["y"])

    var_names = ["y", "z"]
    return azb.from_dict(
        {
            "posterior": {var: posterior for var in var_names},
            "posterior_predictive": {var: predictive[var] for var in var_names},
            "prior_predictive": {var: predictive[var] for var in var_names},
            "log_likelihood": {var: log_likelihood for var in var_names},
            "observed_data": {var: observed[var] for var in var_names},
        },
        dims={var: ["obs"] for var in var_names},
        coords={"obs": np.arange(100)},
    )


@pytest.fixture
def calibrated_ppc():
    return _ppc_data()


@pytest.fixture
def miscalibrated_ppc():
    return _ppc_data(offset=10.0)


def test_text_ppc_pit_calibrated(calibrated_ppc, capsys):
    diagnostics = text_ppc_pit(calibrated_ppc, return_diagnostics=True)
    output = capsys.readouterr().out

    assert "p-value: 0.1196" in output
    assert "alpha: 0.01" in output
    assert "0 of 100 observations flagged" in output
    assert "No deviation from uniformity detected" in output

    assert diagnostics["y"]["has_errors"] is False
    assert diagnostics["z"]["has_errors"] is False
    assert np.isclose(diagnostics["y"]["p_value"], 0.1196, atol=1e-4)
    assert np.isclose(diagnostics["y"]["alpha"], 0.01, atol=1e-2)
    assert diagnostics["y"]["n_obs"] == 100


def test_text_ppc_pit_miscalibrated(miscalibrated_ppc, capsys):
    diagnostics = text_ppc_pit(miscalibrated_ppc, return_diagnostics=True)
    output = capsys.readouterr().out

    assert "p-value: 0" in output
    assert "alpha: 0.01" in output
    assert "97 of 100 observations flagged" in output
    assert "Deviation from uniformity detected" in output

    assert diagnostics["y"]["has_errors"] is True
    assert diagnostics["z"]["has_errors"] is True
    assert np.isclose(diagnostics["y"]["p_value"], 0, atol=1e-4)
    assert np.isclose(diagnostics["y"]["alpha"], 0.01, atol=1e-2)
    assert diagnostics["y"]["n_obs"] == 100


def test_text_ppc_pit_stacked_sample_dim(calibrated_ppc):
    # e.g. the output of arviz_base.extract or arviz_stats.weight_predictions
    stacked = calibrated_ppc.copy()
    stacked["posterior_predictive"] = azb.extract(
        calibrated_ppc, group="posterior_predictive", keep_dataset=True
    )
    diagnostics = text_ppc_pit(
        stacked, sample_dims=["sample"], show_diagnostics=False, return_diagnostics=True
    )
    assert np.isclose(diagnostics["y"]["p_value"], 0.1196, atol=1e-4)


def test_text_loo_pit_calibrated(calibrated_ppc, capsys):
    diagnostics = text_loo_pit(calibrated_ppc, return_diagnostics=True)
    output = capsys.readouterr().out

    assert "p-value: 0" in output
    assert "alpha: 0.01" in output
    assert "0 of 100 observations flagged" in output
    assert "No deviation from uniformity detected" in output

    assert diagnostics["y"]["has_errors"] is False
    assert np.isclose(diagnostics["y"]["p_value"], 0.02768, atol=1e-4)
    assert np.isclose(diagnostics["y"]["alpha"], 0.01, atol=1e-2)
    assert diagnostics["y"]["n_obs"] == 100


@pytest.mark.parametrize(
    "labels, expected",
    [
        (np.arange(100), "60"),
        (np.array([f"s{i:02d}" for i in range(100)], dtype=object), "s60"),
        (
            np.arange("2020-01-01", "2020-04-10", dtype="datetime64[D]").astype("datetime64[ns]"),
            "2020-03-01 00:00:00",
        ),
    ],
    ids=["int", "object", "datetime"],
)
def test_text_loo_pit_subset(calibrated_ppc, capsys, labels, expected):
    calibrated_ppc["observed_data"]["y"].values[60:70] += 10
    ppc = calibrated_ppc.map_over_datasets(
        lambda ds: ds.assign_coords(obs=labels) if "obs" in ds.dims else ds
    )
    diagnostics = text_loo_pit(
        ppc,
        var_names="^y",
        filter_vars="regex",
        coords={"obs": slice(labels[50], labels[99])},
        max_points=None,
        return_diagnostics=True,
    )
    output = capsys.readouterr().out

    assert list(diagnostics) == ["y"]
    assert diagnostics["y"]["n_obs"] == 50
    top_points = diagnostics["y"]["top_points"]
    assert top_points
    assert all(point["coords"]["obs"] in labels[60:70] for point in top_points)
    assert f"\n  {expected} 100.0%" in output


def test_get_ppc_pit_circular_invariant_to_rotation():
    rng = np.random.default_rng(3)
    y_pred = rng.vonmises(np.pi, 4.0, size=(2, 200, 30))
    y = rng.vonmises(np.pi, 4.0, size=30)

    def wrap(x):
        return (x + np.pi) % (2 * np.pi) - np.pi

    def circular_pit(shift):
        predictive = xr.Dataset({"y": (("chain", "draw", "obs"), wrap(y_pred + shift))})
        observed = xr.Dataset({"y": ("obs", wrap(y + shift))})
        pit = get_ppc_pit(predictive, observed, ["chain", "draw"], "prit_c", circ_var_names="y")
        return pit["ecdf_pit"]["y"].values

    np.testing.assert_allclose(circular_pit(0.0), circular_pit(np.pi))


@pytest.mark.parametrize("text_pit", [text_ppc_pit, text_loo_pit])
def test_text_pit_circular_invariant_to_rotation(text_pit):
    rng = np.random.default_rng(3)
    kappa = 4.0
    mu = rng.vonmises(np.pi, 50, size=(2, 200, 1))
    y_pred = rng.vonmises(mu, kappa, size=(2, 200, 30))
    y = rng.vonmises(np.pi, kappa, size=30)

    def wrap(x):
        return (x + np.pi) % (2 * np.pi) - np.pi

    def p_value(shift):
        dt = azb.from_dict(
            {
                "posterior": {"mu": mu[..., 0]},
                "posterior_predictive": {"y": wrap(y_pred + shift)},
                "log_likelihood": {"y": kappa * np.cos(y - mu)},
                "observed_data": {"y": wrap(y + shift)},
            },
            dims={"y": ["obs"]},
        )
        diagnostics = text_pit(
            dt, circ_var_names="y", show_diagnostics=False, return_diagnostics=True
        )
        return diagnostics["y"]["p_value"]

    np.testing.assert_allclose(p_value(0.0), p_value(np.pi))
