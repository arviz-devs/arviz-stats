"""Test metrics."""

# pylint: disable=redefined-outer-name
import numpy as np
import pytest
from numpy.testing import assert_almost_equal, assert_array_almost_equal

from .helpers import importorskip

azb = importorskip("arviz_base")

from arviz_stats.base import array_stats
from arviz_stats.metrics import bayesian_r2, kl_divergence, metrics, residual_r2, wasserstein


def test_residual_r2_summary(datatree_regression):
    result = residual_r2(
        datatree_regression, pred_mean="mu", obs_name="y", summary=True, ci_kind="hdi"
    )
    assert isinstance(result, tuple)
    assert hasattr(result, "_fields")
    assert "mean" in result._fields
    assert "hdi_lb" in result._fields
    assert "hdi_ub" in result._fields


def test_residual_r2_array(datatree_regression):
    mu_pred = azb.extract(datatree_regression, group="posterior")["mu"].values.T
    result = residual_r2(datatree_regression, pred_mean="mu", obs_name="y", summary=False)
    assert isinstance(result, np.ndarray)
    assert result.shape == (mu_pred.shape[0],)


def test_residual_r2_circular_summary(datatree_regression):
    result = residual_r2(
        datatree_regression,
        pred_mean="mu",
        obs_name="y",
        summary=True,
        circular=True,
        ci_kind="hdi",
    )
    assert isinstance(result, tuple)
    assert hasattr(result, "_fields")
    assert "mean" in result._fields
    assert "hdi_lb" in result._fields
    assert "hdi_ub" in result._fields


def test_residual_r2_circular_array(datatree_regression):
    mu_pred = azb.extract(datatree_regression, group="posterior")["mu"].values.T
    result = residual_r2(
        datatree_regression, pred_mean="mu", obs_name="y", summary=False, circular=True
    )
    assert isinstance(result, np.ndarray)
    assert result.shape == (mu_pred.shape[0],)


@pytest.mark.parametrize("point_estimate", ["mean", "median", "mode"])
def test_residual_r2_point_estimate(datatree_regression, point_estimate):
    result = residual_r2(
        datatree_regression,
        pred_mean="mu",
        obs_name="y",
        summary=True,
        point_estimate=point_estimate,
    )
    assert point_estimate in result._fields


@pytest.mark.parametrize("ci_kind", ["hdi", "eti"])
def test_residual_r2_ci_kind(datatree_regression, ci_kind):
    result = residual_r2(
        datatree_regression, pred_mean="mu", obs_name="y", summary=True, ci_kind=ci_kind
    )
    assert f"{ci_kind}_lb" in result._fields
    assert f"{ci_kind}_ub" in result._fields


@pytest.mark.parametrize("ci_prob", [0.9, 0.95])
def test_residual_r2_ci_prob(datatree_regression, ci_prob):
    result = residual_r2(
        datatree_regression, pred_mean="mu", obs_name="y", summary=True, ci_prob=ci_prob
    )
    assert hasattr(result, "_fields")


def test_residual_r2_no_rounding(datatree_regression):
    result = residual_r2(
        datatree_regression, pred_mean="mu", obs_name="y", summary=True, round_to="None"
    )
    assert isinstance(result.mean, float)


def test_residual_r2_2d_observations():
    rng = np.random.default_rng(42)
    mu = rng.normal(size=(4, 50, 5, 6))
    y = rng.normal(size=(5, 6))
    dt_2d = azb.from_dict(
        {"posterior": {"mu": mu}, "observed_data": {"y": y.T}},
        dims={"mu": ["a", "b"], "y": ["b", "a"]},
    )
    dt_1d = azb.from_dict(
        {"posterior": {"mu": mu.reshape(4, 50, 30)}, "observed_data": {"y": y.ravel()}},
        dims={"mu": ["obs"], "y": ["obs"]},
    )
    result = residual_r2(dt_2d, pred_mean="mu", obs_name="y", summary=False)
    expected = residual_r2(dt_1d, pred_mean="mu", obs_name="y", summary=False)
    assert_array_almost_equal(result, expected)


def test_residual_r2_mismatched_dims():
    rng = np.random.default_rng(42)
    dt = azb.from_dict(
        {
            "posterior": {"mu": rng.normal(size=(4, 50, 10))},
            "observed_data": {"y": rng.normal(size=10)},
        }
    )
    with pytest.raises(ValueError, match="must match"):
        residual_r2(dt, pred_mean="mu", obs_name="y")


def test_residual_r2_invalid_shapes():
    y_true = np.array([3, -0.5, 2, 7])
    y_pred = np.array([[2.5, 0.0, 2]])
    with pytest.raises(ValueError):
        array_stats.residual_r2(y_true, y_pred)


def test_bayesian_r2_binary_scale_none():
    rng = np.random.default_rng(0)
    mu_pred = rng.uniform(0.1, 0.9, size=(200, 40))
    r2 = array_stats.bayesian_r2(mu_pred, None)
    assert np.all((r2 >= 0) & (r2 <= 1))


def test_bayesian_r2_continuous_scale_none_errors():
    rng = np.random.default_rng(0)
    mu_pred = rng.normal(0.0, 0.05, size=(200, 40))
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        array_stats.bayesian_r2(mu_pred, None)


def test_bayesian_r2_summary(datatree_regression):
    result = bayesian_r2(datatree_regression, pred_mean="mu", scale="sigma")
    assert isinstance(result, tuple)
    assert hasattr(result, "_fields")
    assert "mean" in result._fields
    assert "eti_lb" in result._fields
    assert "eti_ub" in result._fields


def test_bayesian_r2_array(datatree_regression):
    mu_pred = azb.extract(datatree_regression, group="posterior")["mu"].values.T
    result = bayesian_r2(datatree_regression, pred_mean="mu", scale="sigma", summary=False)
    assert isinstance(result, np.ndarray)
    assert result.shape == (mu_pred.shape[0],)


@pytest.fixture(scope="module")
def datatree_regression_circular(datatree_regression):
    dt = datatree_regression.copy(deep=True)
    dt.posterior["circ_var"] = 1 - np.exp(-(dt.posterior["sigma"] ** 2) / 2)
    return dt


def test_bayesian_r2_circular_values():
    rng = np.random.default_rng(0)
    mu_pred = rng.uniform(-np.pi, np.pi, size=(100, 30))
    circ_var = rng.uniform(0.1, 0.9, size=100)
    r2 = array_stats.bayesian_r2(mu_pred, circ_var, scale_kind="var", circular=True)
    rho_mu = np.abs(np.exp(1j * mu_pred).mean(axis=1))
    expected = 1 - circ_var / (1 - rho_mu * (1 - circ_var))
    assert_array_almost_equal(r2, expected)
    r2_null = array_stats.bayesian_r2(
        np.ones_like(mu_pred), circ_var, scale_kind="var", circular=True
    )
    assert_array_almost_equal(r2_null, 0)


def test_residual_r2_circular_bias():
    rng = np.random.default_rng(0)
    y_obs = rng.vonmises(0, 1, size=50)
    r2 = array_stats.residual_r2(y_obs, (y_obs + 0.5)[None, :], circular=True)
    y_mean = np.angle(np.exp(1j * y_obs).mean())
    expected = 1 - 50 * (1 - np.cos(0.5)) / np.sum(1 - np.cos(y_obs - y_mean))
    assert_array_almost_equal(r2, [expected])
    assert r2 < 1


def test_bayesian_r2_circular_summary(datatree_regression_circular):
    result = bayesian_r2(
        datatree_regression_circular,
        pred_mean="mu",
        scale="circ_var",
        scale_kind="var",
        summary=True,
        circular=True,
        ci_kind="eti",
    )
    assert isinstance(result, tuple)
    assert hasattr(result, "_fields")
    assert "mean" in result._fields
    assert "eti_lb" in result._fields
    assert "eti_ub" in result._fields


def test_bayesian_r2_circular_array(datatree_regression_circular):
    mu_pred = azb.extract(datatree_regression_circular, group="posterior")["mu"].values.T
    result = bayesian_r2(
        datatree_regression_circular,
        pred_mean="mu",
        scale="circ_var",
        scale_kind="var",
        summary=False,
        circular=True,
    )
    assert isinstance(result, np.ndarray)
    assert result.shape == (mu_pred.shape[0],)


@pytest.mark.parametrize("point_estimate", ["mean", "median", "mode"])
def test_bayesian_r2_point_estimate(datatree_regression, point_estimate):
    result = bayesian_r2(
        datatree_regression,
        pred_mean="mu",
        scale="sigma",
        summary=True,
        point_estimate=point_estimate,
    )
    assert point_estimate in result._fields


def test_bayesian_r2_scale_var(datatree_regression):
    result = bayesian_r2(datatree_regression, pred_mean="mu", scale="sigma")
    datatree_regression.posterior["var"] = datatree_regression.posterior["sigma"] ** 2
    result_var = bayesian_r2(datatree_regression, pred_mean="mu", scale="var", scale_kind="var")
    assert_almost_equal(result.mean, result_var.mean)
    assert_almost_equal(result.eti_lb, result_var.eti_lb)
    assert_almost_equal(result.eti_ub, result_var.eti_ub)


@pytest.mark.parametrize("ci_kind", ["hdi", "eti"])
def test_bayesian_r2_ci_kind(datatree_regression, ci_kind):
    result = bayesian_r2(
        datatree_regression, pred_mean="mu", scale="sigma", summary=True, ci_kind=ci_kind
    )
    assert f"{ci_kind}_lb" in result._fields
    assert f"{ci_kind}_ub" in result._fields


@pytest.mark.parametrize("ci_prob", [0.9, 0.95])
def test_bayesian_r2_ci_prob(datatree_regression, ci_prob):
    result = bayesian_r2(
        datatree_regression, pred_mean="mu", scale="sigma", summary=True, ci_prob=ci_prob
    )
    assert hasattr(result, "_fields")


def test_bayesian_r2_2d_observations():
    rng = np.random.default_rng(42)
    mu = rng.normal(size=(4, 50, 5, 6))
    sigma = rng.uniform(0.5, 1.5, size=(4, 50))
    dt_2d = azb.from_dict({"posterior": {"mu": mu, "sigma": sigma}})
    dt_1d = azb.from_dict({"posterior": {"mu": mu.reshape(4, 50, 30), "sigma": sigma}})
    result = bayesian_r2(dt_2d, pred_mean="mu", scale="sigma", summary=False)
    expected = bayesian_r2(dt_1d, pred_mean="mu", scale="sigma", summary=False)
    assert_array_almost_equal(result, expected)


@pytest.mark.parametrize(
    "kind, round_to, expected_mean, expected_se",
    [
        ("mae", 2, 2.64, 0.39),
        ("mse", "2g", 11.0, 2.7),
        ("rmse", "None", 3.3379, 0.4037),
    ],
)
def test_metrics(datatree, kind, round_to, expected_mean, expected_se):
    result = metrics(datatree, kind=kind, round_to=round_to)
    assert_almost_equal(result.mean, expected_mean, decimal=4)
    assert_almost_equal(result.se, expected_se, decimal=4)


@pytest.mark.parametrize(
    "kind, round_to, expected_mean, expected_se",
    [
        ("acc", 2, 0.43, 0.19),
        ("acc_balanced", "2g", 0.46, 0.17),
    ],
)
def test_metrics_acc(datatree_binary, kind, round_to, expected_mean, expected_se):
    result = metrics(datatree_binary, kind=kind, round_to=round_to)
    assert_almost_equal(result.mean, expected_mean, decimal=4)
    assert_almost_equal(result.se, expected_se, decimal=4)


@pytest.mark.parametrize("kind", ["mae", "mse", "rmse"])
def test_metrics_2d_observations(kind):
    rng = np.random.default_rng(0)
    y = rng.normal(size=(4, 5))
    y_pred = y + rng.normal(scale=0.5, size=(2, 50, 4, 5))
    dt_2d = azb.from_dict({"posterior_predictive": {"y": y_pred}, "observed_data": {"y": y}})
    dt_2d["observed_data"] = dt_2d["observed_data"].to_dataset().transpose()
    dt_1d = azb.from_dict(
        {
            "posterior_predictive": {"y": y_pred.reshape(2, 50, 20)},
            "observed_data": {"y": y.ravel()},
        }
    )
    result = metrics(dt_2d, kind=kind, round_to="None")
    expected = metrics(dt_1d, kind=kind, round_to="None")
    assert_almost_equal(result.mean, expected.mean)
    assert_almost_equal(result.se, expected.se)


def test_metrics_invalid_kind(datatree):
    with pytest.raises(ValueError, match="kind must be one of"):
        metrics(datatree, kind="invalid_kind")


def test_metrics_no_rounding(datatree):
    result = metrics(datatree, kind="rmse", round_to="None")
    assert isinstance(result.mean, float)
    assert isinstance(result.se, float)


@pytest.mark.parametrize("joint", [True, False])
def test_wasserstein(fake_dt, joint):
    result = wasserstein(fake_dt, fake_dt, num_samples=100, joint=joint)
    assert_array_almost_equal(result, 0.0, decimal=5)


def test_wasserstein_var_names(fake_dt):
    result = wasserstein(fake_dt, fake_dt, var_names="a", num_samples=100)
    assert_array_almost_equal(result, 0.0, decimal=5)


def test_wasserstein_no_rounding(fake_dt):
    result = wasserstein(fake_dt, fake_dt, num_samples=100, round_to="None")
    assert isinstance(result, float)


def test_wasserstein_custom_seed(fake_dt):
    result1 = wasserstein(fake_dt, fake_dt, num_samples=100, random_seed=42)
    result2 = wasserstein(fake_dt, fake_dt, num_samples=100, random_seed=42)
    assert_almost_equal(result1, result2)


def test_wasserstein_not_shared_vars(fake_dt):
    with pytest.raises(ValueError, match="No shared variable names found"):
        wasserstein(fake_dt.posterior["a"], fake_dt.posterior["b"], num_samples=100)


def test_kl_divergence(fake_dt):
    result = kl_divergence(fake_dt, fake_dt)
    assert_array_almost_equal(result, 0.0, decimal=5)


def test_kl_divergence_var_names(fake_dt):
    result = kl_divergence(fake_dt, fake_dt, var_names="a")
    assert_array_almost_equal(result, 0.0, decimal=5)


def test_kl_divergence_no_rounding(fake_dt):
    result = kl_divergence(fake_dt, fake_dt, round_to="None")
    assert isinstance(result, float)


def test_kl_divergence_custom_seed(fake_dt):
    result1 = kl_divergence(fake_dt, fake_dt, random_seed=42)
    result2 = kl_divergence(fake_dt, fake_dt, random_seed=42)
    assert_almost_equal(result1, result2)


def test_kl_divergence_not_shared_vars(fake_dt):
    with pytest.raises(ValueError, match="No shared variable names found"):
        kl_divergence(fake_dt.posterior["a"], fake_dt.posterior["b"])


@pytest.mark.parametrize("func", [wasserstein, kl_divergence])
@pytest.mark.parametrize("sample_dim", ["draw", "sample"])
def test_distance_single_sample_dim(centered_eight, non_centered_eight, func, sample_dim):
    post1 = centered_eight.posterior.to_dataset()
    post2 = non_centered_eight.posterior.to_dataset()
    if sample_dim == "draw":
        post1, post2 = post1.isel(chain=[0]), post2.isel(chain=[0])
        single1, single2 = post1.isel(chain=0, drop=True), post2.isel(chain=0, drop=True)
    else:
        single1, single2 = (
            post.stack(sample=("chain", "draw")).reset_index("sample", drop=True)
            for post in (post1, post2)
        )
    kwargs = {"num_samples": 100, "random_seed": 0, "round_to": "None"}
    expected = func(post1, post2, **kwargs)
    result = func(single1, single2, sample_dims=sample_dim, **kwargs)
    assert_almost_equal(result, expected)


@pytest.mark.parametrize(
    ("func", "kwargs"),
    [(bayesian_r2, {"scale": "sigma"}), (residual_r2, {"obs_name": "y"})],
)
def test_r2_sample_dims(datatree_regression, func, kwargs):
    one_chain = datatree_regression.isel(chain=[0], missing_dims="ignore")
    expected = func(one_chain, "mu", summary=False, **kwargs)
    single_dim = datatree_regression.isel(chain=0, drop=True, missing_dims="ignore")
    result = func(single_dim, "mu", summary=False, sample_dims="draw", **kwargs)
    assert_array_almost_equal(result, expected)


def test_kl_divergence_repeated_draws():
    rng = np.random.default_rng(0)
    draws = np.repeat(rng.normal(size=(4, 250)), 2, axis=1)
    repeated = azb.from_dict({"posterior": {"mu": draws}})
    reference = azb.from_dict({"posterior": {"mu": rng.normal(size=(4, 500))}})
    assert kl_divergence(repeated, reference) < 0.1
