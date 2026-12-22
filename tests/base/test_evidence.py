"""Test bridge sampling on arrays."""

import numpy as np
import pytest
from scipy import signal, stats

from arviz_stats.base import array_stats
from arviz_stats.base.evidence import solve_bridge


def test_bridge_fixed_point():
    logml, _, numerator, denominator = solve_bridge(
        np.log([5, 20]), np.log([5, 2]), n_eff=1, max_iters=100
    )

    np.testing.assert_allclose(np.exp(logml), 5)
    np.testing.assert_allclose(numerator, [4 / 3, 2 / 3])
    np.testing.assert_allclose(denominator, [4 / 3, 2 / 3])


@pytest.mark.parametrize("method", ["normal", "warp3"])
def test_normal_location(method):
    x = np.random.default_rng(18).normal(1, np.sqrt(0.5), (4, 2000, 1))

    def joint(points):
        mu = points[:, 0]
        return stats.norm.logpdf(mu) + stats.norm.logpdf(2, mu)

    logml, mcse, _, n_eff = array_stats.bridge_sampler(x, joint, method=method, random_state=1)

    expected = stats.norm.logpdf(2, scale=np.sqrt(2))
    np.testing.assert_allclose(logml, expected, atol=0.002)
    np.testing.assert_allclose(n_eff, 4000, rtol=0.1)
    assert mcse[0] < 0.3


def test_correlated_target_and_single_chain():
    target = stats.multivariate_normal([3, -1], [[1, 1.8], [1.8, 4]])
    x = target.rvs((4, 1000), random_state=5)

    logml, *_ = array_stats.bridge_sampler(x, target.logpdf, random_state=1)
    np.testing.assert_allclose(logml, 0, atol=0.01)

    matrix, *_ = array_stats.bridge_sampler(x[0], target.logpdf, chain_axis=None, random_state=1)
    expected, *_ = array_stats.bridge_sampler(x[:1], target.logpdf, random_state=1)
    np.testing.assert_array_equal(matrix, expected)

    with pytest.raises(ValueError, match="chain_axis=None"):
        array_stats.bridge_sampler(x[0], target.logpdf)


def test_warp3_on_skewed_target():
    x = stats.loggamma.rvs(0.7, size=(4, 1000, 3), random_state=2)

    def joint(points):
        return stats.loggamma.logpdf(points, 0.7).sum(axis=1)

    logml, mcse, *_ = array_stats.bridge_sampler(x, joint, random_state=1)
    warp, warp_mcse, *_ = array_stats.bridge_sampler(x, joint, method="warp3", random_state=1)

    np.testing.assert_allclose([logml, warp], 0, atol=0.05)
    assert warp_mcse[0] < 0.8 * mcse[0]


def test_density_modifies_its_input():
    x = stats.loggamma.rvs(0.7, size=(1, 1000, 2), random_state=2)
    original = x.copy()

    def joint(points):
        return stats.loggamma.logpdf(points, 0.7).sum(axis=1)

    def joint_in_place(points):
        log_prob = joint(points)
        np.exp(points, out=points)
        return log_prob

    expected, *_ = array_stats.bridge_sampler(x, joint, method="warp3", random_state=1)
    logml, *_ = array_stats.bridge_sampler(x, joint_in_place, method="warp3", random_state=1)

    np.testing.assert_array_equal(logml, expected)
    np.testing.assert_array_equal(x, original)


def test_mcse_matches_spread_of_independent_fits():
    rng = np.random.default_rng(3)
    logml = np.empty((300, 1))
    mcse = np.empty((300, 1))

    for i in range(300):
        x = stats.loggamma.rvs(0.7, size=(4, 500, 2), random_state=rng)
        logml[i], mcse[i], *_ = array_stats.bridge_sampler(
            x, lambda v: stats.loggamma.logpdf(v, 0.7).sum(axis=1), random_state=rng
        )

    np.testing.assert_allclose(logml.std(), mcse.mean(), rtol=0.15)


def test_autocorrelated_draws():
    noise = np.random.default_rng(6).normal(size=(4, 400, 2))
    x = signal.lfilter([np.sqrt(0.51)], [1, -0.7], noise, axis=1)

    logml, mcse, *_ = array_stats.bridge_sampler(
        x, lambda v: stats.t.logpdf(v, 5).sum(axis=1), random_state=1
    )

    np.testing.assert_allclose(logml, -0.0209516686, rtol=1e-6)
    np.testing.assert_allclose(mcse, 0.0133379033, rtol=1e-6)


def test_batching_and_log_density_shift():
    x = np.random.default_rng(4).standard_t(7, (3, 1001, 2))
    sizes = []

    def joint(points):
        sizes.append(len(points))
        return stats.t.logpdf(points, 7).sum(axis=1)

    options = {"repetitions": 3, "random_state": 42}
    logml, mcse, iterations, _ = array_stats.bridge_sampler(x, joint, **options)

    sizes.clear()
    shifted, shifted_mcse, *_ = array_stats.bridge_sampler(
        x.transpose(2, 0, 1),
        lambda v: joint(v) - 1e8,
        chain_axis=1,
        draw_axis=2,
        batch_size=64,
        **options,
    )

    assert max(sizes) == 64
    np.testing.assert_allclose(shifted + 1e8, logml, atol=1e-6)
    np.testing.assert_allclose(shifted_mcse, mcse, atol=1e-8)
    assert logml.shape == mcse.shape == iterations.shape == (3,)
    assert logml.std() > 0


def test_nonconvergence_is_reported():
    x = np.random.default_rng(28).standard_t(6, (4, 300, 1))

    with pytest.warns(UserWarning, match="converge"):
        logml, mcse, iterations, _ = array_stats.bridge_sampler(
            x, lambda v: stats.t.logpdf(v[:, 0], 6), random_state=7, max_iters=1
        )

    np.testing.assert_array_equal(logml, np.nan)
    np.testing.assert_array_equal(mcse, np.nan)
    np.testing.assert_array_equal(iterations, 1)


def test_large_mcse_is_reported():
    x = np.random.default_rng(1).normal(size=(4, 50, 60))

    with pytest.warns(UserWarning, match="MCSE"):
        logml, mcse, *_ = array_stats.bridge_sampler(
            x, lambda v: stats.norm.logpdf(v).sum(axis=1), random_state=1
        )

    assert np.isfinite(logml[0]) and mcse[0] >= 0.3


def test_invalid_density_or_singular_fit():
    x = np.random.default_rng(1).normal(size=(4, 100, 2))

    with pytest.raises(ValueError, match="one .* per"):
        array_stats.bridge_sampler(x, stats.norm.logpdf)
    with pytest.raises(ValueError, match="finite"):
        array_stats.bridge_sampler(x, lambda v: np.full(len(v), np.nan))
    with pytest.raises(ValueError, match="all posterior draws"):
        array_stats.bridge_sampler(x, lambda v: np.where(v[:, 0] > 0, 0.0, -np.inf))
    with pytest.raises(ValueError, match="free parameters"):
        array_stats.bridge_sampler(np.dstack((x, x[:, :, 0] * 2)), stats.norm.logpdf)


def test_sum_to_zero_draws_are_singular():
    x = np.random.default_rng(2).normal(size=(4, 1000, 8))
    x -= x.mean(axis=-1, keepdims=True)

    with pytest.raises(ValueError, match="free parameters"):
        array_stats.bridge_sampler(x, lambda v: stats.norm.logpdf(v).sum(axis=1))
