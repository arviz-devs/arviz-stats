"""Tests for uniformity_test array interface."""

# pylint: disable=no-self-use, protected-access
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import beta, binom, expon, hypergeom, rankdata

from arviz_stats.base import array_stats


def _cauchy_combination(ps, truncate=True):
    ps = np.asarray(ps, dtype=float)
    cauchy_vals = np.tan((0.5 - ps) * np.pi)
    if truncate:
        cauchy_vals = np.where(ps < 0.5, cauchy_vals, 0.0)
    mean_val = np.mean(cauchy_vals)
    return 0.5 - np.arctan(mean_val) / np.pi


def _ar1_chain(rng, n_draws, phi=0.9):
    noise = rng.normal(size=n_draws)
    chain = np.empty(n_draws)
    chain[0] = noise[0]
    for t in range(1, n_draws):
        chain[t] = phi * chain[t - 1] + noise[t]
    return chain


class TestShapleyMean:
    """Tests for the closed-form Shapley contribution helper."""

    def test_empty_array(self):
        result = array_stats._shapley_mean(np.array([]))
        assert len(result) == 0

    def test_single_element(self):
        result = array_stats._shapley_mean(np.array([5.0]))
        assert_allclose(result, [0.0])
        assert len(result) == 1

    def test_two_elements(self):
        """Manual calculation for n=2.

        harmonic_number = 1 + 1/2 = 1.5
        For i=0: mean_others = 2/1 = 2
            shapley[0] = (1/2)*1 + ((1.5-1)/2)*(1-2) = 0.5 - 0.25 = 0.25
        For i=1: mean_others = 1/1 = 1
            shapley[1] = (1/2)*2 + ((1.5-1)/2)*(2-1) = 1 + 0.25 = 1.25
        """
        result = array_stats._shapley_mean(np.array([1.0, 2.0]))
        expected = np.array([0.25, 1.25])
        assert_allclose(result, expected, atol=1e-10)
        assert len(result) == 2

    def test_mixed_values(self):
        x = np.array([-0.2, 0.0, 2.0, 3.1, 4.2])
        result = array_stats._shapley_mean(x)
        assert len(result) == 5
        assert np.all(np.isfinite(result))

    def test_batched_values(self):
        x = np.array([[[1.0, 2.0], [3.0, 5.0]], [[-1.0, 1.0], [0.0, 0.0]]])
        expected = np.array([[[0.25, 1.25], [1.0, 3.0]], [[-1.0, 1.0], [0.0, 0.0]]])
        assert_allclose(array_stats._shapley_mean(x), expected)

    @pytest.mark.parametrize("shape", [(3, 0), (3, 1), (0, 1), (0, 2)])
    def test_batched_empty_and_singleton(self, shape):
        result = array_stats._shapley_mean(np.ones(shape))
        assert result.shape == shape
        assert_allclose(result, np.zeros(shape))


class TestCauchyCombination:
    """Tests for the Cauchy combination logic embedded in the test functions."""

    def test_non_truncated(self):
        ps = np.array([0.1, 0.2, 0.3])
        cauchy_vals = np.tan((0.5 - ps) * np.pi)
        expected = 0.5 - np.arctan(np.mean(cauchy_vals)) / np.pi
        result = _cauchy_combination(ps, truncate=False)
        assert_allclose(result, expected, atol=1e-10)
        assert 0 <= result <= 1

    def test_truncated(self):
        """Truncation zeroes terms with p >= 0.5 but keeps the denominator at n (Eq. 24)."""
        ps = np.array([0.1, 0.2, 0.3, 0.4, 0.7, 0.8])
        cauchy_vals = np.tan((0.5 - ps) * np.pi)
        idx = ps < 0.5
        truncated_mean = np.sum(cauchy_vals[idx]) / len(ps)
        expected_trunc = 0.5 - np.arctan(truncated_mean) / np.pi
        result = _cauchy_combination(ps, truncate=True)
        assert_allclose(result, expected_trunc, atol=1e-10)
        assert 0 <= result <= 1

    def test_truncated_no_values_below_half_returns_half(self):
        """All terms zeroed gives a statistic of 0, i.e. p = 0.5, not an error."""
        ps = np.array([0.5, 0.7, 0.8, 0.9])
        result = _cauchy_combination(ps, truncate=True)
        assert_allclose(result, 0.5, atol=1e-10)

    def test_compute_cauchy_transform(self):
        """tan((0.5 - x) * pi) at known points."""
        assert_allclose(np.tan((0.5 - 0.5) * np.pi), 0.0, atol=1e-10)
        assert_allclose(np.tan((0.5 - 0.25) * np.pi), 1.0, atol=1e-10)
        assert_allclose(np.tan((0.5 - 0.75) * np.pi), -1.0, atol=1e-10)


class TestUniformityTestPotC:
    def test_basic_values(self):
        """For sorted x = [0.1, 0.9], n=2:

        Beta(1,2).cdf(0.1) ≈ 0.19
        Beta(2,1).cdf(0.9) ≈ 0.99
        ps = 2*min(cdf, 1-cdf) = [0.38, 0.02] (both < 0.5 for truncation)
        """
        x = np.array([0.1, 0.9])
        p_value, shapley, shapley_unsorted = array_stats.uniformity_test(x, method="pot_c")

        x_sorted = np.sort(x)
        n = len(x)
        i_vals = np.arange(1, n + 1)
        probs = beta.cdf(x_sorted, i_vals, i_vals[::-1])
        ps = 2 * np.minimum(probs, 1 - probs)
        expected_p = _cauchy_combination(ps, truncate=True)

        assert_allclose(p_value, expected_p, atol=1e-10)
        assert 0 <= p_value <= 1
        assert len(shapley) == len(x)
        assert len(shapley_unsorted) == len(x)
        assert_allclose(shapley[np.argsort(x)], shapley_unsorted, atol=1e-10)

    def test_uniform_samples_high_pvalue(self):
        rng = np.random.default_rng(42)
        x = rng.uniform(size=200)
        p_value, shapley, _ = array_stats.uniformity_test(x, method="pot_c")
        assert p_value > 0.05, f"Uniform sample yielded p={p_value}, expected > 0.05"
        assert len(shapley) == len(x)

    def test_non_uniform_samples_low_pvalue(self):
        rng = np.random.default_rng(123)
        x = rng.beta(2, 5, size=200)
        p_value, *_ = array_stats.uniformity_test(x, method="pot_c")
        assert p_value < 0.05, f"Non-uniform sample yielded p={p_value}, expected < 0.05"

    def test_shapley_length_matches_input(self):
        rng = np.random.default_rng(42)
        x = rng.uniform(size=50)
        _, shapley, shapley_unsorted = array_stats.uniformity_test(x, method="pot_c")
        assert shapley.shape == (len(x),)
        assert shapley_unsorted.shape == (len(x),)

    def test_batched_2d(self):
        rng = np.random.default_rng(7)
        x = rng.uniform(size=(3, 100))
        p_value, shapley, shapley_unsorted = array_stats.uniformity_test(x, axis=-1, method="pot_c")
        assert p_value.shape == (3,)
        assert shapley.shape == (3, 100)
        assert shapley_unsorted.shape == (3, 100)


class TestUniformityTestPritC:
    def test_basic_values(self):
        """For x = [0.1, 0.9], n=2:

        sorted x = [0.1, 0.9]
        ranks = searchsorted(side='right') = [1, 2]
        Test binomial probabilities to ensure some ps < 0.5 for truncation.
        """
        x = np.array([0.1, 0.9])
        p_value, shapley, shapley_unsorted = array_stats.uniformity_test(x, method="prit_c")

        x_sorted = np.sort(x)
        len_x = len(x_sorted)
        ranks = np.searchsorted(x_sorted, x_sorted, side="right")
        mid_probs = binom.cdf(ranks, len_x, x_sorted) - 0.5 * binom.pmf(ranks, len_x, x_sorted)
        ps = 2 * np.minimum(mid_probs, 1 - mid_probs)
        expected_p = _cauchy_combination(ps, truncate=True)

        assert_allclose(p_value, expected_p, atol=1e-10)
        assert len(shapley) == len(x)
        assert len(shapley_unsorted) == len(x)
        assert_allclose(shapley[np.argsort(x)], shapley_unsorted, atol=1e-10)

    def test_uniform_samples_high_pvalue(self):
        rng = np.random.default_rng(42)
        x = rng.uniform(size=200)
        p_value, shapley, shapley_unsorted = array_stats.uniformity_test(x, method="prit_c")
        assert p_value > 0.05, f"Uniform sample yielded p={p_value}, expected > 0.05"
        assert len(shapley) == len(x)
        assert len(shapley_unsorted) == len(x)

    def test_non_uniform_samples_low_pvalue(self):
        rng = np.random.default_rng(123)
        x = rng.beta(2, 5, size=200)
        p_value, *_ = array_stats.uniformity_test(x, method="prit_c")
        assert p_value < 0.05, f"Non-uniform sample yielded p={p_value}, expected < 0.05"

    def test_batched_2d(self):
        rng = np.random.default_rng(7)
        x = rng.uniform(size=(3, 100))
        p_value, shapley, shapley_unsorted = array_stats.uniformity_test(
            x, axis=-1, method="prit_c"
        )
        assert p_value.shape == (3,)
        assert shapley.shape == (3, 100)
        assert shapley_unsorted.shape == (3, 100)


class TestUniformityTestPietC:
    def test_basic_values(self):
        """pe = expon.cdf(-log(x)), ps = 2*min(pe, 1-pe), then Cauchy combination."""
        x = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
        p_value, shapley, shapley_unsorted = array_stats.uniformity_test(x, method="piet_c")

        pe = expon.cdf(-np.log(x))
        ps = 2 * np.minimum(pe, 1 - pe)
        expected_p = _cauchy_combination(ps, truncate=False)

        assert_allclose(p_value, expected_p, atol=1e-10)
        assert len(shapley) == len(x)
        assert len(shapley_unsorted) == len(x)
        assert_allclose(shapley[np.argsort(x)], shapley_unsorted, atol=1e-10)

    def test_uniform_samples_high_pvalue(self):
        rng = np.random.default_rng(42)
        x = rng.uniform(size=200)
        p_value, shapley, shapley_unsorted = array_stats.uniformity_test(x, method="piet_c")
        assert p_value > 0.05, f"Uniform sample yielded p={p_value}, expected > 0.05"
        assert len(shapley) == len(x)
        assert len(shapley_unsorted) == len(x)

    def test_non_uniform_samples_low_pvalue(self):
        rng = np.random.default_rng(123)
        x = rng.beta(0.5, 0.5, size=500)
        p_value, *_ = array_stats.uniformity_test(x, method="piet_c")
        assert p_value < 0.05, f"Non-uniform sample yielded p={p_value}, expected < 0.05"

    def test_batched_2d(self):
        rng = np.random.default_rng(7)
        x = rng.uniform(size=(3, 100))
        p_value, shapley, shapley_unsorted = array_stats.uniformity_test(
            x, axis=-1, method="piet_c"
        )
        assert p_value.shape == (3,)
        assert shapley.shape == (3, 100)
        assert shapley_unsorted.shape == (3, 100)


class TestUniformityTestGeneral:
    def test_invalid_method_raises(self):
        x = np.array([0.1, 0.5, 0.9])
        with pytest.raises(ValueError, match="Requested method"):
            array_stats.uniformity_test(x, method="invalid")

    def test_default_method_is_pot_c(self):
        rng = np.random.default_rng(42)
        x = rng.uniform(size=50)
        p_default, sh_default, _ = array_stats.uniformity_test(x)
        p_pot, sh_pot, _ = array_stats.uniformity_test(x, method="pot_c")
        assert_allclose(p_default, p_pot)
        assert_allclose(sh_default, sh_pot)

    @pytest.mark.parametrize("method", ["pot_c", "prit_c", "piet_c"])
    def test_pvalue_in_unit_interval(self, method):
        rng = np.random.default_rng(0)
        x = rng.uniform(size=50)
        p_value, *_ = array_stats.uniformity_test(x, method=method)
        assert 0 <= p_value <= 1

    @pytest.mark.parametrize("method", ["pot_c", "prit_c", "piet_c"])
    def test_axis_none(self, method):
        """axis=None should flatten the input."""
        rng = np.random.default_rng(11)
        x = rng.uniform(size=(4, 50))
        p_value, shapley, shapley_unsorted = array_stats.uniformity_test(
            x, axis=None, method=method
        )
        assert np.ndim(p_value) == 0
        assert shapley.shape == (200,)
        assert shapley_unsorted.shape == (200,)

    @pytest.mark.parametrize("method", ["pot_c", "prit_c", "piet_c"])
    def test_3d_batched(self, method):
        """Works with higher-rank batch dimensions."""
        rng = np.random.default_rng(99)
        x = rng.uniform(size=(2, 3, 80))
        p_value, shapley, shapley_unsorted = array_stats.uniformity_test(x, axis=-1, method=method)
        assert p_value.shape == (2, 3)
        assert shapley.shape == (2, 3, 80)
        assert shapley_unsorted.shape == (2, 3, 80)

    @pytest.mark.parametrize(
        "method, grid",
        [("pot_c", (np.arange(300) + 0.5) / 300), ("prit_c", np.arange(1, 102) / 101)],
    )
    def test_all_pointwise_ps_above_half(self, method, grid):
        """Evenly spaced grids make every pointwise p-value >= 0.5.

        Truncation sets every Cauchy value to 0, so the p-value is 0.5
        and every Shapley value is 0.
        """
        p_value, shapley, _ = array_stats.uniformity_test(grid, method=method)
        assert_allclose(p_value, 0.5, atol=1e-10)
        assert_allclose(shapley, 0, atol=1e-10)

    @pytest.mark.parametrize("method", ["pot_c", "prit_c", "piet_c"])
    def test_shapley_values_sum_to_statistic(self, method):
        """Shapley values sum to the Cauchy statistic behind the p-value."""
        rng = np.random.default_rng(7)
        x = rng.uniform(size=50)
        p_value, shapley, _ = array_stats.uniformity_test(x, method=method)
        statistic = np.tan((0.5 - p_value) * np.pi)
        assert_allclose(np.sum(shapley), statistic, rtol=1e-8, atol=1e-10)

    @pytest.mark.parametrize("method", ["pot_c"])
    def test_batched_with_grid_column(self, method):
        """One all-ps-above-half row must not abort a batched call."""
        rng = np.random.default_rng(0)
        x = np.vstack([rng.uniform(size=(3, 300)), (np.arange(300) + 0.5) / 300])
        p_value, *_ = array_stats.uniformity_test(x, axis=-1, method=method)
        assert p_value.shape == (4,)
        assert_allclose(p_value[-1], 0.5, atol=1e-10)

    @pytest.mark.parametrize("method", ["pot_c", "prit_c"])
    def test_attained_size_under_null(self, method):
        """Guard against the denominator regression (see #409)."""
        rng = np.random.default_rng(42)
        x = rng.uniform(size=(10_000, 100))
        p_values, *_ = array_stats.uniformity_test(x, axis=-1, method=method)
        attained_size = np.mean(p_values < 0.05)
        assert 0.03 < attained_size < 0.08


class TestMchainUniformity:
    """Tests for the multi-chain uniformity test."""

    @pytest.mark.parametrize(
        "pop_size,successes,n_draws",
        [(4, 2, 1), (400, 43, 100), (400, 198, 100), (400, 356, 100), (4000, 1998, 1000)],
    )
    def test_hypergeom_pmf_row(self, pop_size, successes, n_draws):
        actual = array_stats._hypergeom_pmf_row(pop_size, successes, n_draws)
        expected = hypergeom.pmf(np.arange(n_draws + 1), pop_size, successes, n_draws)
        assert_allclose(actual, expected, rtol=1e-10, atol=1e-300)

    def test_basic_shape(self):
        rng = np.random.default_rng(42)
        ranks = rng.uniform(size=(4, 100))
        p_value, b_shapley_vals, w_shapley_vals = array_stats.mchain_uniformity_test(ranks)
        assert np.ndim(p_value) == 0
        assert b_shapley_vals.shape == (100, 4)
        assert w_shapley_vals.shape == (100,)
        assert 0 <= p_value <= 1

    def test_uniform_chains_high_pvalue(self):
        rng = np.random.default_rng(42)
        ranks = rng.uniform(size=(4, 50))
        p_value, *_ = array_stats.mchain_uniformity_test(ranks)
        assert p_value > 0.01, f"Uniform chains yielded p={p_value}, expected > 0.01"

    def test_different_chains_low_pvalue(self):
        rng = np.random.default_rng(123)
        n_chains, n_draws = 4, 200
        samples = np.empty((n_chains, n_draws))
        for i in range(n_chains):
            samples[i] = rng.beta(0.5 + i * 2, 5 - i, size=n_draws)
        ranks = rankdata(samples, method="average").reshape(n_chains, n_draws)
        ranks /= n_chains * n_draws + 1
        p_value, *_ = array_stats.mchain_uniformity_test(ranks)
        assert p_value < 0.05

    def test_geyer_taus_detects_autocorrelation(self):
        rng = np.random.default_rng(0)
        n_draws = 2000
        z = np.arange(1, n_draws + 1) / (n_draws + 1)
        tau_iid = array_stats._geyer_taus(rng.uniform(size=n_draws), z, max_lag=100)
        tau_ar = array_stats._geyer_taus(_ar1_chain(rng, n_draws), z, max_lag=100)
        assert np.median(tau_iid) < 1.5
        assert np.median(tau_ar) > 5

    def test_geyer_taus_lag_cap_and_constant_indicators(self):
        chain = np.array([0.0, 1.0, 0.0, 1.0])
        z = np.array([0.0, 0.5, 1.0])
        assert_allclose(array_stats._geyer_taus(chain, z, 2), [-0.5, -0.5, 1])
        assert_allclose(array_stats._geyer_taus(chain, z, 3), [0, 0, 1], atol=1e-14)

    def test_autocorrelation_correction(self, monkeypatch):
        """Autocorrelated but exchangeable chains must not be flagged as non-uniform."""
        rng = np.random.default_rng(3)
        n_chains, n_draws = 4, 1000
        samples = np.stack([_ar1_chain(rng, n_draws) for _ in range(n_chains)])
        ranks = rankdata(samples, method="average").reshape(n_chains, n_draws)
        ranks /= n_chains * n_draws + 1

        p_value, *_ = array_stats.mchain_uniformity_test(ranks)

        monkeypatch.setattr(
            array_stats, "_geyer_taus", staticmethod(lambda chain, z, max_lag: np.ones_like(z))
        )
        p_value_uncorrected, *_ = array_stats.mchain_uniformity_test(ranks)

        assert p_value_uncorrected < 0.01
        assert p_value > p_value_uncorrected

    def test_batched_3d(self):
        rng = np.random.default_rng(7)
        ranks = rng.uniform(size=(3, 4, 100))
        p_value, b_shapley_vals, w_shapley_vals = array_stats.mchain_uniformity_test(ranks)
        assert p_value.shape == (3,)
        assert b_shapley_vals.shape == (3, 100, 4)
        assert w_shapley_vals.shape == (3, 100)
