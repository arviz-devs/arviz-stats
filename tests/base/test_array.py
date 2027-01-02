"""Tests for array interface base functions."""

# pylint: disable=redefined-outer-name, no-self-use, protected-access, too-many-lines
import pytest

from arviz_stats.base.array import (
    BaseArray,
    process_ary_axes,
    process_chain_none,
)

from ..helpers import importorskip

np = importorskip("numpy")
azb = importorskip("arviz_base")
einstats = importorskip("xarray_einstats")
xr = importorskip("xarray")

from numpy.testing import assert_allclose, assert_array_equal

from arviz_stats import (
    loo,
    loo_approximate_posterior,
    loo_influence,
    loo_pit,
    loo_resample,
    loo_score,
)
from arviz_stats.loo.loo_helper import _get_r_eff, _prepare_loo_inputs
from arviz_stats.utils import get_log_likelihood_dataset


@pytest.fixture
def array_stats():
    return BaseArray()


class TestHelperFunctions:
    def test_process_chain_none_with_none(self):
        ary = np.empty((100, 50))
        ary_out, chain_axis, draw_axis = process_chain_none(ary, None, -1)
        assert ary_out.shape == (1, 100, 50)
        assert chain_axis == 0
        assert draw_axis == -1

    def test_process_chain_none_without_none(self):
        ary = np.empty((4, 100, 50))
        ary_out, chain_axis, draw_axis = process_chain_none(ary, 0, 1)
        assert ary_out.shape == ary.shape
        assert chain_axis == 0
        assert draw_axis == 1

    def test_process_chain_none_negative_draw_axis(self):
        ary = np.empty((100, 50))
        ary_out, chain_axis, draw_axis = process_chain_none(ary, None, -2)
        assert ary_out.shape == (1, 100, 50)
        assert chain_axis == 0
        assert draw_axis == -2

    def test_process_chain_none_draw_axis_zero(self):
        ary = np.empty((100, 50))
        ary_out, chain_axis, draw_axis = process_chain_none(ary, None, 0)
        assert ary_out.shape == (1, 100, 50)
        assert chain_axis == 0
        assert draw_axis == 1

    @pytest.mark.parametrize("axis", [0, 1, -1, -2])
    def test_process_ary_axes_single_axis(self, axis):
        ary = np.empty((10, 20, 30))
        ary_out, axes = process_ary_axes(ary, axis)
        assert ary_out.ndim == ary.ndim
        assert len(axes) == 1
        assert axes[-1] == -1
        assert ary.shape[axis] == ary_out.shape[-1]

    def test_process_ary_axes_multiple_axes(self):
        ary = np.empty((10, 20, 30, 40))
        ary_out, axes = process_ary_axes(ary, [0, 2])
        assert ary_out.ndim == ary.ndim
        assert ary_out.shape == (20, 40, 10, 30)
        assert len(axes) == 2
        assert_array_equal(axes, [-2, -1])

    def test_process_ary_axes_none(self):
        ary = np.empty((10, 20, 30))
        ary_out, axes = process_ary_axes(ary, None)
        assert ary_out.shape == ary.shape
        assert len(axes) == ary.ndim


class TestHDI:
    def test_hdi_basic(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(100,))
        result = array_stats.hdi(ary, prob=0.9)
        assert result.shape == (2,)
        assert result[0] < result[1]

    @pytest.mark.parametrize("method", ["nearest", "multimodal", "multimodal_sample"])
    def test_hdi_methods(self, array_stats, method):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(100,))
        result = array_stats.hdi(ary, prob=0.9, method=method)
        if method.startswith("multimodal"):
            assert result.ndim == 2
            assert result.shape[-1] == 2
        else:
            assert result.shape == (2,)

    def test_hdi_prob_one(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(100,))
        result = array_stats.hdi(ary, prob=1)
        np.testing.assert_array_equal(result, [ary.min(), ary.max()])

    def test_hdi_invalid_prob(self, array_stats):
        ary = np.empty((100,))
        with pytest.raises(ValueError, match="must be in the"):
            array_stats.hdi(ary, prob=1.5)

    def test_hdi_circular(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.vonmises(0, 2, size=1000)
        result = array_stats.hdi(ary, prob=0.9, circular=True)
        assert result.shape == (2,)

    @pytest.mark.parametrize("axis", [0, 1, -1])
    def test_hdi_axis(self, array_stats, axis):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(10, 20, 30))
        result = array_stats.hdi(ary, prob=0.9, axis=axis)
        assert result.shape[-1] == 2
        expected_shape = {
            0: (20, 30, 2),
            1: (10, 30, 2),
            -1: (10, 20, 2),
        }
        assert result.shape == expected_shape[axis]


class TestESS:
    def test_ess_basic(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(4, 100))
        result = array_stats.ess(ary)
        assert result.shape == ()
        assert result > 0

    @pytest.mark.parametrize(
        "method",
        [
            "bulk",
            "tail",
            "mean",
            "sd",
            "median",
            "mad",
            "z_scale",
            "folded",
            "identity",
            "quantile",
            "local",
        ],
    )
    def test_ess_methods(self, array_stats, method):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(4, 100))
        if method == "local":
            prob = [0.025, 0.975]
        elif method in ("tail", "quantile"):
            prob = 0.95
        else:
            prob = None
        result = array_stats.ess(ary, method=method, prob=prob)
        assert result.shape == ()
        assert result > 0

    def test_ess_invalid_method(self, array_stats):
        ary = np.empty((4, 100))
        with pytest.raises(ValueError, match="must be one of"):
            array_stats.ess(ary, method="invalid")

    def test_ess_relative(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(4, 100))
        result = array_stats.ess(ary, relative=True)
        assert 0 < result <= 1

    def test_ess_multiple_vars(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(3, 4, 100))
        result = array_stats.ess(ary)
        assert result.shape == (3,)

    def test_ess_chain_draw_axis(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(5, 4, 10, 100))
        result = array_stats.ess(ary, chain_axis=1, draw_axis=3)
        assert result.shape == (5, 10)
        assert result.min() > 0

    def test_ess_chain_none_draw_axis_zero(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(100, 3))
        result = array_stats.ess(ary, chain_axis=None, draw_axis=0)
        expected = array_stats.ess(ary.T, chain_axis=None, draw_axis=-1)
        assert_allclose(result, expected)


class TestRhat:
    def test_rhat_basic(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(4, 100))
        result = array_stats.rhat(ary)
        assert result.shape == ()
        assert result > 0

    @pytest.mark.parametrize("method", ["rank", "folded", "z_scale", "split", "identity"])
    def test_rhat_methods(self, array_stats, method):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(4, 100))
        result = array_stats.rhat(ary, method=method)
        assert result.shape == ()
        assert result > 0

    def test_rhat_invalid_method(self, array_stats):
        ary = np.empty((4, 100))
        with pytest.raises(ValueError, match="must be one of"):
            array_stats.rhat(ary, method="invalid")

    def test_rhat_multiple_vars(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(3, 4, 100))
        result = array_stats.rhat(ary)
        assert result.shape == (3,)


class TestRhatNested:
    def test_rhat_nested_basic(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(4, 100))
        superchain_ids = np.array([0, 0, 1, 1])
        result = array_stats.rhat_nested(ary, superchain_ids)
        assert result.shape == ()
        assert result > 0

    @pytest.mark.parametrize("method", ["rank", "folded", "z_scale", "split", "identity"])
    def test_rhat_nested_methods(self, array_stats, method):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(4, 100))
        superchain_ids = np.array([0, 0, 1, 1])
        result = array_stats.rhat_nested(ary, superchain_ids, method=method)
        assert result.shape == ()

    def test_rhat_nested_invalid_method(self, array_stats):
        ary = np.empty((4, 100))
        superchain_ids = np.array([0, 0, 1, 1])
        with pytest.raises(ValueError, match="must be one of"):
            array_stats.rhat_nested(ary, superchain_ids, method="invalid")


class TestMCSE:
    def test_mcse_basic(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(4, 100))
        result = array_stats.mcse(ary)
        assert result.shape == ()
        assert result > 0

    @pytest.mark.parametrize("method", ["mean", "sd", "median", "quantile"])
    def test_mcse_methods(self, array_stats, method):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(4, 100))
        prob = 0.95 if method == "quantile" else None
        result = array_stats.mcse(ary, method=method, prob=prob)
        assert result.shape == ()
        assert result > 0

    def test_mcse_invalid_method(self, array_stats):
        ary = np.empty((4, 100))
        with pytest.raises(ValueError, match="must be one of"):
            array_stats.mcse(ary, method="invalid")


class TestParetoFunctions:
    def test_pareto_min_ss(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(4, 100))
        result = array_stats.pareto_min_ss(ary, prob=0.05)
        assert result.shape == ()
        assert result > 0

    def test_psislw_basic(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(100,))
        log_weights, khat = array_stats.psislw(ary)
        assert log_weights.shape == (100,)
        assert khat.shape == ()

    def test_psislw_r_eff(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(100,))
        log_weights, khat = array_stats.psislw(ary, r_eff=0.5)
        assert log_weights.shape == (100,)
        assert khat.shape == ()

    def test_pareto_khat(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(4, 100))
        result = array_stats.pareto_khat(ary, prob=0.05)
        assert result.shape == ()

    def test_pareto_min_ss_chain_draw_axis(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(5, 4, 10, 100))
        result = array_stats.pareto_min_ss(ary, chain_axis=1, draw_axis=3, prob=0.05)
        assert result.shape == (5, 10)
        assert result.min() > 0

    @pytest.mark.parametrize("axis", [0, 1, -1])
    def test_psislw_axis_integer(self, array_stats, axis):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(50, 60, 70))
        log_weights, khat = array_stats.psislw(ary, axis=axis)
        assert log_weights.ndim == ary.ndim
        assert khat.shape == tuple(s for i, s in enumerate(ary.shape) if i != axis % ary.ndim)

    def test_psislw_axis_list(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(50, 60, 70, 80))
        log_weights, khat = array_stats.psislw(ary, axis=[1, 3])
        assert log_weights.ndim == ary.ndim
        assert khat.shape == (50, 70)

    def test_pareto_khat_chain_draw_axis(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(5, 4, 10, 100))
        result = array_stats.pareto_khat(ary, chain_axis=1, draw_axis=3, prob=0.05)
        assert result.shape == (5, 10)

    @pytest.mark.parametrize("tail", ["both", "left"])
    def test_pareto_khat_unsigned_int(self, array_stats, tail):
        rng = np.random.default_rng(3)
        ary = np.clip(np.round(200 - rng.pareto(1.5, size=(4, 500)) * 10), 0, None)
        expected = array_stats.pareto_khat(ary.astype(np.int64), tail=tail, prob=0.05)
        result = array_stats.pareto_khat(ary.astype(np.uint8), tail=tail, prob=0.05)
        assert_allclose(result, expected)


class TestPowerScale:
    def test_power_scale_lw(self, array_stats, rng):
        ary = rng.normal(size=(100,))
        result, khat = array_stats.power_scale_lw(ary, alpha=0.5, prob=0.05)
        assert result.shape == (100,)
        assert khat.shape == ()

    @pytest.mark.parametrize("axis", [0, 1, -1, -2])
    @pytest.mark.filterwarnings("ignore:Number of tail draws cannot be less than 5:UserWarning")
    def test_power_scale_lw_axis(self, array_stats, rng, axis):
        ary = rng.normal(size=(10, 20, 30))
        result, _ = array_stats.power_scale_lw(ary, alpha=0.5, axis=axis, prob=0.05)
        assert result.ndim == ary.ndim
        expected_shape = {
            0: (20, 30, 10),
            1: (10, 30, 20),
            -1: (10, 20, 30),
            -2: (10, 30, 20),
        }
        assert result.shape == expected_shape[axis]

    @pytest.mark.filterwarnings("ignore:Number of tail draws cannot be less than 5:UserWarning")
    def test_power_scale_lw_axis_list(self, array_stats, rng):
        ary = rng.normal(size=(10, 20, 30, 40))
        result, _ = array_stats.power_scale_lw(ary, alpha=0.5, axis=[1, 3], prob=0.05)
        assert result.ndim == ary.ndim
        assert result.shape == (10, 30, 20, 40)

    @pytest.mark.filterwarnings("ignore::RuntimeWarning")
    @pytest.mark.filterwarnings("ignore:Number of tail draws cannot be less than 5:UserWarning")
    def test_power_scale_sense(self, array_stats, rng):
        ary = rng.normal(size=(4, 100))
        lower_w = rng.normal(size=(4, 100))
        upper_w = rng.normal(size=(4, 100))
        result = array_stats.power_scale_sense(ary, lower_w, upper_w, -0.5, 0.5)
        assert result.shape == ()


class TestComputeRanks:
    def test_compute_ranks_basic(self, array_stats):
        x = np.array([3.0, 1.0, 2.0, 4.0])
        result = array_stats.compute_ranks(x)
        assert result.shape == (4,)
        assert_array_equal(result, np.array([3.0, 1.0, 2.0, 4.0]))

    def test_compute_ranks_relative(self, array_stats):
        x = np.array([3.0, 1.0, 2.0, 4.0])
        result = array_stats.compute_ranks(x, relative=True)
        assert np.all(result >= 0)
        assert np.all(result <= 1)

    @pytest.mark.parametrize("axis", [0, 1, -1])
    def test_compute_ranks_axis(self, array_stats, axis):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(10, 20, 30))
        result = array_stats.compute_ranks(ary, axis=axis)
        assert result.ndim == ary.ndim
        assert result.max() == ary.shape[axis]

    def test_compute_ranks_discrete_multiple_axes(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.poisson(3, size=(4, 50))
        result = array_stats.compute_ranks(ary, axis=(0, 1))
        assert result.shape == ary.shape
        assert_array_equal(np.sort(result, axis=None), np.arange(1, 201))

    def test_compute_ranks_discrete_constant(self, array_stats):
        ary = np.full(10, 3)
        result = array_stats.compute_ranks(ary)
        assert_array_equal(np.sort(result), np.arange(1, 11))


class TestBinning:
    def test_get_bins_basic(self, array_stats, rng):
        ary = rng.normal(size=(100,))
        bins = array_stats.get_bins(ary)
        assert bins.ndim == 1
        assert len(bins) == 10
        assert bins[0] == ary.min()
        assert ary.max() <= bins[-1]

    @pytest.mark.parametrize("bins", [10, 20, 50])
    def test_get_bins_integer(self, array_stats, rng, bins):
        ary = rng.normal(size=(100,))
        result = array_stats.get_bins(ary, bins=bins)
        assert result.ndim == 1
        assert len(result) == bins + 1

    @pytest.mark.parametrize("axis", [0, 1, -1])
    def test_get_bins_axis(self, array_stats, rng, axis):
        ary = rng.normal(size=(10, 20, 30))
        result = array_stats.get_bins(ary, axis=axis)
        expected_shape = {
            0: (20, 30),
            1: (10, 30),
            -1: (10, 20),
        }
        assert result.shape[:-1] == expected_shape[axis]
        assert result.shape[-1] > 0

    def test_histogram_basic(self, array_stats, rng):
        ary = rng.normal(size=(1000,))
        counts, edges = array_stats.histogram(ary, density=False)
        assert len(counts) == len(edges) - 1
        assert counts.sum() == 1000

    @pytest.mark.parametrize("bins", [10, 20, 50])
    def test_histogram_bins(self, array_stats, rng, bins):
        ary = rng.normal(size=(1000,))
        counts, _ = array_stats.histogram(ary, bins=bins)
        assert len(counts) == bins

    def test_histogram_bin_edges(self, array_stats, rng):
        ary = rng.normal(size=(1000,))
        bins = np.linspace(-4, 4, 9)
        counts, edges = array_stats.histogram(ary, bins=bins)
        expected_counts, expected_edges = np.histogram(ary, bins=bins, density=True)
        np.testing.assert_allclose(counts, expected_counts)
        np.testing.assert_allclose(edges, expected_edges)

    @pytest.mark.parametrize("value", [2.0, 3])
    def test_histogram_constant(self, array_stats, value):
        ary = np.full(100, value)
        with pytest.warns(UserWarning, match="single value"):
            counts, edges = array_stats.histogram(ary, density=False)
        assert counts.sum() == 100
        assert edges[0] < value < edges[-1]
        assert_allclose(edges[[0, -1]], value, rtol=1e-5)

    def test_histogram_constant_slice(self, array_stats, rng):
        ary = rng.normal(size=(3, 100))
        ary[1] = 2.0
        with pytest.warns(UserWarning, match="single value"):
            counts, edges = array_stats.histogram(ary)
        assert np.all(np.diff(edges, axis=-1) > 0)
        assert_allclose(np.sum(counts * np.diff(edges, axis=-1), axis=-1), 1.0)

    @pytest.mark.parametrize("high", [2, 10])
    def test_histogram_integer(self, array_stats, rng, high):
        ary = rng.integers(-1, high, size=1000)
        counts, edges = array_stats.histogram(ary, density=False)
        values, expected = np.unique(ary, return_counts=True)
        assert_array_equal(edges[:-1], values)
        assert_array_equal(counts, expected)

    def test_histogram_integer_batched(self, array_stats, rng):
        ary = np.stack([rng.integers(0, 3, size=1000), rng.integers(0, 9, size=1000)])
        counts, edges = array_stats.histogram(ary, density=False)
        density, _ = array_stats.histogram(ary)
        for slice_ary, slice_counts, slice_density, slice_edges in zip(ary, counts, density, edges):
            values, expected = np.unique(slice_ary, return_counts=True)
            n_values = len(values)
            assert_array_equal(slice_edges[:n_values], values)
            assert_array_equal(slice_edges[n_values:], slice_ary.max() + 1)
            assert_array_equal(slice_counts[:n_values], expected)
            assert_array_equal(slice_counts[n_values:], 0)
            assert_allclose(slice_density[:n_values], expected / slice_ary.size)
            assert_array_equal(np.diff(slice_edges)[n_values:], 0)
            assert_array_equal(slice_density[n_values:], 0)

    @pytest.mark.parametrize("dtype, high", [(bool, 2), (np.uint8, 2), (np.uint8, 7)])
    def test_histogram_bool_and_unsigned(self, array_stats, rng, dtype, high):
        ary = rng.integers(0, high, size=1000).astype(dtype)
        counts, edges = array_stats.histogram(ary, density=False)
        assert_array_equal(edges, np.arange(high + 1))
        assert_array_equal(counts, np.bincount(ary.astype(int)))

    def test_histogram_density(self, array_stats, rng):
        ary = rng.normal(size=(1000,))
        counts, edges = array_stats.histogram(ary, density=True)
        widths = np.diff(edges)
        integral = np.sum(counts * widths)
        assert_allclose(integral, 1.0, rtol=0.01)

    def test_histogram_range(self, array_stats, rng):
        ary = rng.normal(size=(1000,))
        _, edges = array_stats.histogram(ary, bins=20, range=(-2, 2))
        assert_allclose(edges[0], -2)
        assert_allclose(edges[-1], 2)

    def test_histogram_circular(self, array_stats, rng):
        ary = rng.vonmises(0, 4, size=1000)
        ary = np.stack([ary, np.angle(np.exp(1j * (ary + np.pi)))])
        density, edges = array_stats.histogram(ary, circular=True)
        assert_allclose(density[0], density[1])
        assert_allclose(np.diff(edges[0]), np.diff(edges[1]))
        assert_allclose(np.mod(edges[1, 0] - edges[0, 0], 2 * np.pi), np.pi)
        assert_allclose(np.sum(density * np.diff(edges), axis=-1), 1)

    @pytest.mark.parametrize("kind", ["concentrated", "bimodal", "uniform"])
    def test_histogram_circular_shape(self, array_stats, rng, kind):
        if kind == "concentrated":  # about 2 degrees wide, across ±π
            ary = rng.vonmises(3.1, 800, size=1000)
        elif kind == "bimodal":  # modes π apart, where coarse bins hide both modes
            ary = np.concatenate([rng.vonmises(0.5, 2, 500), rng.vonmises(0.5 + np.pi, 2, 500)])
        else:
            ary = rng.uniform(-np.pi, np.pi, size=1000)
        counts, edges = array_stats.histogram(ary, circular=True, density=False)
        assert counts.sum() == 1000
        if kind == "uniform":
            assert len(counts) <= 4
            assert_allclose(edges[-1] - edges[0], 2 * np.pi)
        else:
            assert len(counts) > 15
        if kind == "concentrated":
            assert edges[-1] - edges[0] < 0.5

    @pytest.mark.parametrize("bins", [2, 12])
    def test_histogram_circular_int_bins(self, array_stats, rng, bins):
        counts, _ = array_stats.histogram(
            rng.vonmises(3, 4, size=100), bins=bins, circular=True, density=False
        )
        assert len(counts) == bins
        assert counts.sum() == 100

    @pytest.mark.parametrize("axis", [0, 1, -1])
    def test_histogram_axis(self, array_stats, rng, axis):
        ary = rng.normal(size=(10, 20, 30))
        counts, edges = array_stats.histogram(ary, bins=15, axis=axis)
        assert counts.ndim == ary.ndim
        assert edges.ndim == ary.ndim
        expected_counts_shape = {
            0: (20, 30, 15),
            1: (10, 30, 15),
            -1: (10, 20, 15),
        }
        expected_edges_shape = {
            0: (20, 30, 16),
            1: (10, 30, 16),
            -1: (10, 20, 16),
        }
        assert counts.shape == expected_counts_shape[axis]
        assert edges.shape == expected_edges_shape[axis]

    def test_histogram_axis_list(self, array_stats, rng):
        ary = rng.normal(size=(10, 20, 30, 40))
        counts, edges = array_stats.histogram(ary, bins=12, axis=[1, 3])
        assert counts.ndim == 3
        assert edges.ndim == 3
        assert counts.shape == (10, 30, 12)
        assert edges.shape == (10, 30, 13)


class TestKDE:
    def test_kde_basic(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(100,))
        grid, pdf, bw = array_stats.kde(ary)
        assert len(grid) == 512
        assert len(pdf) == 512
        assert bw > 0

    @pytest.mark.parametrize("grid_len", [128, 256])
    def test_kde_grid_len(self, array_stats, grid_len):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(100,))
        grid, pdf, _ = array_stats.kde(ary, grid_len=grid_len)
        assert len(grid) == grid_len
        assert len(pdf) == grid_len

    def test_kde_circular(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.vonmises(0, 2, size=100)
        grid, pdf, bw = array_stats.kde(ary, circular=True)
        assert len(grid) == 512
        assert len(pdf) == 512
        assert bw > 0

    @pytest.mark.parametrize("axis", [0, 1, -1])
    def test_kde_axis(self, array_stats, axis):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(10, 20, 30))
        grid, pdf, bw = array_stats.kde(ary, axis=axis)
        expected_shape = tuple(s for i, s in enumerate(ary.shape) if i != axis % ary.ndim) + (512,)
        assert grid.shape == expected_shape
        assert pdf.shape == expected_shape
        assert bw.shape == tuple(s for i, s in enumerate(ary.shape) if i != axis % ary.ndim)


class TestKDE2D:
    def test_kde2d_basic(self, array_stats):
        rng = np.random.default_rng(42)
        x = rng.normal(size=500)
        y = rng.normal(size=500)
        grid, x_coords, y_coords = array_stats.kde2d(x, y)
        assert grid.shape == (128, 128)
        assert x_coords.shape == (128,)
        assert y_coords.shape == (128,)

    @pytest.mark.parametrize("gridsize", [(128, 128), (64, 32)])
    def test_kde2d_grid_len(self, array_stats, gridsize):
        rng = np.random.default_rng(42)
        x = rng.normal(size=500)
        y = rng.normal(size=500)
        grid, x_coords, y_coords = array_stats.kde2d(x, y, gridsize=gridsize)
        assert grid.shape == gridsize
        assert x_coords.shape == (gridsize[0],)
        assert y_coords.shape == (gridsize[1],)

    def test_kde2d_circular(self, array_stats):
        rng = np.random.default_rng(42)
        x = rng.normal(size=500)
        y = rng.normal(size=500)
        grid, x_coords, y_coords = array_stats.kde2d(x, y, circular=True)
        assert grid.shape == (128, 128)
        assert x_coords.shape == (128,)
        assert y_coords.shape == (128,)

    def test_kde2d_axis(self, array_stats):
        rng = np.random.default_rng(42)
        x = rng.normal(size=500)
        y = rng.normal(size=500)
        grid, x_coords, y_coords = array_stats.kde2d(x, y, axis=0)
        assert grid.shape == (128, 128)
        assert x_coords.shape == (128,)
        assert y_coords.shape == (128,)

    def test_kde2d_hdi_probs(self, array_stats):
        rng = np.random.default_rng(42)
        x = rng.normal(size=500)
        y = rng.normal(size=500)
        grid, x_coords, y_coords, contours = array_stats.kde2d(x, y, hdi_probs=[0.5, 0.9])
        assert grid.shape == (128, 128)
        assert x_coords.shape == (128,)
        assert y_coords.shape == (128,)
        assert contours.shape == (2,)
        assert contours[0] > contours[1]


class TestQuantileDots:
    def test_qds_basic(self, array_stats, rng):
        ary = rng.normal(size=(100,))
        x, y, radius = array_stats.qds(ary, nquantiles=20)
        assert len(x) == 20
        assert len(y) == 20
        assert radius > 0

    @pytest.mark.parametrize("nquantiles", [10, 20, 50, 100])
    def test_qds_nquantiles(self, array_stats, rng, nquantiles):
        ary = rng.normal(size=(200,))
        x, y, _ = array_stats.qds(ary, nquantiles=nquantiles)
        assert len(x) == nquantiles
        assert len(y) == nquantiles

    @pytest.mark.parametrize("axis", [0, 1, -1])
    def test_qds_axis(self, array_stats, rng, axis):
        ary = rng.normal(size=(15, 25, 35))
        x, y, radius = array_stats.qds(ary, nquantiles=10, axis=axis)
        expected_shape = {
            0: (25, 35, 10),
            1: (15, 35, 10),
            -1: (15, 25, 10),
        }
        assert x.shape == expected_shape[axis]
        assert y.shape == expected_shape[axis]
        expected_radius_shape = {
            0: (25, 35),
            1: (15, 35),
            -1: (15, 25),
        }
        assert radius.shape == expected_radius_shape[axis]


class TestECDF:
    def test_ecdf_basic(self, array_stats, rng):
        ary = rng.normal(size=(100,))
        x, y = array_stats.ecdf(ary, npoints=50)
        assert len(x) == 50
        assert len(y) == 50
        assert np.all(y >= 0)
        assert np.all(y <= 1)

    def test_ecdf_monotonic(self, array_stats, rng):
        ary = rng.normal(size=(100,))
        _, y = array_stats.ecdf(ary, npoints=50)
        assert np.all(np.diff(y) >= -1e-10)

    def test_ecdf_pit(self, array_stats, rng):
        ary = rng.normal(size=(100,))
        x, y = array_stats.ecdf(ary, npoints=50, pit=True)
        assert len(x) == 50
        assert len(y) == 50
        assert x[0] == 0
        assert x[-1] == 1
        expected = np.searchsorted(np.sort(ary), x, side="right") / ary.size - x
        np.testing.assert_allclose(y, expected)

    @pytest.mark.parametrize("axis", [0, 1, -1, -2])
    def test_ecdf_axis(self, array_stats, rng, axis):
        ary = rng.normal(size=(10, 20, 30))
        x, y = array_stats.ecdf(ary, npoints=40, axis=axis)
        expected_shape = {
            0: (20, 30, 40),
            1: (10, 30, 40),
            -1: (10, 20, 40),
            -2: (10, 30, 40),
        }
        assert x.shape == expected_shape[axis]
        assert y.shape == expected_shape[axis]


class TestThinning:
    def test_thin_factor_basic(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(4, 100))
        factor = array_stats.thin_factor(ary, prob=0.05)
        assert isinstance(factor, int)
        assert factor >= 1

    def test_thin_factor_target_ess(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(4, 1000))
        factor = array_stats.thin_factor(ary, target_ess=100, prob=0.05)
        assert isinstance(factor, int)
        assert factor >= 1

    @pytest.mark.parametrize("reduce_func", ["mean", "min"])
    def test_thin_factor_reduce_func(self, array_stats, reduce_func):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(4, 100))
        factor = array_stats.thin_factor(ary, reduce_func=reduce_func, prob=0.05)
        assert isinstance(factor, int)
        assert factor >= 1

    def test_thin_factor_invalid_reduce_func(self, array_stats):
        ary = np.empty((4, 100))
        with pytest.raises(ValueError, match="not recognized"):
            array_stats.thin_factor(ary, reduce_func="invalid", prob=0.05)

    def test_thin_auto(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(4, 1000))
        result = array_stats.thin(ary, factor="auto", prob=0.05)
        assert result.ndim == ary.ndim
        assert result.shape[0] == ary.shape[0]
        assert result.shape[1] <= ary.shape[1]

    @pytest.mark.parametrize("factor", [2, 5, 10])
    def test_thin_integer_factor(self, array_stats, factor):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(4, 1000))
        result = array_stats.thin(ary, factor=factor)
        assert result.shape[1] == ary.shape[1] // factor

    def test_thin_factor_one(self, array_stats):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(4, 100))
        result = array_stats.thin(ary, factor=1)
        assert_array_equal(result, ary)

    @pytest.mark.parametrize("factor", [1, 2])
    def test_thin_chain_axis_none(self, array_stats, factor):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(1000, 3))
        result = array_stats.thin(ary, factor=factor, chain_axis=None, draw_axis=0)
        assert_array_equal(result, ary[::factor])

    def test_thin_invalid_factor(self, array_stats):
        ary = np.empty((4, 100))
        with pytest.raises(ValueError, match="must be greater than 1"):
            array_stats.thin(ary, factor=0)


class TestMode:
    def test_mode_basic(self, array_stats):
        x = np.array([1, 2, 2, 2, 3, 3, 4])
        result = array_stats.mode(x)
        assert result == 2

    def test_mode_continuous(self, array_stats):
        rng = np.random.default_rng(42)
        x = rng.normal(5, 1, 1000)
        result = array_stats.mode(x)
        assert 3 < result < 7

    @pytest.mark.parametrize("axis", [0, 1, -1])
    def test_mode_axis(self, array_stats, axis):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(10, 20, 30))
        result = array_stats.mode(ary, axis=axis)
        assert result.ndim < ary.ndim


class TestStd:
    def test_std_basic(self, array_stats):
        rng = np.random.default_rng(42)
        x = rng.normal(5, 1, 1000)
        result = array_stats.std(x)
        assert_allclose(result, 1, rtol=0.1)

    @pytest.mark.parametrize("axis", [0, 1, -1])
    def test_std_axis(self, array_stats, axis):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(10, 20, 30))
        result = array_stats.std(ary, axis=axis)
        assert result.ndim < ary.ndim


class TestVar:
    def test_var_basic(self, array_stats):
        rng = np.random.default_rng(42)
        x = rng.normal(5, 2, 1000)
        result = array_stats.var(x)
        assert_allclose(result, 4, rtol=0.1)

    @pytest.mark.parametrize("axis", [0, 1, -1])
    def test_var_axis(self, array_stats, axis):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(10, 20, 30))
        result = array_stats.var(ary, axis=axis)
        assert result.ndim < ary.ndim


class TestMAD:
    def test_mad_basic(self, array_stats):
        rng = np.random.default_rng(42)
        x = rng.normal(5, 1, 1000)
        result = array_stats.mad(x)
        assert_allclose(result, 0.67, rtol=0.1)

    @pytest.mark.parametrize("axis", [0, 1, -1])
    def test_mad_axis(self, array_stats, axis):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(10, 20, 30))
        result = array_stats.mad(ary, axis=axis)
        assert result.ndim < ary.ndim


class TestIQR:
    def test_iqr_basic(self, array_stats):
        rng = np.random.default_rng(42)
        x = rng.normal(5, 1, 1000)
        result = array_stats.iqr(x)
        assert_allclose(result, 1.3, rtol=0.1)

    @pytest.mark.parametrize("axis", [0, 1, -1])
    def test_iqr_axis(self, array_stats, axis):
        rng = np.random.default_rng(42)
        ary = rng.normal(size=(10, 20, 30))
        result = array_stats.iqr(ary, axis=axis)
        assert result.ndim < ary.ndim


class TestMetrics:
    def test_residual_r2_basic(self, array_stats):
        rng = np.random.default_rng(42)
        y_true = rng.normal(size=(100,))
        y_pred = rng.normal(size=(4, 100))
        result = array_stats.residual_r2(y_true, y_pred)
        assert result.shape == (4,)

    def test_residual_r2_batched(self, array_stats):
        rng = np.random.default_rng(42)
        y_true = rng.normal(size=100)
        y_pred = rng.normal(size=(2, 4, 100))
        result = array_stats.residual_r2(y_true, y_pred)
        expected = array_stats.residual_r2(y_true, y_pred.reshape(8, 100))
        assert_allclose(result, expected.reshape(2, 4))

    def test_bayesian_r2_batched(self, array_stats):
        rng = np.random.default_rng(42)
        mu_pred = rng.normal(size=(100, 2, 4))
        scale = rng.uniform(0.5, 1.5, size=(2, 4))
        result = array_stats.bayesian_r2(mu_pred, scale, axis=0)
        expected = array_stats.bayesian_r2(
            np.moveaxis(mu_pred, 0, -1).reshape(8, 100), scale.ravel()
        )
        assert_allclose(result, expected.reshape(2, 4))


class TestLOO:
    def test_loo_basic(self, array_stats, rng):
        ary = rng.normal(-2, 1, size=(4, 100))
        elpd_i, pareto_k, p_loo_i = array_stats.loo(ary)

        assert elpd_i.shape == ()
        assert pareto_k.shape == ()
        assert p_loo_i.shape == ()
        assert np.isfinite(elpd_i)
        assert np.isfinite(pareto_k)
        assert np.isfinite(p_loo_i)

    def test_loo_multiple_obs(self, array_stats, rng):
        ary = rng.normal(-2, 1, size=(4, 100, 8))
        elpd_i, pareto_k, p_loo_i = array_stats.loo(ary, chain_axis=0, draw_axis=1)

        assert elpd_i.shape == (8,)
        assert pareto_k.shape == (8,)
        assert p_loo_i.shape == (8,)
        assert np.all(np.isfinite(elpd_i))
        assert np.all(np.isfinite(pareto_k))
        assert np.all(np.isfinite(p_loo_i))

    def test_loo_chain_axis_none(self, array_stats, rng):
        ary = rng.normal(-2, 1, size=(100,))
        elpd_i, pareto_k, p_loo_i = array_stats.loo(ary, chain_axis=None, draw_axis=-1)

        assert elpd_i.shape == ()
        assert pareto_k.shape == ()
        assert p_loo_i.shape == ()

    def test_loo_chain_axis_none_log_weights(self, array_stats, rng):
        ary = rng.normal(-2, 1, size=(100,))
        log_weights = rng.normal(size=(100,))
        expected = array_stats.loo(ary[None, :], log_weights=log_weights[None, :], pareto_k=0.3)

        result = array_stats.loo(
            ary, chain_axis=None, draw_axis=-1, log_weights=log_weights, pareto_k=0.3
        )

        for res, exp in zip(result, expected):
            assert res.shape == ()
            assert_allclose(res, exp)

    def test_loo_diff_chain_draw_axes(self, array_stats, rng):
        ary = rng.normal(-2, 1, size=(5, 4, 100))
        elpd_i, pareto_k, p_loo_i = array_stats.loo(ary, chain_axis=1, draw_axis=2)

        assert elpd_i.shape == (5,)
        assert pareto_k.shape == (5,)
        assert p_loo_i.shape == (5,)
        assert np.all(np.isfinite(elpd_i))
        assert np.all(np.isfinite(pareto_k))
        assert np.all(np.isfinite(p_loo_i))

    def test_loo_with_reff(self, array_stats, rng):
        ary = rng.normal(-2, 1, size=(4, 100))

        elpd_i_1, pareto_k_1, _ = array_stats.loo(ary, r_eff=0.5)
        elpd_i_2, pareto_k_2, _ = array_stats.loo(ary, r_eff=1.0)

        assert not np.isclose(pareto_k_1, pareto_k_2) or not np.isclose(elpd_i_1, elpd_i_2)

    def test_loo_with_log_weights_error(self, array_stats, rng):
        ary = rng.normal(-2, 1, size=(4, 100))
        log_weights = rng.normal(0, 1, size=(4, 100))

        with pytest.raises(ValueError, match="pareto_k must also be provided"):
            array_stats.loo(ary, log_weights=log_weights)

    def test_loo_few_draws_fallback(self, array_stats, rng):
        ary = rng.normal(-2, 1, size=(1, 20, 5))

        with pytest.warns(UserWarning, match="Number of tail draws cannot be less than 5"):
            elpd_i, pareto_k, p_loo_i = array_stats.loo(ary, chain_axis=0, draw_axis=1)

        log_lik = ary[0]
        log_ratios = -log_lik
        lw = log_ratios - np.logaddexp.reduce(log_ratios, axis=0)
        expected = np.logaddexp.reduce(lw + log_lik, axis=0)

        assert_allclose(elpd_i, expected)
        assert np.all(np.isnan(pareto_k))
        assert np.all(np.isfinite(p_loo_i))

    def test_loo_matches_xarray(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        loo_inputs = _prepare_loo_inputs(centered_eight, var_name="obs")
        reff = _get_r_eff(centered_eight, loo_inputs.n_samples)

        loo_xr = loo(centered_eight, pointwise=True, var_name="obs")
        elpd_i_array, pareto_k_array, p_loo_i_array = array_stats.loo(
            log_lik.values, chain_axis=0, draw_axis=1, r_eff=reff
        )

        lppd_xr = einstats.stats.logsumexp(
            log_lik, b=1 / loo_inputs.n_samples, dims=["chain", "draw"]
        )
        p_loo_i_xr = lppd_xr - loo_xr.elpd_i

        assert_allclose(elpd_i_array, loo_xr.elpd_i.values, rtol=1e-10)
        assert_allclose(pareto_k_array, loo_xr.pareto_k.values, rtol=1e-10)
        assert_allclose(p_loo_i_array, p_loo_i_xr.values, rtol=1e-10)


class TestLOOApproximatePosterior:
    def test_loo_approximate_posterior_basic(self, array_stats, rng):
        log_lik = rng.normal(-2, 1, size=(4, 100))
        log_p = rng.normal(0, 1, size=(4, 100))
        log_q = rng.normal(-1, 1, size=(4, 100))

        elpd_i, pareto_k, p_loo_i = array_stats.loo_approximate_posterior(log_lik, log_p, log_q)

        assert elpd_i.shape == ()
        assert pareto_k.shape == ()
        assert p_loo_i.shape == ()
        assert np.isfinite(elpd_i)
        assert np.isfinite(pareto_k)
        assert np.isfinite(p_loo_i)

    def test_loo_approximate_posterior_multiple_obs(self, array_stats, rng):
        log_lik = rng.normal(-2, 1, size=(4, 100, 8))
        log_p = rng.normal(0, 1, size=(4, 100, 8))
        log_q = rng.normal(-1, 1, size=(4, 100, 8))

        elpd_i, pareto_k, p_loo_i = array_stats.loo_approximate_posterior(
            log_lik, log_p, log_q, chain_axis=0, draw_axis=1
        )

        assert elpd_i.shape == (8,)
        assert pareto_k.shape == (8,)
        assert p_loo_i.shape == (8,)
        assert np.all(np.isfinite(elpd_i))
        assert np.all(np.isfinite(pareto_k))
        assert np.all(np.isfinite(p_loo_i))

    def test_loo_approximate_posterior_chain_axis_none(self, array_stats, rng):
        log_lik = rng.normal(-2, 1, size=(100,))
        log_p = rng.normal(0, 1, size=(100,))
        log_q = rng.normal(-1, 1, size=(100,))

        elpd_i, pareto_k, p_loo_i = array_stats.loo_approximate_posterior(
            log_lik, log_p, log_q, chain_axis=None, draw_axis=-1
        )

        assert elpd_i.shape == ()
        assert pareto_k.shape == ()
        assert p_loo_i.shape == ()

    def test_loo_approximate_posterior_diff_axes(self, array_stats, rng):
        log_lik = rng.normal(-2, 1, size=(5, 4, 100))
        log_p = rng.normal(0, 1, size=(5, 4, 100))
        log_q = rng.normal(-1, 1, size=(5, 4, 100))

        elpd_i, pareto_k, p_loo_i = array_stats.loo_approximate_posterior(
            log_lik, log_p, log_q, chain_axis=1, draw_axis=2
        )

        assert elpd_i.shape == (5,)
        assert pareto_k.shape == (5,)
        assert p_loo_i.shape == (5,)
        assert np.all(np.isfinite(elpd_i))
        assert np.all(np.isfinite(pareto_k))
        assert np.all(np.isfinite(p_loo_i))

    def test_loo_approximate_posterior_matches_xarray(self, array_stats, centered_eight, rng):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]

        log_p = xr.DataArray(
            rng.normal(0, 1, size=(log_lik.chain.size, log_lik.draw.size)),
            dims=["chain", "draw"],
            coords={"chain": log_lik.chain, "draw": log_lik.draw},
        )
        log_q = xr.DataArray(
            rng.normal(-1, 1, size=(log_lik.chain.size, log_lik.draw.size)),
            dims=["chain", "draw"],
            coords={"chain": log_lik.chain, "draw": log_lik.draw},
        )

        loo_approx_xr = loo_approximate_posterior(
            centered_eight, log_p=log_p, log_q=log_q, var_name="obs", pointwise=True
        )

        n_obs = log_lik.shape[2]
        n_samples = log_lik.chain.size * log_lik.draw.size
        log_p_broadcast = np.repeat(log_p.values[..., np.newaxis], n_obs, axis=2)
        log_q_broadcast = np.repeat(log_q.values[..., np.newaxis], n_obs, axis=2)

        elpd_i_array, pareto_k_array, p_loo_i_array = array_stats.loo_approximate_posterior(
            log_lik.values, log_p_broadcast, log_q_broadcast, chain_axis=0, draw_axis=1
        )

        lppd_xr = einstats.stats.logsumexp(log_lik, b=1 / n_samples, dims=["chain", "draw"])
        p_loo_i_xr = lppd_xr - loo_approx_xr.elpd_i

        assert_allclose(elpd_i_array, loo_approx_xr.elpd_i.values, rtol=1e-10)
        assert_allclose(pareto_k_array, loo_approx_xr.pareto_k.values, rtol=1e-10)
        assert_allclose(p_loo_i_array, p_loo_i_xr.values, rtol=1e-10)


class TestLOOR2:
    def test_loo_r2_basic(self, array_stats, rng):
        y_obs = rng.normal(size=(100,))
        ypred_loo = y_obs + rng.normal(0, 0.1, size=(100,))

        r2_samples = array_stats.loo_r2(y_obs, ypred_loo, n_simulations=100)

        assert r2_samples.shape == (100,)
        assert np.all(np.isfinite(r2_samples))
        assert np.all(r2_samples >= -1)
        assert np.all(r2_samples <= 1)

    def test_loo_r2_perfect_prediction(self, array_stats, rng):
        y_obs = rng.normal(size=(50,))
        ypred_loo = y_obs.copy()

        r2_samples = array_stats.loo_r2(y_obs, ypred_loo, n_simulations=100)

        assert r2_samples.shape == (100,)
        assert np.all(r2_samples > 0.99)

    def test_loo_r2_n_simulations(self, array_stats, rng):
        y_obs = rng.normal(size=(50,))
        ypred_loo = y_obs + rng.normal(0, 0.5, size=(50,))

        r2_100 = array_stats.loo_r2(y_obs, ypred_loo, n_simulations=100)
        r2_500 = array_stats.loo_r2(y_obs, ypred_loo, n_simulations=500)

        assert r2_100.shape == (100,)
        assert r2_500.shape == (500,)

    def test_loo_r2_random_state(self, array_stats, rng):
        y_obs = rng.normal(size=(50,))
        ypred_loo = y_obs + rng.normal(0, 0.5, size=(50,))

        r2_1 = array_stats.loo_r2(y_obs, ypred_loo, n_simulations=100, random_state=42)
        r2_2 = array_stats.loo_r2(y_obs, ypred_loo, n_simulations=100, random_state=42)
        r2_3 = array_stats.loo_r2(y_obs, ypred_loo, n_simulations=100, random_state=123)

        assert_allclose(r2_1, r2_2)
        assert not np.allclose(r2_1, r2_3)

    def test_loo_r2_circular(self, array_stats, rng):
        y_obs = rng.vonmises(0, 2, size=(50,))
        ypred_loo = y_obs + rng.vonmises(0, 10, size=(50,))

        r2_samples = array_stats.loo_r2(y_obs, ypred_loo, n_simulations=100, circular=True)

        assert r2_samples.shape == (100,)
        assert np.all(np.isfinite(r2_samples))


class TestLOOScore:
    @pytest.mark.parametrize("kind", ["crps", "scrps"])
    def test_loo_score_basic(self, array_stats, centered_eight, kind):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values[:, :, :1]
        y_obs = centered_eight.observed_data["obs"].values[:1]
        log_weights = log_weights_xr.values[:, :, :1]

        scores = array_stats.loo_score(
            y_pred,
            y_obs,
            log_weights,
            kind=kind,
            chain_axis=0,
            draw_axis=1,
        )

        assert scores.shape == (1,)
        assert np.isfinite(scores[0])

    def test_loo_score_multiple_obs(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values
        y_obs = centered_eight.observed_data["obs"].values
        log_weights = log_weights_xr.values

        scores = array_stats.loo_score(
            y_pred,
            y_obs,
            log_weights,
            kind="crps",
            chain_axis=0,
            draw_axis=1,
        )

        assert scores.shape == (8,)
        assert np.all(np.isfinite(scores))

    def test_loo_score_chain_axis_none(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values
        y_obs = centered_eight.observed_data["obs"].values
        log_weights = log_weights_xr.values

        y_pred_flat = y_pred.reshape(-1, y_pred.shape[-1])
        log_weights_flat = log_weights.reshape(-1, log_weights.shape[-1])

        scores = array_stats.loo_score(
            y_pred_flat,
            y_obs,
            log_weights_flat,
            kind="crps",
            chain_axis=None,
            draw_axis=0,
        )

        assert scores.shape == (8,)
        assert np.all(np.isfinite(scores))

    def test_loo_score_diff_axes(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values
        y_obs = centered_eight.observed_data["obs"].values
        log_weights = log_weights_xr.values

        y_pred_reorder = np.transpose(y_pred, (2, 0, 1))
        log_weights_reorder = np.transpose(log_weights, (2, 0, 1))

        scores = array_stats.loo_score(
            y_pred_reorder,
            y_obs,
            log_weights_reorder,
            kind="crps",
            chain_axis=1,
            draw_axis=2,
        )

        assert scores.shape == (8,)
        assert np.all(np.isfinite(scores))

    @pytest.mark.parametrize("kind", ["crps", "scrps"])
    def test_loo_score_matches_xarray(self, array_stats, centered_eight, kind):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        loo_score_xr = loo_score(centered_eight, kind=kind, pointwise=True)

        y_pred = centered_eight.posterior_predictive["obs"].values
        y_obs = centered_eight.observed_data["obs"].values
        log_weights = log_weights_xr.values

        scores_array = array_stats.loo_score(
            y_pred,
            y_obs,
            log_weights,
            kind=kind,
            chain_axis=0,
            draw_axis=1,
        )

        assert_allclose(scores_array, loo_score_xr.pointwise.values, rtol=1e-10)


class TestLooPit:
    def test_loo_pit_basic(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values[:, :, :1]
        y_obs = centered_eight.observed_data["obs"].values[:1]
        log_weights = log_weights_xr.values[:, :, :1]

        pit_values = array_stats.loo_pit(
            y_pred,
            y_obs,
            log_weights,
            chain_axis=0,
            draw_axis=1,
        )

        assert pit_values.shape == (1,)
        assert np.all(pit_values >= 0)
        assert np.all(pit_values <= 1)

    def test_loo_pit_multiple_obs(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values
        y_obs = centered_eight.observed_data["obs"].values
        log_weights = log_weights_xr.values

        pit_values = array_stats.loo_pit(
            y_pred,
            y_obs,
            log_weights,
            chain_axis=0,
            draw_axis=1,
        )

        assert pit_values.shape == (8,)
        assert np.all(pit_values >= 0)
        assert np.all(pit_values <= 1)

    def test_loo_pit_chain_axis_none(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values
        y_obs = centered_eight.observed_data["obs"].values
        log_weights = log_weights_xr.values

        y_pred_flat = y_pred.reshape(-1, y_pred.shape[-1])
        log_weights_flat = log_weights.reshape(-1, log_weights.shape[-1])

        pit_values = array_stats.loo_pit(
            y_pred_flat,
            y_obs,
            log_weights_flat,
            chain_axis=None,
            draw_axis=0,
        )

        assert pit_values.shape == (8,)
        assert np.all(pit_values >= 0)
        assert np.all(pit_values <= 1)

    def test_loo_pit_diff_axes(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values
        y_obs = centered_eight.observed_data["obs"].values
        log_weights = log_weights_xr.values

        y_pred_reorder = np.transpose(y_pred, (2, 0, 1))
        log_weights_reorder = np.transpose(log_weights, (2, 0, 1))

        pit_values = array_stats.loo_pit(
            y_pred_reorder,
            y_obs,
            log_weights_reorder,
            chain_axis=1,
            draw_axis=2,
        )

        assert pit_values.shape == (8,)
        assert np.all(pit_values >= 0)
        assert np.all(pit_values <= 1)

    def test_loo_pit_matches_xarray(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        loo_pit_xr = loo_pit(centered_eight)

        y_pred = centered_eight.posterior_predictive["obs"].values
        y_obs = centered_eight.observed_data["obs"].values
        log_weights = log_weights_xr.values

        pit_values_array = array_stats.loo_pit(
            y_pred,
            y_obs,
            log_weights,
            chain_axis=0,
            draw_axis=1,
        )

        assert_allclose(pit_values_array, loo_pit_xr["obs"].values, rtol=1e-10)

    def test_loo_pit_discrete_randomization(self, array_stats, rng):
        n_chains, n_draws, n_obs = 2, 100, 5
        y_pred = rng.integers(0, 10, size=(n_chains, n_draws, n_obs)).astype(float)
        y_obs = np.array([3.0, 5.0, 7.0, 2.0, 8.0])

        log_weights = rng.normal(size=(n_chains, n_draws, n_obs))

        pit_values = array_stats.loo_pit(
            y_pred,
            y_obs,
            log_weights,
            chain_axis=0,
            draw_axis=1,
        )

        assert pit_values.shape == (n_obs,)
        assert np.all(pit_values >= 0)
        assert np.all(pit_values <= 1)

        has_ties = False
        for i in range(n_obs):
            if np.any(y_pred[:, :, i] == y_obs[i]):
                has_ties = True
                break

        assert has_ties, "Test data should have ties for this test to be meaningful"

    def test_loo_pit_random_state_reproducibility(self, array_stats, rng):
        n_chains, n_draws, n_obs = 2, 100, 5
        y_pred = rng.integers(0, 10, size=(n_chains, n_draws, n_obs)).astype(float)
        y_obs = np.array([3.0, 5.0, 7.0, 2.0, 8.0])
        log_weights = rng.normal(size=(n_chains, n_draws, n_obs))

        pit_1 = array_stats.loo_pit(
            y_pred, y_obs, log_weights, chain_axis=0, draw_axis=1, random_state=42
        )
        pit_2 = array_stats.loo_pit(
            y_pred, y_obs, log_weights, chain_axis=0, draw_axis=1, random_state=42
        )
        pit_3 = array_stats.loo_pit(
            y_pred, y_obs, log_weights, chain_axis=0, draw_axis=1, random_state=123
        )

        assert_allclose(pit_1, pit_2)
        assert not np.allclose(pit_1, pit_3)

    def test_loo_pit_single_observation(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values[:, :, :1]
        y_obs = centered_eight.observed_data["obs"].values[:1]
        log_weights = log_weights_xr.values[:, :, :1]

        pit_values = array_stats.loo_pit(y_pred, y_obs, log_weights, chain_axis=0, draw_axis=1)

        assert pit_values.shape == (1,)
        assert 0 <= pit_values[0] <= 1


class TestLooExpectation:
    def test_loo_expectation(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values[:, :, :1]
        log_weights = log_weights_xr.values[:, :, :1]

        expectation = array_stats.loo_expectation(
            y_pred,
            log_weights,
            kind="mean",
            chain_axis=0,
            draw_axis=1,
        )

        assert expectation.shape == (1,)
        assert np.all(np.isfinite(expectation))

    def test_loo_expectation_multiple_obs(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values
        log_weights = log_weights_xr.values

        expectation = array_stats.loo_expectation(
            y_pred,
            log_weights,
            kind="mean",
            chain_axis=0,
            draw_axis=1,
        )

        assert expectation.shape == (8,)
        assert np.all(np.isfinite(expectation))

    @pytest.mark.parametrize("kind", ["mean", "median", "var", "sd"])
    def test_loo_expectation_kinds(self, array_stats, centered_eight, kind):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values
        log_weights = log_weights_xr.values

        expectation = array_stats.loo_expectation(
            y_pred,
            log_weights,
            kind=kind,
            chain_axis=0,
            draw_axis=1,
        )

        assert expectation.shape == (8,)
        assert np.all(np.isfinite(expectation))
        if kind in ("var", "sd"):
            assert np.all(expectation >= 0)

    @pytest.mark.parametrize("kind", ["circular_mean", "circular_var", "circular_sd"])
    def test_loo_expectation_circular_kinds(self, array_stats, rng, kind):
        n_chains, n_draws, n_obs = 2, 100, 5
        angles = rng.uniform(-np.pi, np.pi, size=(n_chains, n_draws, n_obs))
        log_weights = rng.normal(size=(n_chains, n_draws, n_obs))

        expectation = array_stats.loo_expectation(
            angles,
            log_weights,
            kind=kind,
            chain_axis=0,
            draw_axis=1,
        )

        assert expectation.shape == (n_obs,)
        assert np.all(np.isfinite(expectation))
        if kind == "circular_mean":
            assert np.all(expectation >= -np.pi)
            assert np.all(expectation <= np.pi)
        elif kind == "circular_var":
            assert np.all(expectation >= 0)
            assert np.all(expectation <= 1)

    def test_loo_expectation_chain_axis_none(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values
        log_weights = log_weights_xr.values

        y_pred_flat = y_pred.reshape(-1, y_pred.shape[-1])
        log_weights_flat = log_weights.reshape(-1, log_weights.shape[-1])

        expectation = array_stats.loo_expectation(
            y_pred_flat,
            log_weights_flat,
            kind="mean",
            chain_axis=None,
            draw_axis=0,
        )

        assert expectation.shape == (8,)
        assert np.all(np.isfinite(expectation))

    def test_loo_expectation_diff_axes(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values
        log_weights = log_weights_xr.values

        y_pred_reorder = np.transpose(y_pred, (2, 0, 1))
        log_weights_reorder = np.transpose(log_weights, (2, 0, 1))

        expectation = array_stats.loo_expectation(
            y_pred_reorder,
            log_weights_reorder,
            kind="mean",
            chain_axis=1,
            draw_axis=2,
        )

        assert expectation.shape == (8,)
        assert np.all(np.isfinite(expectation))


class TestLooQuantile:
    def test_loo_quantile_basic(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values[:, :, :1]
        log_weights = log_weights_xr.values[:, :, :1]

        quantile = array_stats.loo_quantile(
            y_pred,
            log_weights,
            prob=0.5,
            chain_axis=0,
            draw_axis=1,
        )

        assert quantile.shape == (1,)
        assert np.all(np.isfinite(quantile))

    def test_loo_quantile_multiple_obs(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values
        log_weights = log_weights_xr.values

        quantile = array_stats.loo_quantile(
            y_pred,
            log_weights,
            prob=0.5,
            chain_axis=0,
            draw_axis=1,
        )

        assert quantile.shape == (8,)
        assert np.all(np.isfinite(quantile))

    @pytest.mark.parametrize("prob", [0.1, 0.25, 0.5, 0.75, 0.9])
    def test_loo_quantile_probs(self, array_stats, centered_eight, prob):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values
        log_weights = log_weights_xr.values

        quantile = array_stats.loo_quantile(
            y_pred,
            log_weights,
            prob=prob,
            chain_axis=0,
            draw_axis=1,
        )

        assert quantile.shape == (8,)
        assert np.all(np.isfinite(quantile))

    def test_loo_quantile_ordering(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values
        log_weights = log_weights_xr.values

        q25 = array_stats.loo_quantile(y_pred, log_weights, prob=0.25, chain_axis=0, draw_axis=1)
        q50 = array_stats.loo_quantile(y_pred, log_weights, prob=0.50, chain_axis=0, draw_axis=1)
        q75 = array_stats.loo_quantile(y_pred, log_weights, prob=0.75, chain_axis=0, draw_axis=1)

        assert np.all(q25 <= q50)
        assert np.all(q50 <= q75)

    def test_loo_quantile_chain_axis_none(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values
        log_weights = log_weights_xr.values

        y_pred_flat = y_pred.reshape(-1, y_pred.shape[-1])
        log_weights_flat = log_weights.reshape(-1, log_weights.shape[-1])

        quantile = array_stats.loo_quantile(
            y_pred_flat,
            log_weights_flat,
            prob=0.5,
            chain_axis=None,
            draw_axis=0,
        )

        assert quantile.shape == (8,)
        assert np.all(np.isfinite(quantile))

    def test_loo_quantile_diff_axes(self, array_stats, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        n_samples = log_lik.chain.size * log_lik.draw.size
        reff = _get_r_eff(centered_eight, n_samples)

        log_weights_ds, _ = log_lik.azstats.psislw(r_eff=reff)
        log_weights_xr = log_weights_ds.transpose("chain", "draw", "school")

        y_pred = centered_eight.posterior_predictive["obs"].values
        log_weights = log_weights_xr.values

        y_pred_reorder = np.transpose(y_pred, (2, 0, 1))
        log_weights_reorder = np.transpose(log_weights, (2, 0, 1))

        quantile = array_stats.loo_quantile(
            y_pred_reorder,
            log_weights_reorder,
            prob=0.5,
            chain_axis=1,
            draw_axis=2,
        )

        assert quantile.shape == (8,)
        assert np.all(np.isfinite(quantile))


class TestLooInfluence:
    @pytest.fixture
    def log_weights(self, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        reff = _get_r_eff(centered_eight, log_lik.chain.size * log_lik.draw.size)
        log_weights, _ = log_lik.azstats.psislw(r_eff=reff)
        return log_weights.transpose("school", "chain", "draw").values

    @pytest.mark.parametrize(
        "kind, kwargs",
        [
            ("mean", {}),
            ("mean", {"standardize": False}),
            ("median", {}),
            ("sd", {}),
            ("var", {}),
            ("quantile", {"probs": [0.25, 0.75]}),
            ("octiles", {}),
        ],
    )
    def test_loo_influence_matches_xarray(
        self, array_stats, centered_eight, log_weights, kind, kwargs
    ):
        y_pred = centered_eight.posterior_predictive["obs"].transpose("school", "chain", "draw")

        influence = array_stats.loo_influence(y_pred.values, log_weights, kind=kind, **kwargs)

        expected, _ = loo_influence(centered_eight, kind=kind, **kwargs)
        if isinstance(expected, xr.Dataset):
            expected = expected["obs"]
        assert influence.shape == (8,)
        assert_allclose(influence, expected.transpose("school").values)

    def test_loo_influence_posterior(self, array_stats, centered_eight, log_weights):
        mu = centered_eight.posterior["mu"].transpose("chain", "draw").values

        influence = array_stats.loo_influence(mu, log_weights, kind="median")

        expected, _ = loo_influence(
            centered_eight, kind="median", var_names="mu", group="posterior"
        )
        assert influence.shape == (8,)
        assert_allclose(influence, expected["mu"].transpose("school").values)

    def test_loo_influence_invalid_kind(self, array_stats, rng):
        ary = rng.normal(size=(2, 50, 3))
        with pytest.raises(ValueError, match="kind must be one of"):
            array_stats.loo_influence(ary, ary, kind="mode")
        with pytest.raises(ValueError, match="probs must be provided"):
            array_stats.loo_influence(ary, ary, kind="quantile")


class TestLogLikNonfactorized:
    def test_normal(self, array_stats):
        y = np.array([2.9, 0.4])
        mean = np.array([[0.8, -0.9], [-0.9, 0.6], [-0.6, 0.4]])
        cov = np.array(
            [[[1.3, 0.7], [0.7, 0.5]], [[2.7, -1.4], [-1.4, 1.5]], [[1.0, 0.2], [0.2, 0.2]]]
        )
        log_lik = array_stats.log_lik_nonfactorized(y, mean, cov=cov)
        assert_allclose(
            log_lik,
            [
                [-0.47172139161049, 0.0121881770570726],
                [-5.77001927210705, -2.81538519891525],
                [-8.46361675754757, -1.53389780133052],
            ],
        )
        log_lik_prec = array_stats.log_lik_nonfactorized(y, mean, prec=np.linalg.inv(cov))
        assert_allclose(log_lik_prec, log_lik)
        chol = np.linalg.cholesky(cov)
        log_lik_chol = array_stats.log_lik_nonfactorized(y, mean, chol=chol)
        assert_allclose(log_lik_chol, log_lik)
        log_lik_upper = array_stats.log_lik_nonfactorized(
            y, mean, chol=np.swapaxes(chol, -1, -2), lower=False
        )
        assert_allclose(log_lik_upper, log_lik)

    def test_student_t(self, array_stats):
        y = np.array([2.9, 0.4, -1.2])
        mean = np.array([0.8, -0.9, 0.3])
        cov = np.array([[1.3, 0.7, 0.2], [0.7, 0.9, -0.3], [0.2, -0.3, 1.1]])
        log_lik = array_stats.log_lik_nonfactorized(y, mean, cov=cov, df=np.array([4.5, 30.0]))
        assert_allclose(
            log_lik,
            [
                [-2.42358772369298, -0.968051982177693, -2.38230110506879],
                [-2.65180856138359, -0.828826193496916, -2.58419915535754],
            ],
        )

    def test_one_matrix(self, array_stats):
        with pytest.raises(ValueError, match="Exactly one of `cov`, `prec` and `chol`"):
            array_stats.log_lik_nonfactorized(np.zeros(2), 0)
        with pytest.raises(ValueError, match="Exactly one of `cov`, `prec` and `chol`"):
            array_stats.log_lik_nonfactorized(np.zeros(2), 0, cov=np.eye(2), chol=np.eye(2))


class TestLooResample:
    @pytest.fixture
    def log_weights(self, centered_eight):
        log_lik = get_log_likelihood_dataset(centered_eight, var_names="obs")["obs"]
        reff = _get_r_eff(centered_eight, log_lik.chain.size * log_lik.draw.size)
        log_weights, _ = log_lik.azstats.psislw(r_eff=reff)
        return log_weights.transpose("school", "chain", "draw").values

    @pytest.mark.filterwarnings("ignore:Estimated shape parameter:UserWarning")
    def test_loo_resample_matches_top_level(self, array_stats, centered_eight, log_weights):
        y_pred = centered_eight.posterior_predictive["obs"].transpose("school", "chain", "draw")

        resampled = array_stats.loo_resample(y_pred.values, log_weights)
        expected = loo_resample(centered_eight).posterior_predictive["obs"]

        assert resampled.shape == (8, 2000)
        assert_array_equal(resampled, expected.isel(chain=0).transpose("school", "draw").values)

    def test_loo_resample_seed(self, array_stats, centered_eight, log_weights):
        y_pred = centered_eight.posterior_predictive["obs"].transpose("school", "chain", "draw")

        res1 = array_stats.loo_resample(y_pred.values, log_weights, random_state=123)
        res2 = array_stats.loo_resample(
            y_pred.values, log_weights, random_state=np.random.default_rng(123)
        )
        res3 = array_stats.loo_resample(y_pred.values, log_weights, random_state=456)

        assert_array_equal(res1, res2)
        assert not np.array_equal(res1, res3)

    def test_loo_resample_diff_axes_and_chain_none(self, array_stats, centered_eight, log_weights):
        y_pred = centered_eight.posterior_predictive["obs"].values
        lw_cd = np.transpose(log_weights, (1, 2, 0))

        res_default = array_stats.loo_resample(
            np.transpose(y_pred, (2, 0, 1)), log_weights, random_state=99
        )
        res_reordered = array_stats.loo_resample(
            y_pred, lw_cd, chain_axis=0, draw_axis=1, random_state=99
        )
        res_flat = array_stats.loo_resample(
            y_pred.reshape(-1, 8),
            lw_cd.reshape(-1, 8),
            chain_axis=None,
            draw_axis=0,
            random_state=99,
        )

        assert_array_equal(res_reordered, res_default)
        assert_array_equal(res_flat, res_default)

    def test_loo_resample_broadcasts_posterior(self, array_stats, centered_eight, log_weights):
        mu = centered_eight.posterior["mu"].transpose("chain", "draw").values
        resampled = array_stats.loo_resample(mu, log_weights, random_state=7)
        assert resampled.shape == (8, 2000)
        assert np.all(np.isfinite(resampled))
