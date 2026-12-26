# pylint: disable=too-many-lines
"""Class with dataarray functions.

"dataarray" functions take :class:`xarray.DataArray` as inputs.
"""

import warnings
from collections.abc import Sequence

import numpy as np
from arviz_base import rcParams
from xarray import DataArray, Dataset, apply_ufunc, broadcast, concat
from xarray_einstats.stats import _apply_nonreduce_func

from arviz_stats.base.array import array_stats
from arviz_stats.validate import (
    validate_ci_prob,
    validate_dims,
    validate_dims_chain_draw_axis,
    validate_prob,
    validate_tail_prob,
)


class BaseDataArray:
    """Class with numpy+scipy only functions that take DataArray inputs."""

    def __init__(self, array_class=None):
        self.array_class = array_stats if array_class is None else array_class

    @staticmethod
    def _validate_bivariate_dataarrays(da_x, da_y):
        if set(da_x.sizes) != set(da_y.sizes) or any(
            da_x.sizes[dim] != da_y.sizes[dim] for dim in da_x.sizes
        ):
            raise ValueError("`da_x` and `da_y` must have identical dimensions and shapes.")

    def eti(self, da, prob=None, dim=None, method="linear", **kwargs):
        """Compute eti on DataArray input."""
        dims = validate_dims(dim)
        prob = validate_ci_prob(prob)
        eti_coord = DataArray(
            ["lower", "upper"], dims=["ci_bound"], attrs={"ci_kind": "eti", "ci_prob": prob}
        )

        return apply_ufunc(
            self.array_class.eti,
            da,
            prob,
            input_core_dims=[dims, []],
            output_core_dims=[["ci_bound"]],
            kwargs={"axis": np.arange(-len(dims), 0, 1), "method": method, **kwargs},
        ).assign_coords({"ci_bound": eti_coord})

    def hdi(self, da, prob=None, dim=None, method="nearest", **kwargs):
        """Compute hdi on DataArray input."""
        dims = validate_dims(dim)
        prob = validate_ci_prob(prob)

        mode_dim = "mode" if da.name is None else f"{da.name}_mode"
        hdi_coord = DataArray(
            ["lower", "upper"], dims=["ci_bound"], attrs={"ci_kind": "hdi", "ci_prob": prob}
        )
        return apply_ufunc(
            self.array_class.hdi,
            da,
            prob,
            input_core_dims=[dims, []],
            output_core_dims=[
                [mode_dim, "ci_bound"] if method.startswith("multimodal") else ["ci_bound"]
            ],
            kwargs={
                "axis": np.arange(-len(dims), 0, 1),
                "method": method,
                **kwargs,
            },
        ).assign_coords({"ci_bound": hdi_coord})

    def ess(self, da, sample_dims=None, method="bulk", relative=False, prob=None, circular=False):
        """Compute ess on DataArray input."""
        dims, chain_axis, draw_axis = validate_dims_chain_draw_axis(sample_dims)
        if method in ("tail", "local") and isinstance(prob, Sequence):
            prob = (validate_prob(prob[0], allow_0=True), validate_prob(prob[1]))
        elif method == "tail":
            prob = validate_tail_prob(prob)
        elif method == "quantile":
            prob = validate_ci_prob(prob)
        return apply_ufunc(
            self.array_class.ess,
            da,
            input_core_dims=[dims],
            output_core_dims=[[]],
            kwargs={
                "method": method,
                "relative": relative,
                "prob": prob,
                "circular": circular,
                "chain_axis": chain_axis,
                "draw_axis": draw_axis,
            },
        )

    def compute_ranks(self, da, dim=None, relative=False):
        """Compute ranks on DataArray input."""
        dims = validate_dims(dim)
        return _apply_nonreduce_func(
            self.array_class.compute_ranks,
            da,
            dims,
            {},
            func_kwargs={"relative": relative},
        )

    def rhat(self, da, sample_dims=None, method="bulk", circular=False):
        """Compute rhat on DataArray input."""
        dims = validate_dims(sample_dims)
        if len(dims) != 2:
            raise ValueError("dims must be of length 2 for rhat computation")
        return apply_ufunc(
            self.array_class.rhat,
            da,
            input_core_dims=[dims],
            output_core_dims=[[]],
            kwargs={"method": method, "circular": circular, "chain_axis": -2, "draw_axis": -1},
        )

    def rhat_nested(self, da, superchain_ids=None, sample_dims=None, method="rank"):
        """Compute nested rhat on DataArray input."""
        dims = validate_dims(sample_dims)
        if len(dims) != 2:
            raise ValueError("dims must be of length 2 for rhat computation")
        chain_dim, draw_dim = dims[0], dims[1]

        if isinstance(superchain_ids, str):
            if superchain_ids in da.dims:
                da = da.stack(__chain__=(superchain_ids, chain_dim))
                superchain_ids = da.coords[superchain_ids].values
                dims = ["__chain__", draw_dim]
            elif superchain_ids in da.coords:
                superchain_ids = da.coords[superchain_ids].values
            else:
                raise ValueError(
                    f"superchain_ids '{superchain_ids}' not found in DataArray "
                    "dimensions or coordinates"
                )
        elif superchain_ids is None:
            if chain_dim in da.coords:
                superchain_ids = da.coords[chain_dim].values
            else:
                raise ValueError(
                    f"superchain_ids is None and coordinate '{chain_dim}' not found in DataArray"
                )

        return apply_ufunc(
            self.array_class.rhat_nested,
            da,
            input_core_dims=[dims],
            output_core_dims=[[]],
            kwargs={
                "superchain_ids": superchain_ids,
                "method": method,
                "chain_axis": -2,
                "draw_axis": -1,
            },
        )

    def mcse(self, da, sample_dims=None, method="mean", prob=None, circular=False):
        """Compute mcse on DataArray input."""
        dims, chain_axis, draw_axis = validate_dims_chain_draw_axis(sample_dims)
        return apply_ufunc(
            self.array_class.mcse,
            da,
            input_core_dims=[dims],
            output_core_dims=[[]],
            kwargs={
                "method": method,
                "prob": prob,
                "circular": circular,
                "chain_axis": chain_axis,
                "draw_axis": draw_axis,
            },
        )

    def get_bins(self, da, dim=None, bins="arviz"):
        """Compute bins or align provided ones with DataArray input."""
        dims = validate_dims(dim)
        return apply_ufunc(
            self.array_class.get_bins,
            da,
            input_core_dims=[dims],
            output_core_dims=[["edges_dim" if da.name is None else f"edges_dim_{da.name}"]],
            kwargs={
                "bins": bins,
                "axis": np.arange(-len(dims), 0, 1),
            },
        )

    # pylint: disable=redefined-builtin
    def histogram(self, da, dim=None, bins=None, range=None, weights=None, density=True):
        """Compute histogram on DataArray input."""
        dims = validate_dims(dim)
        edges_dim = "edges_dim" if da.name is None else f"edges_dim_{da.name}"
        hist_dim = "hist_dim" if da.name is None else f"hist_dim_{da.name}"
        input_core_dims = [dims]
        if isinstance(bins, DataArray):
            if "plot_axis" in bins.dims:
                bins_dims = [dim for dim in bins.dims if dim not in dims + ["plot_axis"]]
                assert len(bins_dims) == 1
                hist_dim = bins_dims[0]
                bins = (
                    concat(
                        (
                            bins.sel(plot_axis="left_edges", drop=True),
                            bins.sel(plot_axis="right_edges", drop=True).isel({hist_dim: [-1]}),
                        ),
                        dim=hist_dim,
                    )
                    .rename({hist_dim: edges_dim})
                    .drop_vars(edges_dim)
                )
            elif edges_dim not in bins.dims:
                raise ValueError(
                    "Invalid 'bins' DataArray, it should contain either 'plot_axis' or "
                    f"'{edges_dim}' dimension"
                )
            input_core_dims.append([edges_dim])
        else:
            input_core_dims.append([])
        if isinstance(range, DataArray):
            range_dims = [dim for dim in range.dims if dim not in dims]
            assert len(range_dims) == 1
            input_core_dims.append(range_dims)
        else:
            input_core_dims.append([])
        if isinstance(weights, DataArray):
            assert weights.dims == da.dims
            input_core_dims.append(dims)
        else:
            input_core_dims.append([])

        hist, edges = apply_ufunc(
            self.array_class.histogram,
            da,
            bins,
            range,
            weights,
            kwargs={
                "density": density,
                "axis": np.arange(-len(dims), 0, 1),
            },
            input_core_dims=input_core_dims,
            output_core_dims=[[hist_dim], [edges_dim]],
        )
        plot_axis = DataArray(["histogram", "left_edges", "right_edges"], dims="plot_axis")
        out = concat(
            (
                hist,
                edges.isel({edges_dim: slice(None, -1)}).rename({edges_dim: hist_dim}),
                edges.isel({edges_dim: slice(1, None)}).rename({edges_dim: hist_dim}),
            ),
            dim=plot_axis,
        )
        return out

    def histogram2d(
        self,
        da_x,
        da_y,
        dim=None,
        bins=None,
        range=None,
        weights=None,
        density=True,
    ):
        """Compute a two-dimensional histogram on paired DataArray inputs."""
        self._validate_bivariate_dataarrays(da_x, da_y)
        dims = validate_dims(dim)
        if weights is not None:
            if not isinstance(weights, DataArray):
                weights = DataArray(weights, dims=da_x.dims, coords=da_x.coords)
            assert weights.dims == da_x.dims
            if set(weights.sizes) != set(da_x.sizes) or any(
                weights.sizes[dim] != da_x.sizes[dim] for dim in da_x.sizes
            ):
                raise ValueError("`weights` must have the same dimensions and shape as the data.")

        def histogram2d_array(x, y, sample_weights):
            return self.array_class.histogram2d(
                x,
                y,
                bins=bins,
                range=range,
                weights=sample_weights,
                axis=np.arange(-len(dims), 0, 1),
                density=density,
            )

        histogram, x_edges, y_edges = apply_ufunc(
            histogram2d_array,
            da_x,
            da_y,
            weights,
            input_core_dims=[dims, dims, [] if weights is None else dims],
            output_core_dims=[
                ["histogram2d_x", "histogram2d_y"],
                ["histogram2d_x_edge"],
                ["histogram2d_y_edge"],
            ],
        )
        return Dataset(
            {
                "histogram": histogram,
                "x_edges": x_edges,
                "y_edges": y_edges,
            }
        )

    def hexbin(
        self,
        da_x,
        da_y,
        dim=None,
        gridsize="auto",
        extent=None,
        weights=None,
        density=True,
        regular=True,
    ):
        """Compute a hexagonal histogram on paired DataArray inputs."""
        self._validate_bivariate_dataarrays(da_x, da_y)
        dims = validate_dims(dim)
        if weights is not None:
            if not isinstance(weights, DataArray):
                weights = DataArray(weights, dims=da_x.dims, coords=da_x.coords)
            assert weights.dims == da_x.dims

        def hexbin_array(x, y, sample_weights):
            return self.array_class.hexbin(
                x,
                y,
                gridsize=gridsize,
                extent=extent,
                weights=sample_weights,
                axis=np.arange(-len(dims), 0, 1),
                density=density,
                regular=regular,
            )

        values, offsets = apply_ufunc(
            hexbin_array,
            da_x,
            da_y,
            weights,
            input_core_dims=[dims, dims, [] if weights is None else dims],
            output_core_dims=[["hexbin"], ["hexbin", "hexbin_coord"]],
        )
        return Dataset(
            {
                "values": values,
                "x_centers": offsets.isel(hexbin_coord=0, drop=True),
                "y_centers": offsets.isel(hexbin_coord=1, drop=True),
            }
        )

    def kde(self, da, dim=None, circular=False, grid_len=512, **kwargs):
        """Compute KDE on DataArray input.

        Parameters
        ----------
        da : xarray.DataArray
            Input data.
        dim : str or sequence of str, optional
            Dimension(s) over which to compute the KDE.
        circular : bool, default False
            Whether the data is circular (e.g., angles).
        grid_len : int, default 512
            Number of points on the KDE grid.
        **kwargs : any, optional
            Additional keyword arguments forwarded to :meth:`arviz_stats.base.array_stats.kde`.
            See that method for supported options such as ``bw`` and ``cumulative``.

        Returns
        -------
        out : xarray.DataArray
            An xarray DataArray containing the grid and pdf values along the
            `plot_axis` dimension, with the bandwidth `bw` stored as a coordinate.
        """
        dims = validate_dims(dim)
        grid, pdf, bw = apply_ufunc(
            self.array_class.kde,
            da,
            kwargs={
                "circular": circular,
                "grid_len": grid_len,
                "axis": np.arange(-len(dims), 0, 1),
                **kwargs,
            },
            input_core_dims=[dims],
            output_core_dims=[["kde_dim"], ["kde_dim"], []],
        )
        plot_axis = DataArray(["x", "y"], dims="plot_axis")
        out = concat((grid, pdf), dim=plot_axis)
        return out.assign_coords({"bw" if da.name is None else f"bw_{da.name}": bw})

    def kde2d(
        self,
        da_x,
        da_y,
        dim=None,
        gridsize=(128, 128),
        circular=False,
        hdi_probs=None,
    ):
        """Compute a 2D kernel density estimate on two DataArray inputs.

        Parameters
        ----------
        da_x : xarray.DataArray
            Samples for the first variable (x axis).
        da_y : xarray.DataArray
            Samples for the second variable (y axis).
        dim : str or sequence of str, optional
            Dimension(s) over which to reduce (i.e. the sample dimensions).
        gridsize : tuple of int, default (128, 128)
            Number of grid points along each axis.
        circular : bool, default False
            Whether to use circular boundary conditions.
        hdi_probs : array-like, optional
            Highest-density-interval probabilities for which contour levels are
            computed and stored as a ``contours`` variable in the returned Dataset.

        Returns
        -------
        out : xarray.Dataset
            A Dataset with variables:

            * ``density`` - 2D KDE on a grid, dims ``(*batch_dims, kde2d_x, kde2d_y)``.
            * ``x_coords`` - Grid coordinates for the x axis, dims ``(*batch_dims, kde2d_x)``.
            * ``y_coords`` - Grid coordinates for the y axis, dims ``(*batch_dims, kde2d_y)``.
            * ``contours`` - (only when hdi_probs is given) Density contour levels,
              dims ``(*batch_dims, hdi_prob)`` with hdi_probs stored as a coordinate.
        """
        dims = validate_dims(dim)
        axis = np.arange(-len(dims), 0, 1)

        if hdi_probs is not None:
            hdi_probs_arr = np.atleast_1d(np.asarray(hdi_probs, dtype=float))

            def _kde2d_with_contours(x, y):
                return self.array_class.kde2d(
                    x,
                    y,
                    gridsize=gridsize,
                    circular=circular,
                    hdi_probs=hdi_probs_arr,
                    axis=axis,
                )

            grid, x_coords, y_coords, contours = apply_ufunc(
                _kde2d_with_contours,
                da_x,
                da_y,
                input_core_dims=[dims, dims],
                output_core_dims=[
                    ["kde2d_x", "kde2d_y"],
                    ["kde2d_x"],
                    ["kde2d_y"],
                    ["hdi_prob"],
                ],
            )
            contours = contours.assign_coords(hdi_prob=DataArray(hdi_probs_arr, dims="hdi_prob"))
            return Dataset(
                {"density": grid, "x_coords": x_coords, "y_coords": y_coords, "contours": contours}
            )

        grid, x_coords, y_coords = apply_ufunc(
            self.array_class.kde2d,
            da_x,
            da_y,
            kwargs={
                "gridsize": gridsize,
                "circular": circular,
                "axis": axis,
            },
            input_core_dims=[dims, dims],
            output_core_dims=[["kde2d_x", "kde2d_y"], ["kde2d_x"], ["kde2d_y"]],
        )
        return Dataset({"density": grid, "x_coords": x_coords, "y_coords": y_coords})

    def qds(
        self,
        da,
        nquantiles=100,
        binwidth=None,
        dotsize=1,
        stackratio=1,
        top_only=False,
        dim=None,
        **kwargs,
    ):
        """Compute quantile dots on DataArray input."""
        dims = validate_dims(dim)
        x, y, radius = apply_ufunc(
            self.array_class.qds,
            da,
            kwargs={
                "nquantiles": nquantiles,
                "binwidth": binwidth,
                "dotsize": dotsize,
                "stackratio": stackratio,
                "top_only": top_only,
                "axis": np.arange(-len(dims), 0, 1),
                **kwargs,
            },
            input_core_dims=[dims],
            output_core_dims=[["qd_dim"], ["qd_dim"], []],
        )
        plot_axis = DataArray(["x", "y"], dims="plot_axis")
        out = concat((x, y), dim=plot_axis)
        return out.assign_coords({"radius" if da.name is None else f"radius_{da.name}": radius})

    def ecdf(self, da, npoints=200, pit=False, dim=None, **kwargs):
        """Compute empirical cumulative distribution function on DataArray input."""
        dims = validate_dims(dim)
        ecdf_dim = "ecdf_dim" if da.name is None else f"ecdf_dim_{da.name}"
        x, y = apply_ufunc(
            self.array_class.ecdf,
            da,
            kwargs={
                "npoints": npoints,
                "pit": pit,
                "axis": np.arange(-len(dims), 0, 1),
                **kwargs,
            },
            input_core_dims=[dims],
            output_core_dims=[[ecdf_dim], [ecdf_dim]],
        )
        plot_axis = DataArray(["x", "y"], dims="plot_axis")
        return concat((x, y), dim=plot_axis)

    def uniformity_test(self, da, dim=None, method="pot_c", **kwargs):
        """Pointwise uniformity test on DataArray input."""
        dims = validate_dims(dim)
        pit_dim = "pit_dim" if da.name is None else f"pit_dim_{da.name}"
        n_points = 1
        for d in dims:
            n_points *= da.sizes[d]
        p_value, shapley, shapley_unsorted = apply_ufunc(
            self.array_class.uniformity_test,
            da,
            kwargs={
                "axis": np.arange(-len(dims), 0, 1),
                "method": method,
                **kwargs,
            },
            input_core_dims=[dims],
            output_core_dims=[[], [pit_dim], [pit_dim]],
        )
        return p_value, shapley, shapley_unsorted

    def mchain_uniformity_test(self, da, dim=None, **kwargs):
        """Multi-chain rank uniformity test on DataArray input.

        Parameters
        ----------
        da : DataArray
            Array of fractional ranks in [0, 1].
        dim : sequence of hashable
            Two dimensions, the chain dimension followed by the draw dimension.
        **kwargs
            Additional keyword arguments.

        Returns
        -------
        p_value : DataArray
            Global p-value from the multi-chain test.
        b_shapley_vals : DataArray
            Between-chain Shapley contributions for each chain per draw, shape (n_draws, n_chains).
        w_shapley_vals : DataArray
            Draw-wise Shapley contributions to the global p-value, shape (n_draws,).
        """
        dims = validate_dims(dim)
        if len(dims) != 2:
            raise ValueError("mchain_uniformity_test expects two dimensions: chain and draw")
        p_value, b_shapley_vals, w_shapley_vals = apply_ufunc(
            self.array_class.mchain_uniformity_test,
            da,
            kwargs={
                "chain_axis": -2,
                "draw_axis": -1,
                **kwargs,
            },
            input_core_dims=[dims],
            output_core_dims=[[], ["pit_dim", dims[0]], ["pit_dim"]],
        )
        return p_value, b_shapley_vals, w_shapley_vals

    def thin_factor(self, da, target_ess=None, reduce_func="mean"):
        """Get thinning factor over draw dimension to preserve ESS in samples or target a given ESS.

        Parameters
        ----------
        da : DataArray
        target_ess : int, optional
            By default, the ESS target will be preserving the ESS of all available samples.
            If an integer value is passed, it must be lower than the average ESS of the input
            samples.
        reduce_func : {"mean", "min"}, default "mean"
            Function to reduce the ESS array to a single value for comparison with the target ESS.
        """
        n_samples = da.sizes["chain"] * da.sizes["draw"]
        ess = np.minimum(
            self.ess(da, method="bulk", sample_dims=["chain", "draw"]),
            self.ess(da, method="tail", sample_dims=["chain", "draw"]),
        )
        if reduce_func == "mean":
            ess_ave = ess.mean()
        elif reduce_func == "min":
            ess_ave = ess.min()
        else:
            raise ValueError(
                f"`reduce_func` {reduce_func} not recognized. Valid values are 'mean' or 'min'"
            )
        if target_ess is None:
            target_ess = ess_ave
        if target_ess > ess_ave:
            var_indicator = f"for {ess_ave.name} " if ess_ave.name is not None else ""
            warnings.warn(
                f"ESS not high enough to reach requested {target_ess} ESS. "
                "Returning 1 so no thinning is applied and "
                f"current ESS average {var_indicator} at {ess_ave.item()} is preserved."
            )
            return 1
        # defensive fallback in the unlikely case that ESS exceeds n_samples
        # this should only happen with uncorrelated chains
        if reduce_func == "min":
            factor = int(np.floor(n_samples / target_ess))
        else:
            factor = int(np.ceil(n_samples / target_ess))
        return max(1, factor)

    def thin(self, da, factor="auto", sample_dims=None):
        """Perform thinning on DataArray input."""
        if factor == "auto" and sample_dims is not None:
            warnings.warn("dims are ignored if factor is auto")
        if factor == "auto":
            factor = self.thin_factor(da)
            sample_dims = rcParams["data.sample_dims"][-1]

        elif isinstance(factor, (float | int)):
            if sample_dims is None:
                sample_dims = rcParams["data.sample_dims"][-1]
            elif not isinstance(sample_dims, str):
                if len(sample_dims) >= 2:
                    raise ValueError("dims must be of length 1")
                if len(sample_dims) == 1:
                    sample_dims = sample_dims[0]

            factor = int(factor)
            if factor == 1:
                return da
            if factor < 1:
                raise ValueError("factor must be greater than 1")

        return da.sel({sample_dims: slice(None, None, factor)})

    def pareto_min_ss(self, da, sample_dims=None, prob=None):
        """Compute the minimum effective sample size."""
        dims, chain_axis, draw_axis = validate_dims_chain_draw_axis(sample_dims)
        prob = validate_tail_prob(prob)
        return apply_ufunc(
            self.array_class.pareto_min_ss,
            da,
            input_core_dims=[dims],
            output_core_dims=[[]],
            kwargs={"chain_axis": chain_axis, "draw_axis": draw_axis, "prob": prob},
        )

    def psislw(self, da, r_eff=1, dim=None):
        """Compute log weights for Pareto-smoothed importance sampling (PSIS) method."""
        dims = validate_dims(dim)
        return apply_ufunc(
            self.array_class.psislw,
            da,
            r_eff,
            input_core_dims=[dims, []],
            output_core_dims=[dims, []],
            kwargs={"axis": np.arange(-len(dims), 0, 1)},
        )

    def bfmi(self, da, sample_dims=None):
        """Calculate the estimated Bayesian fraction of missing information (BFMI)."""
        dims, chain_axis, draw_axis = validate_dims_chain_draw_axis(sample_dims)
        return apply_ufunc(
            self.array_class.bfmi,
            da,
            input_core_dims=[dims],
            output_core_dims=[dims[:-1]],
            kwargs={
                "chain_axis": chain_axis,
                "draw_axis": draw_axis,
            },
        )

    def pareto_khat(
        self, da, sample_dims=None, r_eff=None, tail="both", log_weights=False, prob=None
    ):
        """Compute Pareto k-hat diagnostic on DataArray input."""
        dims, chain_axis, draw_axis = validate_dims_chain_draw_axis(sample_dims)
        prob = validate_tail_prob(prob)
        return apply_ufunc(
            self.array_class.pareto_khat,
            da,
            input_core_dims=[dims],
            output_core_dims=[[]],
            kwargs={
                "chain_axis": chain_axis,
                "draw_axis": draw_axis,
                "r_eff": r_eff,
                "tail": tail,
                "log_weights": log_weights,
                "prob": prob,
            },
            dask="parallelized",
            output_dtypes=[float],
        ).rename("pareto_k")

    def loo(
        self, da, sample_dims=None, r_eff=1.0, log_weights=None, pareto_k=None, log_jacobian=None
    ):
        """Compute PSIS-LOO-CV.

        Parameters
        ----------
        da : DataArray
            Log-likelihood values.
        sample_dims : list of str, optional
            Sample dimensions. Defaults to ["chain", "draw"].
        r_eff : float, default 1.0
            Relative effective sample size.
        log_weights : DataArray, optional
            Pre-computed PSIS log weights.
        pareto_k : DataArray, optional
            Pre-computed Pareto k-hat diagnostic values.
        log_jacobian : DataArray, optional
            Log-Jacobian adjustment for variable transformations.

        Returns
        -------
        tuple of (elpd_i, pareto_k, p_loo_i) : DataArrays
            Pointwise LOO values for each observation.
        """
        dims, chain_axis, draw_axis = validate_dims_chain_draw_axis(sample_dims)
        kwargs = {
            "chain_axis": chain_axis,
            "draw_axis": draw_axis,
            "r_eff": r_eff,
        }

        if log_weights is not None and pareto_k is not None:

            def loo_with_weights(ary, lw, pk, lj=None, **kw):
                return self.array_class.loo(ary, log_weights=lw, pareto_k=pk, log_jacobian=lj, **kw)

            inputs = [da, log_weights, pareto_k]
            input_dims = [dims, dims, []]
            if log_jacobian is not None:
                inputs.append(log_jacobian)
                input_dims.append([])

            return apply_ufunc(
                loo_with_weights,
                *inputs,
                input_core_dims=input_dims,
                output_core_dims=[[], [], []],
                vectorize=True,
                join="left",
                kwargs=kwargs,
            )

        if log_jacobian is not None:

            def loo_with_jacobian(ary, lj, **kw):
                return self.array_class.loo(ary, log_jacobian=lj, **kw)

            return apply_ufunc(
                loo_with_jacobian,
                da,
                log_jacobian,
                input_core_dims=[dims, []],
                output_core_dims=[[], [], []],
                vectorize=True,
                join="left",
                kwargs=kwargs,
            )

        return apply_ufunc(
            self.array_class.loo,
            da,
            input_core_dims=[dims],
            output_core_dims=[[], [], []],
            kwargs=kwargs,
        )

    def loo_approximate_posterior(self, da, log_p, log_q, sample_dims=None, log_jacobian=None):
        """Compute PSIS-LOO-CV with approximate posterior correction.

        Parameters
        ----------
        da : DataArray
            Log-likelihood values.
        log_p : DataArray
            Target log-density values.
        log_q : DataArray
            Proposal log-density values.
        sample_dims : list of str, optional
            Sample dimensions. Defaults to ["chain", "draw"].
        log_jacobian : DataArray, optional
            Log-Jacobian adjustment for variable transformations.

        Returns
        -------
        tuple of (elpd_i, pareto_k, p_loo_i) : DataArrays
            Pointwise LOO values for each observation.
        """
        dims, chain_axis, draw_axis = validate_dims_chain_draw_axis(sample_dims)
        kwargs = {
            "chain_axis": chain_axis,
            "draw_axis": draw_axis,
        }

        if log_jacobian is not None:

            def loo_approx_with_jacobian(ary, lp, lq, lj, **kw):
                return self.array_class.loo_approximate_posterior(
                    ary, lp, lq, log_jacobian=lj, **kw
                )

            return apply_ufunc(
                loo_approx_with_jacobian,
                da,
                log_p,
                log_q,
                log_jacobian,
                input_core_dims=[dims, dims, dims, []],
                output_core_dims=[[], [], []],
                vectorize=True,
                join="left",
                kwargs=kwargs,
            )

        return apply_ufunc(
            self.array_class.loo_approximate_posterior,
            da,
            log_p,
            log_q,
            input_core_dims=[dims, dims, dims],
            output_core_dims=[[], [], []],
            vectorize=True,
            kwargs=kwargs,
        )

    def loo_mixture(self, da, sample_dims=None, log_jacobian=None):
        """Compute mixture importance sampling LOO (Mix-IS-LOO).

        Parameters
        ----------
        da : DataArray
            Log-likelihood values.
        sample_dims : list of str, optional
            Sample dimensions. Defaults to ["chain", "draw"].
        log_jacobian : DataArray, optional
            Log-Jacobian adjustment for variable transformations.

        Returns
        -------
        elpd_i : DataArray
            Pointwise expected log predictive density.
        p_loo_i : DataArray
            Pointwise effective number of parameters.
        mix_log_weights : DataArray
            Mixture log weights.
        """
        dims, _, _ = validate_dims_chain_draw_axis(sample_dims)
        obs_dims = [d for d in da.dims if d not in dims]

        obs_axes = tuple(da.dims.index(d) for d in obs_dims)
        sample_axes = (da.dims.index(dims[0]), da.dims.index(dims[1]))

        jac_values = log_jacobian.values if log_jacobian is not None else None

        elpd_i_vals, p_loo_i_vals, mix_lw_vals = self.array_class.loo_mixture(
            da.values,
            obs_axes=obs_axes,
            chain_axis=sample_axes[0],
            draw_axis=sample_axes[1],
            log_jacobian=jac_values,
        )

        obs_coords = {d: da.coords[d] for d in obs_dims}
        elpd_i = DataArray(elpd_i_vals, dims=obs_dims, coords=obs_coords)
        p_loo_i = DataArray(p_loo_i_vals, dims=obs_dims, coords=obs_coords)
        mix_log_weights = DataArray(mix_lw_vals, dims=da.dims, coords=da.coords)

        return elpd_i, p_loo_i, mix_log_weights

    def loo_score(
        self,
        da,
        y_obs,
        log_ratios=None,
        kind="crps",
        r_eff=1.0,
        log_weights=None,
        pareto_k=None,
        sample_dims=None,
    ):
        """Compute CRPS or SCRPS with PSIS-LOO-CV weights.

        Parameters
        ----------
        da : DataArray
            Posterior predictive samples.
        y_obs : DataArray or scalar
            Observed values.
        log_ratios : DataArray, optional
            Log importance ratios (typically -log_likelihood). If provided,
            PSIS will be computed internally.
        kind : str, default "crps"
            Score type, either "crps" or "scrps".
        r_eff : float, default 1.0
            Relative effective sample size.
        log_weights : DataArray, optional
            Pre-computed PSIS log weights.
        pareto_k : DataArray, optional
            Pre-computed Pareto k-hat diagnostic values.
        sample_dims : list of str, optional
            Sample dimensions. Defaults to ["chain", "draw"].

        Returns
        -------
        scores : DataArray
            Score values (negative orientation for maximization).
        pareto_k : DataArray
            Pareto k-hat diagnostic values.
        """
        dims, chain_axis, draw_axis = validate_dims_chain_draw_axis(sample_dims)
        if log_weights is None:
            if log_ratios is None:
                raise ValueError("Either log_ratios or log_weights must be provided")
            log_weights, pareto_k = self.psislw(-log_ratios, r_eff=r_eff, dim=list(dims))

        scores = apply_ufunc(
            self.array_class.loo_score,
            da,
            y_obs,
            log_weights,
            input_core_dims=[dims, [], dims],
            output_core_dims=[[]],
            kwargs={
                "kind": kind,
                "chain_axis": chain_axis,
                "draw_axis": draw_axis,
            },
        )
        return scores, pareto_k

    def loo_pit(
        self,
        da,
        y_obs,
        log_ratios=None,
        r_eff=1.0,
        log_weights=None,
        pareto_k=None,
        sample_dims=None,
        random_state=None,
        pareto_pit=False,
    ):
        """Compute LOO-PIT values on DataArray input.

        Parameters
        ----------
        da : DataArray
            Posterior predictive samples.
        y_obs : DataArray
            Observed values.
        log_ratios : DataArray, optional
            Log importance ratios (typically -log_likelihood). If provided,
            PSIS will be computed internally.
        r_eff : float, default 1.0
            Relative effective sample size.
        log_weights : DataArray, optional
            Pre-computed PSIS log weights.
        pareto_k : DataArray, optional
            Pre-computed Pareto k-hat diagnostic values.
        sample_dims : list of str, optional
            Sample dimensions. Defaults to ["chain", "draw"].
        random_state : int or Generator, optional
            Random seed or Generator for tie-breaking. If None, uses seed 214.
        pareto_pit : bool, default False
            If True, use Pareto-smoothed PIT values.

        Returns
        -------
        pit_values : DataArray
            LOO-PIT values in [0, 1].
        pareto_k : DataArray
            Pareto k-hat diagnostic values.
        """
        dims, chain_axis, draw_axis = validate_dims_chain_draw_axis(sample_dims)
        if log_weights is None:
            if log_ratios is None:
                raise ValueError("Either log_ratios or log_weights must be provided")
            log_weights, pareto_k = self.psislw(-log_ratios, r_eff=r_eff, dim=list(dims))

        pit_values = apply_ufunc(
            self.array_class.loo_pit,
            da,
            y_obs,
            log_weights,
            input_core_dims=[dims, [], dims],
            output_core_dims=[[]],
            kwargs={
                "chain_axis": chain_axis,
                "draw_axis": draw_axis,
                "random_state": random_state,
                "pareto_pit": pareto_pit,
            },
        )
        return pit_values, pareto_k

    def loo_resample(
        self,
        da,
        log_weights,
        sample_dims=None,
        random_state=None,
    ):
        """Resample posterior or posterior predictive draws using PSIS-LOO weights.

        Parameters
        ----------
        da : DataArray
            Posterior or posterior predictive samples.
        log_weights : DataArray
            Pre-computed PSIS log weights with matching sample coordinates.
            Dimensions of `da` absent from `log_weights` are resampled jointly.
        sample_dims : str or sequence of str, optional
            Sample dimensions. Defaults to ``rcParams["data.sample_dims"]``.
        random_state : int or Generator, optional
            Random seed or Generator for resampling. If None, uses seed 31247.

        Returns
        -------
        resampled : DataArray
            Resampled draws with dimensions ``(*sample_dims, *obs_dims)``. When
            ``sample_dims`` has two dimensions, the first dimension has length 1 and the
            second has length equal to the total number of input samples.
        """
        dims, chain_axis, draw_axis = validate_dims_chain_draw_axis(sample_dims)
        draw_dim = dims[-1]
        resampled = apply_ufunc(
            self.array_class.loo_resample,
            da,
            log_weights,
            input_core_dims=[dims, dims],
            output_core_dims=[["__sample__"]],
            kwargs={
                "chain_axis": chain_axis,
                "draw_axis": draw_axis,
                "random_state": random_state,
            },
        ).rename({"__sample__": draw_dim})
        n_draws = resampled.sizes[draw_dim]
        if len(dims) == 2:
            resampled = resampled.expand_dims({dims[0]: np.arange(1)})
        resampled = resampled.assign_coords({draw_dim: np.arange(n_draws)}).transpose(*dims, ...)
        return resampled.rename(da.name)

    def loo_expectation(
        self,
        da,
        log_ratios=None,
        kind="mean",
        r_eff=1.0,
        log_weights=None,
        pareto_k=None,
        sample_dims=None,
    ):
        """Compute weighted expectation on DataArray input.

        Parameters
        ----------
        da : DataArray
            Posterior predictive samples.
        log_ratios : DataArray, optional
            Log importance ratios (typically -log_likelihood). If provided,
            PSIS will be computed internally.
        kind : str, default "mean"
            Type of expectation: "mean", "median", "var", "sd",
            "circular_mean", "circular_var", "circular_sd".
        r_eff : float, default 1.0
            Relative effective sample size.
        log_weights : DataArray, optional
            Pre-computed PSIS log weights.
        pareto_k : DataArray, optional
            Pre-computed Pareto k-hat diagnostic values.
        sample_dims : list of str, optional
            Sample dimensions. Defaults to ["chain", "draw"].

        Returns
        -------
        expectation : DataArray
            Weighted expectation values.
        pareto_k : DataArray
            Pareto k-hat diagnostic values.
        """
        dims, chain_axis, draw_axis = validate_dims_chain_draw_axis(sample_dims)
        if log_weights is None:
            if log_ratios is None:
                raise ValueError("Either log_ratios or log_weights must be provided")
            log_weights, pareto_k = self.psislw(-log_ratios, r_eff=r_eff, dim=list(dims))

        expectation = apply_ufunc(
            self.array_class.loo_expectation,
            da,
            log_weights,
            input_core_dims=[dims, dims],
            output_core_dims=[[]],
            kwargs={
                "kind": kind,
                "chain_axis": chain_axis,
                "draw_axis": draw_axis,
            },
        )
        return expectation, pareto_k

    def loo_quantile(
        self,
        da,
        log_ratios=None,
        probs=None,
        r_eff=1.0,
        log_weights=None,
        pareto_k=None,
        sample_dims=None,
    ):
        """Compute weighted quantile on DataArray input.

        Parameters
        ----------
        da : DataArray
            Posterior predictive samples.
        log_ratios : DataArray, optional
            Log importance ratios (typically -log_likelihood). If provided,
            PSIS will be computed internally.
        probs : float or array-like
            Quantile probability(ies) in [0, 1].
        r_eff : float, default 1.0
            Relative effective sample size.
        log_weights : DataArray, optional
            Pre-computed PSIS log weights.
        pareto_k : DataArray, optional
            Pre-computed Pareto k-hat diagnostic values.
        sample_dims : list of str, optional
            Sample dimensions. Defaults to ["chain", "draw"].

        Returns
        -------
        quantile : DataArray
            Weighted quantile values.
        pareto_k : DataArray
            Pareto k-hat diagnostic values.
        """
        dims, chain_axis, draw_axis = validate_dims_chain_draw_axis(sample_dims)
        if log_weights is None:
            if log_ratios is None:
                raise ValueError("Either log_ratios or log_weights must be provided")
            log_weights, pareto_k = self.psislw(-log_ratios, r_eff=r_eff, dim=list(dims))

        probs = np.atleast_1d(probs)
        quantile_results = []

        for prob in probs:
            quantile = apply_ufunc(
                self.array_class.loo_quantile,
                da,
                log_weights,
                input_core_dims=[dims, dims],
                output_core_dims=[[]],
                kwargs={
                    "prob": float(prob),
                    "chain_axis": chain_axis,
                    "draw_axis": draw_axis,
                },
            )
            quantile_results.append(quantile)

        if len(probs) == 1:
            return quantile_results[0], pareto_k

        return concat(quantile_results, dim="quantile").assign_coords(quantile=probs), pareto_k

    def loo_summary(self, da, p_loo_i):
        """Aggregate pointwise LOO values.

        Parameters
        ----------
        da : DataArray
            Pointwise expected log predictive density (elpd_i).
        p_loo_i : DataArray
            Pointwise effective number of parameters.

        Returns
        -------
        elpd : float
            Total expected log predictive density.
        se : float
            Standard error of elpd.
        p_loo : float
            Total effective number of parameters.
        lppd : float
            Log pointwise predictive density.
        """
        return self.array_class.loo_summary(da.values, p_loo_i.values)

    def loo_r2(
        self,
        da,
        ypred_loo,
        n_simulations=4000,
        circular=False,
        random_state=42,
    ):
        """Compute LOO-adjusted :math:`R^2` using Dirichlet-weighted bootstrap.

        Parameters
        ----------
        da : DataArray
            Observed values (passed via accessor as self._obj).
        ypred_loo : DataArray
            LOO predictions (same shape as da).
        n_simulations : int, default 4000
            Number of Dirichlet-weighted bootstrap samples.
        circular : bool, default False
            Whether the variable is circular (angles in radians).
        random_state : int, default 42
            Random seed for reproducibility.

        Returns
        -------
        loo_r_squared : ndarray
            Array of :math:`R^2` samples with shape (n_simulations,).
        """
        y_obs_vals = np.asarray(da)
        ypred_loo_vals = np.asarray(ypred_loo)

        return self.array_class.loo_r2(
            y_obs_vals,
            ypred_loo_vals,
            n_simulations=n_simulations,
            circular=circular,
            random_state=random_state,
        )

    def log_lik_nonfactorized(
        self,
        da,
        mean,
        cov=None,
        prec=None,
        chol=None,
        lower=True,
        df=None,
        dims=None,
        sample_dims=None,
    ):
        """Compute pointwise conditional log-likelihoods on DataArray input.

        Parameters
        ----------
        da : DataArray
            Observed values.
        mean : DataArray or scalar
            Mean of the multivariate normal or Student-t.
        cov : DataArray, optional
            Covariance matrix of the multivariate normal or scale matrix of the
            multivariate Student-t.
        prec : DataArray, optional
            Precision matrix, the inverse of cov.
        chol : DataArray, optional
            Cholesky factor of cov.
        lower : bool, default True
            Whether chol is the lower triangular factor. If False, it is the upper one.
        df : DataArray or scalar, optional
            Degrees of freedom of the multivariate Student-t. If None, the distribution
            is multivariate normal.
        dims : list of str, optional
            The two matrix dimensions of cov, prec or chol. Defaults to its dimensions
            that are not in sample_dims.
        sample_dims : list of str, optional
            Sample dimensions. Defaults to ["chain", "draw"].

        Returns
        -------
        log_lik : DataArray
            Log-likelihood of each observation given all the others.
        """
        matrices = [matrix for matrix in (cov, prec, chol) if matrix is not None]
        if len(matrices) != 1:
            raise ValueError("Exactly one of `cov`, `prec` and `chol` must be provided.")
        sample_dims = validate_dims(sample_dims)
        if dims is None:
            dims = [dim for dim in matrices[0].dims if dim not in sample_dims]
        if len(dims) != 2:
            raise ValueError(f"`dims` must contain the two matrix dimensions, got {list(dims)}")
        obs_dims = [dim for dim in da.dims if dim in dims] or list(da.dims)

        resid = da - mean
        extra_dims = [dim for dim in resid.dims if dim not in (*da.dims, *sample_dims)]
        if extra_dims:
            raise ValueError(
                f"`mean` has dimensions {extra_dims} that are neither sample dimensions "
                f"nor dimensions of the observed data {list(da.dims)}"
            )

        return apply_ufunc(
            self.array_class.log_lik_nonfactorized,
            resid,
            0,
            cov,
            prec,
            chol,
            lower,
            df,
            input_core_dims=[obs_dims, [], list(dims), list(dims), list(dims), [], []],
            output_core_dims=[obs_dims],
        ).rename(da.name)

    def power_scale_lw(self, da, alpha=0, dim=None, prob=None):
        """Compute log weights for power-scaling component by alpha."""
        dims = validate_dims(dim)
        prob = validate_tail_prob(prob)
        return apply_ufunc(
            self.array_class.power_scale_lw,
            da,
            alpha,
            input_core_dims=[dims, []],
            output_core_dims=[dims, []],
            kwargs={"axis": np.arange(-len(dims), 0, 1), "prob": prob},
        )

    def power_scale_sense(self, da, lower_w, upper_w, lower_alpha, upper_alpha, sample_dims=None):
        """Compute power-scaling sensitivity."""
        dims, chain_axis, draw_axis = validate_dims_chain_draw_axis(sample_dims)
        return apply_ufunc(
            self.array_class.power_scale_sense,
            *broadcast(da, lower_w, upper_w),
            lower_alpha,
            upper_alpha,
            input_core_dims=[dims, dims, dims, [], []],
            output_core_dims=[[]],
            kwargs={"chain_axis": chain_axis, "draw_axis": draw_axis},
        )

    def autocorr(self, da, dim=None):
        """Compute autocorrelation on DataArray input."""
        dims = validate_dims(dim)
        return apply_ufunc(
            self.array_class.autocorr,
            da,
            input_core_dims=[dims],
            output_core_dims=[dims],
        )

    def bayesian_r2(self, da, scale, sample_dims=None, scale_kind="sd", circular=False):
        """Compute Bayesian :math:`R^2` on DataArray input."""
        dims = validate_dims(sample_dims)
        obs_dims = [dim for dim in da.dims if dim not in dims]
        return apply_ufunc(
            self.array_class.bayesian_r2,
            da,
            scale,
            input_core_dims=[obs_dims, []],
            output_core_dims=[[]],
            kwargs={
                "scale_kind": scale_kind,
                "circular": circular,
                "axis": np.arange(-len(obs_dims), 0, 1),
            },
        )

    def residual_r2(self, da, y_obs, sample_dims=None, circular=False):
        """Compute residual :math:`R^2` on DataArray input."""
        dims = validate_dims(sample_dims)
        obs_dims = [dim for dim in da.dims if dim not in dims]
        if set(y_obs.dims) != set(obs_dims):
            raise ValueError(
                f"Dimensions of the observed data {list(y_obs.dims)} must match "
                f"the non-sample dimensions of the predictions {obs_dims}"
            )
        return apply_ufunc(
            self.array_class.residual_r2,
            y_obs,
            da,
            input_core_dims=[obs_dims, obs_dims],
            output_core_dims=[[]],
            kwargs={"circular": circular, "axis": np.arange(-len(obs_dims), 0, 1)},
        )

    def mean(self, da, round_to=None, skipna=False, dim=None):
        """Compute mean on DataArray input."""
        dims = validate_dims(dim)

        return apply_ufunc(
            self.array_class.mean,
            da,
            input_core_dims=[dims],
            output_core_dims=[[]],
            kwargs={"round_to": round_to, "skipna": skipna, "axis": np.arange(-len(dims), 0, 1)},
        )

    def median(self, da, round_to=None, skipna=False, dim=None):
        """Compute median on DataArray input."""
        dims = validate_dims(dim)

        return apply_ufunc(
            self.array_class.median,
            da,
            input_core_dims=[dims],
            output_core_dims=[[]],
            kwargs={"round_to": round_to, "skipna": skipna, "axis": np.arange(-len(dims), 0, 1)},
        )

    def mode(self, da, round_to=None, skipna=False, dim=None):
        """Compute mode on DataArray input."""
        dims = validate_dims(dim)

        return apply_ufunc(
            self.array_class.mode,
            da,
            input_core_dims=[dims],
            output_core_dims=[[]],
            kwargs={"round_to": round_to, "skipna": skipna, "axis": np.arange(-len(dims), 0, 1)},
        )

    def std(self, da, round_to=None, skipna=False, dim=None):
        """Compute standard deviation on DataArray input."""
        dims = validate_dims(dim)

        return apply_ufunc(
            self.array_class.std,
            da,
            input_core_dims=[dims],
            output_core_dims=[[]],
            kwargs={"round_to": round_to, "skipna": skipna, "axis": np.arange(-len(dims), 0, 1)},
        )

    def var(self, da, round_to=None, skipna=False, dim=None):
        """Compute variance on DataArray input."""
        dims = validate_dims(dim)

        return apply_ufunc(
            self.array_class.var,
            da,
            input_core_dims=[dims],
            output_core_dims=[[]],
            kwargs={"round_to": round_to, "skipna": skipna, "axis": np.arange(-len(dims), 0, 1)},
        )

    def mad(self, da, round_to=None, skipna=False, dim=None):
        """Compute median absolute deviation on DataArray input."""
        dims = validate_dims(dim)

        return apply_ufunc(
            self.array_class.mad,
            da,
            input_core_dims=[dims],
            output_core_dims=[[]],
            kwargs={"round_to": round_to, "skipna": skipna, "axis": np.arange(-len(dims), 0, 1)},
        )

    def iqr(self, da, quantiles=(0.25, 0.75), round_to=None, skipna=False, dim=None):
        """Compute interquartile range on DataArray input."""
        dims = validate_dims(dim)

        return apply_ufunc(
            self.array_class.iqr,
            da,
            input_core_dims=[dims],
            output_core_dims=[[]],
            kwargs={
                "quantiles": quantiles,
                "round_to": round_to,
                "skipna": skipna,
                "axis": np.arange(-len(dims), 0, 1),
            },
        )

    def srs_estimator(self, da, n_data_points):
        """Compute simple random sampling estimate for subsampled LOO on DataArray.

        Parameters
        ----------
        da : DataArray
            Values of the statistic for the subsample.
        n_data_points : int
            Total number of data points (N).

        Returns
        -------
        y_hat : float
            The estimated statistic using simple random sampling.
        var_y_hat : float
            The variance of the estimator (sampling uncertainty).
        hat_var_y : float
            The estimated variance of the statistic.
        """
        return self.array_class.srs_estimator(
            np.asarray(da).ravel(),
            n_data_points,
        )

    def diff_srs_estimator(
        self,
        elpd_loo_i_da,
        lpd_approx_sample_da,
        lpd_approx_all_da,
        n_data_points,
    ):
        """Difference estimator for subsampled LOO on DataArrays.

        Parameters
        ----------
        elpd_loo_i_da : DataArray
            Pointwise ELPD values for the subsample.
        lpd_approx_sample_da : DataArray
            LPD approximation values for the subsample.
        lpd_approx_all_da : DataArray
            LPD approximation values for the full dataset.
        n_data_points : int
            Total number of data points (N).

        Returns
        -------
        elpd_loo_hat : float
            The estimated ELPD using the difference estimator.
        subsampling_se : float
            The standard error due to subsampling uncertainty.
        total_se : float
            The total standard error (approximation + sampling uncertainty).
        """
        return self.array_class.diff_srs_estimator(
            np.asarray(elpd_loo_i_da).ravel(),
            np.asarray(lpd_approx_sample_da).ravel(),
            np.asarray(lpd_approx_all_da).ravel(),
            n_data_points,
        )


dataarray_stats = BaseDataArray(array_class=array_stats)
