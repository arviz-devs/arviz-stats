"""Joint density ratios and the Meng–Wong bridge equation."""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import special
from scipy.linalg import solve_triangular


@dataclass(frozen=True, eq=False)
class BridgeResult:
    """Marginal likelihood estimates from :meth:`arviz_stats.base.array_stats.bridge_sampler`.

    Repeated runs share the same posterior draws and use fresh proposal draws.
    The reported Monte Carlo standard error (MCSE) describes a typical run.

    Attributes
    ----------
    logml : float
        Estimated log marginal likelihood, summarized by the median across runs.
    mcse : float
        Median log-scale MCSE across runs.
    estimates : ndarray
        Log marginal likelihood for each run, with ``NaN`` for runs that failed
        to converge.
    standard_errors : ndarray
        Log-scale MCSE for each run, adjusted for autocorrelation within chains.
    iterations : ndarray
        Number of bridge iterations in each run.
    n_eff : float
        Effective sample size (ESS) used for the bridge weights. This is the
        median ESS of the parameter means, computed on the held-out draws.
    n_samples : int
        Total number of posterior draws before splitting the chains.
    n_params : int
        Number of free parameters.
    method : {"normal", "warp3"}
        Bridge sampling method.
    converged : bool
        Whether every run converged to a finite estimate.
    warning : bool
        Whether any run failed to converge or had an MCSE that was unavailable
        or at least 0.3.
    """

    estimates: np.ndarray
    standard_errors: np.ndarray
    iterations: np.ndarray
    n_eff: float
    n_samples: int
    n_params: int
    method: str

    @property
    def logml(self):
        """Estimated log marginal likelihood, summarized by the median across runs."""
        return float(np.median(self.estimates))

    @property
    def mcse(self):
        """Median log-scale Monte Carlo standard error across runs."""
        return float(np.median(self.standard_errors))

    @property
    def converged(self):
        """Whether every run converged to a finite estimate."""
        return bool(np.isfinite(self.estimates).all())

    @property
    def warning(self):
        """True if a run failed to converge or its MCSE was unavailable or at least 0.3."""
        return not self.converged or not np.all(self.standard_errors < 0.3)

    def __str__(self):
        """Format the log estimate and its error on the same scale."""
        status = ""
        if not self.converged:
            status = "\nThe bridge iteration failed to converge."
        elif self.warning:
            status = "\nThe estimated Monte Carlo error may be unreliable."

        unit = "parameter" if self.n_params == 1 else "parameters"
        runs = f", {self.estimates.size} repetitions" if self.estimates.size > 1 else ""
        return (
            f"Bridge sampling ({self.method}, {self.n_samples} draws, "
            f"{self.n_params} {unit}{runs})\n"
            f"Log marginal likelihood  {self.logml:.10g}\n"
            f"Log-scale MCSE           {self.mcse:.4g}{status}"
        )

    def __repr__(self):
        """Display the evidence summary in interactive sessions."""
        return str(self)


@dataclass
class Gaussian:
    """Gaussian proposal in the unconstrained parameter space.

    Attributes
    ----------
    mean : ndarray
        Mean vector of the fitting draws.
    chol : ndarray
        Lower triangular Cholesky factor of the proposal covariance.
    """

    mean: np.ndarray
    chol: np.ndarray

    @classmethod
    def fit(cls, draws):
        """Fit a Gaussian proposal to posterior draws in unconstrained coordinates.

        Parameters
        ----------
        draws : ndarray
            Fitting draws with one parameter vector per row.

        Returns
        -------
        Gaussian
            Proposal with the sample mean and covariance.
        """
        n, p = draws.shape
        if n <= p:
            raise ValueError("Fitting the proposal requires more draws than free parameters.")

        cov = np.atleast_2d(np.cov(draws, rowvar=False))
        try:
            chol = np.linalg.cholesky(cov)
            # A redundant column can leave a positive pivot at roundoff precision.
            if np.any(chol.diagonal() ** 2 <= np.finfo(float).eps * n * cov.diagonal()):
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError as err:
            raise ValueError(
                "Singular proposal covariance. Include only free parameters, "
                "remove deterministic quantities and check parameter supports."
            ) from err

        return cls(draws.mean(axis=0), chol)

    def sample(self, rng, size):
        """Return proposal draws and their log densities, one per row."""
        z = rng.standard_normal((size, self.mean.size))
        return self.mean + z @ self.chol.T, self._logpdf(z)

    def logpdf(self, points):
        """Evaluate the log proposal density at each row of ``points``."""
        z = solve_triangular(self.chol, (points - self.mean).T, lower=True, check_finite=False)
        return self._logpdf(z.T)

    def _logpdf(self, z):
        normalizer = self.mean.size * np.log(2 * np.pi) + 2 * np.log(self.chol.diagonal()).sum()
        return -0.5 * (normalizer + np.einsum("ij,ij->i", z, z))


def log_ratios(points, logq, log_prob_fn, batch_size, center=None):
    """Compute log density ratios on posterior or proposal draws.

    Parameters
    ----------
    points : ndarray
        Posterior or proposal draws, one draw per row.
    logq : ndarray
        Log proposal density at each row of ``points``.
    log_prob_fn : callable
        Joint log density, evaluated on a batch of rows.
    batch_size : int or None
        Maximum rows per density evaluation. Use ``None`` for a single batch.
    center : ndarray, optional
        Mean of the proposal. If supplied, average the target density at each
        point and its reflection about ``center`` before taking the log ratio.

    Returns
    -------
    ndarray
        Log target density minus log proposal density for each draw.
    """

    def evaluate(block):
        values = np.asarray(log_prob_fn(block), dtype=float)
        if values.shape != (len(block),):
            raise ValueError("Expected one log density per point from log_prob_fn.")
        if np.isnan(values).any() or np.isposinf(values).any():
            raise ValueError("The log density must be finite or -inf outside the support.")
        return values

    n = len(points)
    size = n if batch_size is None else batch_size
    logp = np.empty(n)

    for start in range(0, n, size):
        batch = slice(start, start + size)
        block = points[batch]
        logp[batch] = evaluate(block.copy())
        if center is not None:
            # The Gaussian is invariant under reflection about its mean. Averaging
            # in these coordinates cancels the whitening Jacobian in the ratio.
            reflected = evaluate(2 * center - block)
            logp[batch] = np.logaddexp(logp[batch], reflected) - np.log(2)

    ratios = logp - logq
    return ratios


def solve_bridge(posterior, proposal, n_eff, maxiter):
    """Solve the Meng–Wong bridge equation on the log scale.

    Parameters
    ----------
    posterior : ndarray
        Log target-to-proposal density ratios at the held-out posterior draws.
    proposal : ndarray
        Log target-to-proposal density ratios at the proposal draws.
    n_eff : float
        Effective posterior sample size used to weight the two samples.
    maxiter : int
        Maximum number of fixed-point iterations.

    Returns
    -------
    logml : float
        Log marginal likelihood, or ``NaN`` if the iteration did not converge.
    iteration : int
        Number of iterations performed.
    numerator, denominator : ndarray or None
        Proposal and posterior contributions to the bridge estimate, respectively.
        Each is normalized to have mean one for the MCSE calculation. Both are
        ``None`` if the iteration did not converge.
    """
    if not np.isfinite(proposal).any():
        raise ValueError("No proposal draw has finite log density. Check parameter support.")

    log_odds = np.log(n_eff / proposal.size)
    offset = np.median(posterior)
    posterior = posterior - offset
    proposal = proposal - offset
    logml = 0.0

    # At convergence the log ratio of the mean weights equals log_odds.
    for iteration in range(1, maxiter + 1):
        cutoff = logml - log_odds
        numerator = special.log_expit(proposal - cutoff)
        denominator = special.log_expit(cutoff - posterior)

        log_num = special.logsumexp(numerator) - np.log(proposal.size)
        log_den = special.logsumexp(denominator) - np.log(posterior.size)
        step = log_num - log_den - log_odds
        logml += step

        if abs(step) < 1e-10:
            logml += offset
            numerator = np.exp(numerator - log_num)
            denominator = np.exp(denominator - log_den)
            return logml, iteration, numerator, denominator

    warnings.warn(
        f"Bridge sampling did not converge in {maxiter} iterations. Check proposal overlap.",
        UserWarning,
        stacklevel=3,
    )
    return np.nan, maxiter, None, None
