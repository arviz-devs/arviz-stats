"""Gaussian proposal, density ratios and bridge equation for bridge sampling."""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import special
from scipy.linalg import solve_triangular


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


def solve_bridge(posterior, proposal, n_eff, max_iters):
    """Solve the Meng–Wong bridge equation on the log scale.

    Parameters
    ----------
    posterior : ndarray
        Log target-to-proposal density ratios at the held-out posterior draws.
    proposal : ndarray
        Log target-to-proposal density ratios at the proposal draws.
    n_eff : float
        Effective posterior sample size used to weight the two samples.
    max_iters : int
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
    for iteration in range(1, max_iters + 1):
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
        f"Bridge sampling did not converge in {max_iters} iterations. Check proposal overlap.",
        UserWarning,
        stacklevel=3,
    )
    return np.nan, max_iters, None, None
