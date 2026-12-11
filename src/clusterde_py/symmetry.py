"""Correct for systematic differences in the scores between real and synthetic data.

This implements the kind of linear regression that can be used to center the
contrast scores, as described Algorithm 1 ("ClusterDE-Core workflow"), step 4,
of the supplement to the ClusterDE manuscript,

https://www.biorxiv.org/content/10.1101/2023.07.21.550107v3

Briefly, we replace the original contrast scores with the Huber regression
residuals onto the real versus synthetic indicator.
"""

import warnings

import numpy as np
from scipy.stats import norm, t as student_t
from statsmodels.robust.norms import HuberT
from statsmodels.robust.robust_linear_model import RLM

# --- Paired Yuen test -------------------------------------------------------


def winsorize(
    values: np.ndarray,
    sorted_values: np.ndarray,
    g: int,
) -> np.ndarray:
    """Clip ``values`` to the (g+1)-th smallest and (g+1)-th largest entries."""
    return np.clip(values, sorted_values[g], sorted_values[len(values) - g - 1])


def trimmed_mean(sorted_values: np.ndarray, g: int) -> float:
    """Mean after dropping ``g`` observations from each tail (input pre-sorted)."""
    return np.mean(sorted_values[g:len(sorted_values) - g])


def paired_yuen_pvalue(
    target: np.ndarray,
    null: np.ndarray,
    trim: float = 0.1,
) -> float:
    """One-sided paired Yuen test across the trimmed marginal scores."""
    n = len(target)
    g = int(np.floor(n * trim))
    h = n - 2 * g  # number of observations kept after trimming
    if h < 2:
        return 1.0

    target_sorted, null_sorted = np.sort(target), np.sort(null)
    delta = trimmed_mean(target_sorted, g) - trimmed_mean(null_sorted, g)

    winsorized_diff = winsorize(target, target_sorted, g) - winsorize(null, null_sorted, g)
    variance = (n - 1) * np.var(winsorized_diff, ddof=1) / (h * (h - 1))
    if variance <= 0:
        return 0.0 if delta > 0 else 1.0

    return float(student_t.sf(delta / np.sqrt(variance), h - 1))


# --- Huber regression -------------------------------------------------------


def huber_cutoff(tuning: float = 1.345, mad_constant: float = 0.6745) -> float:
    """Huber threshold rescaled so statsmodels' MAD matches MASS's normalization.

    ``tuning`` is the default in MASS::rlm. MASS divides the MAD by
    ``mad_constant`` whereas statsmodels uses ``norm.ppf(0.75)``.
    """
    return tuning * norm.ppf(0.75) / mad_constant


def fit_parameter_history(
    target: np.ndarray,
    design: np.ndarray,
    max_iter: int,
) -> list:
    """Run statsmodels RLM and return the parameters after every IRLS iteration."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, module="statsmodels")
        fit = RLM(target, design, M=HuberT(t=huber_cutoff())).fit(
            scale_est="mad", conv="coefs", tol=1e-12, maxiter=max_iter + 1
        )
    return fit.fit_history["params"][1:]  # drop the starting (pre-IRLS) parameters


def is_perfect_fit(
    residuals: np.ndarray,
    target: np.ndarray,
    eps: float = np.finfo(float).eps,
) -> bool:
    """True when residuals are numerically zero relative to the response."""
    return np.linalg.norm(residuals) <= eps * np.linalg.norm(target) * 10


def relative_change(previous: np.ndarray, current: np.ndarray) -> float:
    """MASS's convergence criterion: relative L2 change in the residuals."""
    return np.sqrt(np.sum((previous - current) ** 2) / max(1e-20, np.sum(previous ** 2)))


def huber_regression_residuals(
    target: np.ndarray,
    null: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-4,
) -> np.ndarray:
    """Residuals from statsmodels estimation (adjusted to match MASS)"""
    # get the sequence of model fits
    design = np.column_stack((np.ones(len(null)), null))
    history = fit_parameter_history(target, design, max_iter)
    iterates = (target - design @ params for params in history)

    # extract the residuals from the converged model
    previous = next(iterates)
    if is_perfect_fit(previous, target):
        return previous
    for residuals in iterates:
        if relative_change(previous, residuals) <= tol or is_perfect_fit(residuals, target):
            return residuals
        previous = residuals

    warnings.warn("Robust symmetry regression did not converge", RuntimeWarning, stacklevel=2)
    return previous


def corrected_difference(
    target: np.ndarray,
    null: np.ndarray,
    alpha: float = 0.001,
) -> np.ndarray:
    """Replace the paired differences if the Yuen p-value is significant."""
    target = np.asarray(target)
    null = np.asarray(null)
    result = target.astype(float) - null.astype(float)

    # if too many zeros, don't test
    valid = np.isfinite(target) & np.isfinite(null)
    if np.count_nonzero(valid) < 2:
        return result

    # if yuen is significant, run huber
    target_valid, null_valid = target[valid], null[valid]
    if paired_yuen_pvalue(target_valid, null_valid) < alpha:
        result[valid] = huber_regression_residuals(target_valid, null_valid)
    return result
