"""Synthetic null construction via scdesigner.

ClusterDE's feature detection depends on constructing synthetic null datasets
that lack cluster structure. This is a very light wrapper of scDesigner
simulators that fits and samples from a simulator that is assumed to have no
clustering structure. By default, we use an NB model with no relevant covariates
(formula = "~ 1" for both mean and dispersion).
"""

from typing import Iterator, Optional

import numpy as np
import torch
from anndata import AnnData
from scdesigner.simulators import NegBinCopula


def construct_null(
    adata: AnnData,
    simulator=None,
    *,
    seed: Optional[int] = None,
    fit_kwargs: Optional[dict] = None,
    n_rep: int = 1,
) -> AnnData | list[AnnData]:
    """Sample synthetic null data from a simulator fitted to `adata`.

    Parameters
    ----------
    adata : AnnData
        Real data (both clusters pooled together). The simulator is fitted to
        `adata`, and `adata.obs` is reused as the covariate template for
        sampling.
    simulator : object or None
        - None: use the default negative binomial simulator with no covariates.
        - Object: an unfitted scDesigner simulator with `.fit(adata, **kwargs)`
        and `sample(obs=...)` methods.
    seed : int or None
        Seed the PyTorch and NumPy streams before fitting and sampling. Each
        draw advances these streams; they are not reset between replicates.
    fit_kwargs : dict or None
        Extra keyword arguments to use during fitting (e.g. `max_epochs`,
        `batch_size`).
    n_rep : int
        Number of replicates to draw from the fitted simulator. Defaults to 1.

    Returns
    -------
    AnnData or list[AnnData]
        One synthetic dataset when `n_rep=1`, otherwise a list of draws.
    """
    samples = _iter_nulls(adata, simulator, seed=seed, fit_kwargs=fit_kwargs, n_rep=n_rep)
    return next(samples) if n_rep == 1 else list(samples)


def _iter_nulls(
    adata: AnnData,
    simulator=None,
    *,
    seed: Optional[int] = None,
    fit_kwargs: Optional[dict] = None,
    n_rep: int = 1,
) -> Iterator[AnnData]:
    """Fit a simulator and yield samples from the null."""
    if isinstance(n_rep, bool) or not isinstance(n_rep, int) or n_rep < 1:
        raise ValueError("n_rep must be a positive integer")
    fit_kwargs = fit_kwargs or {}
    if simulator is None:
        simulator = NegBinCopula(
            mean_formula="~ 1",
            dispersion_formula="~ 1",
            copula_formula="~ 1",
        )

    validate_simulator(simulator)
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    simulator.fit(adata, **fit_kwargs)
    for _ in range(n_rep):
        yield simulator.sample(obs=adata.obs)


def validate_simulator(simulator) -> None:
    """Raise `TypeError` unless `simulator` has `fit` and `sample` methods."""
    if not (hasattr(simulator, "fit") and hasattr(simulator, "sample")):
        raise TypeError("simulator must have fit and sample methods.")
