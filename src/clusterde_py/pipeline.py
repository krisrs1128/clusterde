"""Top-level ClusterDE orchestration.

The main steps in this pipeline are,

  - Construct synthetic null data where there are no clusters.
  - Cluster these null data and compute p-values for the null "marker genes"
  - Apply Clipper to score real gene p-values against the synthetic null contrasts
"""

import os
from typing import Callable, Optional

# docstring_inheritance needs this environmental variable enabled
os.environ.setdefault("DOCSTRING_INHERITANCE_ENABLE", "1")
from docstring_inheritance import inherit_numpy_docstring

import numpy as np
import pandas as pd
from anndata import AnnData

from .clipper import clipper_q, contrast_scores
from .de_pvalues import rank_pvalues
from .null_clustering import leiden_two_clusters
from .null_model import _iter_nulls, construct_null


def find_markers_single(
    adata: AnnData,
    cluster_key: str,
    group1: str,
    group2: str,
    fdr: float = 0.05,
    null_kwargs: Optional[dict] = None,
    cluster_kwargs: Optional[dict] = None,
    contrast_method: str = "diff",
    threshold: str = "DS",
    cluster_fn: Optional[Callable] = None,
    regress_out_null: bool = False,
) -> pd.DataFrame:
    """Run the full ClusterDE pipeline comparing `group1` vs. `group2`.

    Steps
    -----
    1. Compute target p-values from the real two-cluster comparison,
       filtered to genes up-regulated in `group1` (one-sided, matching R
       `findMarkers()`'s `avg_log2FC > 0` filter).
    2. Construct a synthetic null dataset via `null_model.construct_null`.
    3. Partition the null data into two clusters with `cluster_fn`.
    4. Compute null p-values from that null two-cluster comparison
       (unfiltered, two-sided), on the raw null counts.
    5. Compute contrast scores and Clipper-style q-values.

    Parameters
    ----------
    adata : AnnData
        Real data containing both clusters in `adata.obs[cluster_key]`.
    cluster_key : str
        Column of `adata.obs` holding the two real cluster labels.
    group1 : str
        The cluster label to test for up-regulated genes (group1 vs. group2).
    group2 : str
        The reference cluster label.
    fdr : float
        Target false discovery rate.
    null_kwargs : dict or None
        Extra keyword arguments forwarded to `null_model.construct_null`. You
        can include your own simulator using `null_kwargs={"simulator": ...}`.
    cluster_kwargs : dict or None
        Extra keyword arguments forwarded to `cluster_fn`.
    contrast_method : {"diff", "max"}
        Forwarded to `clipper.contrast_scores`.
    threshold : {"DS", "BC"}
        Forwarded to `clipper.clipper_q`. DS means data splitting and BC means
        the Barber-Candes threshold.
    cluster_fn : callable or None
        A function for clustering data into two groups It should be callable
        with `cluster_fn(null_adata, **cluster_kwargs)`, where null_adata is an
        anndata object with counts stored in `.X`. It should return an array of
        cluster labels (one per cell), where the more common label is "0".
        Defaults to `null_clustering.leiden_two_clusters`.
    regress_out_null : bool
        The validity of the clipper procedure depends on the contrast statistics
        being symmetric under the null. To check whether this is true, we can
        compare the real data and synthetic null scores for each gene. If there
        is a systematic offset (detected wtih Yuen's test), we use a median
        regression onto the real vs. synthetic indicator and treat the
        residualized scores as the contrast statistic. Defaults to False.

    Returns
    -------
    pd.DataFrame
        Gene-indexed table with columns ["target_pval", "null_pval",
        "contrast_score", "q_value", "is_DE"], sorted by contrast_score.
    """
    target_pvals = rank_pvalues(
        adata, cluster_key, group1, group2, filter_upregulated=True
    )

    null_adata = construct_null(adata, **(null_kwargs or {}))
    return _score_single_null(
        target_pvals, null_adata, fdr, cluster_kwargs, contrast_method,
        threshold, cluster_fn, regress_out_null,
    )


def _score_single_null(
    target_pvals: pd.Series,
    null_adata: AnnData,
    fdr: float,
    cluster_kwargs: Optional[dict],
    contrast_method: str,
    threshold: str,
    cluster_fn: Optional[Callable],
    regress_out_null: bool,
) -> pd.DataFrame:
    """Cluster and score one sampled null against fixed target p-values."""
    if cluster_fn is None:
        cluster_fn = leiden_two_clusters
    null_labels = cluster_fn(null_adata.copy(), **(cluster_kwargs or {}))
    null_adata.obs["null_cluster"] = _two_group_labels(null_labels, null_adata.n_obs)
    null_pvals = rank_pvalues(null_adata, "null_cluster", "0", "1")

    # compute contrast statistics and q-values
    cs = contrast_scores(target_pvals, null_pvals, method=contrast_method, regress_out_null=regress_out_null)
    q = clipper_q(cs, threshold=threshold)

    # merge results
    result = pd.DataFrame(
        {
            "target_pval": target_pvals.reindex(cs.index),
            "null_pval": null_pvals.reindex(cs.index),
            "contrast_score": cs,
            "q_value": q,
        }
    )
    result["is_DE"] = result["q_value"] <= fdr
    return result.sort_values("contrast_score", ascending=False)


def find_markers(
    adata: AnnData,
    cluster_key: str,
    group1: str,
    group2: str,
    fdr: float = 0.05,
    null_kwargs: Optional[dict] = None,
    cluster_kwargs: Optional[dict] = None,
    contrast_method: str = "diff",
    threshold: str = "DS",
    cluster_fn: Optional[Callable] = None,
    regress_out_null: bool = False,
    n_rep: int = 20,
) -> pd.DataFrame:
    """Call Genes with ClusterDE-Stability

    This wraps the find_markers_single ClusterDE function to implement a
    stabilized alternative. The logic is to fit the null model once, draw many
    replicates, and apply the ClusterDE procedure on each simulated synthetic
    null. The genes that are selected as markers in a majority of these
    replicates are then reported as the stabilized ClusterDE calls.

    Parameters
    ----------
    n_rep : int
        How many synthetic null replicates to draw before

    Returns
    -------
    pd.DataFrame
        A DataFrame whose rows are genes and whose columns are ["target_pval",
        "contrast_score", "record", "is_DE"]. `contrast_score` is the mean
        contrast score across replicates, `record` is the fraction of replicates
        in which the gene was selected at level `fdr`, and `is_DE` is True when
        `record >= 0.5`.
    """
    target_pvals = rank_pvalues(
        adata, cluster_key, group1, group2, filter_upregulated=True
    )
    scored = [
        _score_single_null(target_pvals, sample, fdr, cluster_kwargs,
                           contrast_method, threshold, cluster_fn, regress_out_null)
        for sample in _iter_nulls(adata, **(null_kwargs or {}), n_rep=n_rep)
    ]
    index = target_pvals.index
    scores = pd.concat([table.contrast_score.reindex(index) for table in scored], axis=1)
    selected = pd.concat([table.is_DE.reindex(index, fill_value=False) for table in scored], axis=1)
    result = pd.DataFrame({
        "target_pval": target_pvals,
        "contrast_score": scores.mean(axis=1),
        "record": selected.mean(axis=1),
    }, index=index)
    result["is_DE"] = result.record >= 0.5
    return result.sort_values("contrast_score", ascending=False)


# Arguments shared with find_markers_single are documented only there.
inherit_numpy_docstring(find_markers_single.__doc__, find_markers)


def _two_group_labels(labels, n_obs: int) -> np.ndarray:
    """Validate the output from the clustering call."""
    labels = np.asarray(labels, dtype=object)
    if labels.ndim != 1 or len(labels) != n_obs:
        raise ValueError(
            f"cluster_fn must return one label per cell ({n_obs}), got shape {labels.shape}."
        )

    uniques = pd.unique(labels)
    if len(uniques) != 2:
        raise ValueError(
            f"cluster_fn must return exactly two groups, got {len(uniques)}."
        )
    counts = [(labels == u).sum() for u in uniques]
    majority = uniques[0] if counts[0] >= counts[1] else uniques[1]
    return np.where(labels == majority, "0", "1")
