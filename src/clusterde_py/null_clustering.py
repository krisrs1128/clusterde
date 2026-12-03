"""Partition synthetic null data into two clusters.

Given a synthetic null dataset (no true clusters), we create two artificial
clusters to compute null DE p-values. By default we perform clustering with
`leiden_two_clusters`, which applies scanpy preprocessing + Leiden clustering.
This approach mirrors the R clusterDE package's `calcNullPval()` but uses scanpy
instead of Seurat. To use a clustering approach different from
leiden_two_clusters, you can pass a clustering function through the `cluster_fn`
argument. For example, for spatial data, you can pass in
`spatial_leiden_two_clusters`.
"""

from typing import Sequence
import numpy as np
import pandas as pd
import scanpy as sc
from anndata import AnnData


def leiden_two_clusters(
    null_adata: AnnData,
    n_pcs: int = 20,
    seed: int = 0,
    max_iter: int = 15,
) -> pd.Categorical:
    """Apply leiden clustering to break data into two groups

    Pipeline: normalize → log1p → PCA → neighbors → Leiden.

    Resolution is tuned via bisection to yield exactly two clusters.

    Parameters
    ----------
    null_adata : AnnData
        Synthetic null data with raw counts in `.X`.
    n_pcs : int
        Principal components for neighbor graph.
    seed : int
        Random seed (deterministic for fixed seed and resolution).
    max_iter : int
        Maximum resolution trials before failure.

    Returns
    -------
    pd.Categorical
        Two-level categorical ("0", "1") of length n_cells.

    Raises
    ------
    RuntimeError
        If no resolution yields exactly two clusters within `max_iter` trials.
    """
    null_adata = null_adata.copy()
    key_added = "leiden"
    sc.pp.normalize_total(null_adata)
    sc.pp.log1p(null_adata)
    sc.pp.pca(null_adata, n_comps=min(n_pcs, min(null_adata.shape) - 1), random_state=seed)
    sc.pp.neighbors(null_adata, random_state=seed)

    def n_clusters_at(resolution: float) -> int:
        sc.tl.leiden(
            null_adata,
            resolution=resolution,
            random_state=seed,
            flavor="igraph",
            n_iterations=2,
            key_added=key_added,
        )
        return null_adata.obs[key_added].nunique()

    # Phase 1: Double resolution until ≥2 clusters.
    right = 0.3
    n = n_clusters_at(right)
    for _ in range(max_iter):
        if n >= 2:
            break
        right *= 2
        n = n_clusters_at(right)
    else:
        raise RuntimeError(f"Failed to reach ≥2 clusters within {max_iter} doublings.")

    # Phase 2: Bisection to exactly 2 clusters.
    left = 0.0
    for _ in range(max_iter):
        if n == 2:
            break
        mid = (left + right) / 2
        n = n_clusters_at(mid)
        if n < 2:
            left = mid
        else:
            right = mid
    else:
        raise RuntimeError(f"Failed to reach exactly 2 clusters within {max_iter} steps (resolution={right}, n_clusters={n}).")

    labels = null_adata.obs[key_added].astype("category")
    return labels.values


def validate_spatial_leiden_setup(
    adata: AnnData,
    spatial_key: str,
    coord_cols: Sequence[str],
) -> np.ndarray:
    """Check that squidpy is importable and return the (n_cells, 2) coordinates.

    Coordinates come from `adata.obsm[spatial_key]` if present, otherwise from
    `adata.obs[list(coord_cols)]`.

    Raises
    ------
    ImportError
        If squidpy is not installed.
    ValueError
        If neither the `obsm` key nor the `obs` columns exist.
    """
    try:
        import squidpy  # noqa: F401
    except ImportError as e:
        raise ImportError(
            'spatial_leiden_two_clusters requires squidpy: pip install "clusterde_py[spatial]"'
        ) from e

    if spatial_key in adata.obsm:
        return np.asarray(adata.obsm[spatial_key])
    if all(c in adata.obs for c in coord_cols):
        return adata.obs[list(coord_cols)].to_numpy()
    raise ValueError(
        f"No spatial coordinates found: expected adata.obsm['{spatial_key}'] "
        f"or adata.obs columns {list(coord_cols)}."
    )


def spatial_leiden_two_clusters(
    adata: AnnData,
    resolutions: Sequence[float] = (0.1, 0.2, 0.3, 0.5, 0.8, 1.2),
    n_pcs: int = 20,
    seed: int = 0,
    spatial_key: str = "spatial",
    coord_cols: Sequence[str] = ("spatial1", "spatial2"),
) -> pd.Categorical:
    """Apply spatial leiden clustering to break data into two groups

    Pipeline: normalize → log1p → PCA → expression neighbors → spatial kNN
    graph → `squidpy.gr.calculate_niche_spatialleiden`.

    It can be used as an alternative to `leiden_two_clusters` in the
    `clsuter_fn` argument to `find_markers`, and is more suitable to spatial
    data.

    Parameters
    ----------
    adata : AnnData
        Synthetic null data with raw counts in `.X`. The spatial coordinates are
        read through `adata.obsm[spatial_key]`, following squidpy.
    resolutions : sequence of float
        SpatialLeiden resolutions to try.
    n_pcs : int
        Principal components for the expression neighbor graph.
    seed : int
        Random seed for PCA, neighbors and SpatialLeiden.
    spatial_key : str
        Column names in `adata.obsm` with the spatial coordinates.
    coord_cols : sequence of str
        If no `obsm` field is present, look up these columns `adata.obs` to find
        the spatial coordinates.

    Returns
    -------
    pd.Categorical
        Two-level categorical of length n_cells.

    Raises
    ------
    ImportError
        If squidpy is not installed.
    ValueError
        If no spatial coordinates are found.
    RuntimeError
        If no resolution yields exactly two niches.
    """
    coords = validate_spatial_leiden_setup(adata, spatial_key, coord_cols)
    import squidpy as sq

    adata = adata.copy()
    sc.pp.normalize_total(adata)
    sc.pp.log1p(adata)
    sc.pp.pca(adata, n_comps=min(n_pcs, min(adata.shape) - 1), random_state=seed)
    sc.pp.neighbors(adata, random_state=seed)  # obsp["connectivities"]

    # compute graph and connectivity info needed for clustering
    adata.obsm["spatial"] = coords
    sq.gr.spatial_neighbors_knn(adata)  # obsp["spatial_connectivities"]
    resolutions = list(resolutions)
    sq.gr.calculate_niche_spatialleiden(adata, resolutions=resolutions, rng=seed)

    # tune resolution until there are two clusters
    for res in resolutions:
        labels = adata.obs[f"spatialleiden_res={res}"]
        if labels.nunique() == 2:
            return pd.Categorical(labels.astype(str))
    raise RuntimeError(f"No resolution in {resolutions} gave exactly two niches.")
