import numpy as np
import scipy.sparse as sp

from clusterde_py import leiden_two_clusters


def _dense(X):
    return X.toarray() if sp.issparse(X) else np.asarray(X)


def test_leiden_two_clusters_returns_two_labels(two_group_counts):
    adata = two_group_counts()
    result = leiden_two_clusters(adata)
    assert len(result) == adata.n_obs
    assert len(set(result)) == 2


def test_leiden_two_clusters_does_not_mutate_input(two_group_counts):
    adata = two_group_counts()
    X_before = _dense(adata.X).copy()
    leiden_two_clusters(adata)
    np.testing.assert_array_equal(_dense(adata.X), X_before)
    assert "null_cluster" not in adata.obs
    assert "X_pca" not in adata.obsm


def test_leiden_two_clusters_accepts_sparse_X(two_group_counts):
    adata = two_group_counts(sparse=True)
    result = leiden_two_clusters(adata)
    assert len(result) == adata.n_obs
    assert len(set(result)) == 2

