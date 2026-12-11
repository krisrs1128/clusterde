import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from anndata import AnnData


def make_two_group_counts(n_cells=200, n_genes=50, seed=0, sparse=False):
    """Poisson counts where the second half of the cells has a higher mean in
    the first 10 genes, so Leiden can find two clusters."""
    rng = np.random.default_rng(seed)
    means = np.full((n_cells, n_genes), 2.0)
    means[n_cells // 2 :, :10] = 12.0
    X = rng.poisson(means).astype(np.float32)
    adata = AnnData(
        X=sp.csr_matrix(X) if sparse else X,
        obs=pd.DataFrame(index=[f"cell{i}" for i in range(n_cells)]),
        var=pd.DataFrame(index=[f"gene{j}" for j in range(n_genes)]),
    )
    return adata


@pytest.fixture
def two_group_counts():
    return make_two_group_counts
