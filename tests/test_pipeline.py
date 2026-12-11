import numpy as np
import pandas as pd
import pytest

import clusterde_py.pipeline as pipeline
from clusterde_py import find_markers


@pytest.fixture
def stubbed(two_group_counts, monkeypatch):
    """Real data with a "cluster" column, construct_null returning a copy of a
    raw-count dataset, and rank_pvalues replaced by a recorder."""
    adata = two_group_counts()
    adata.obs["cluster"] = np.where(np.arange(adata.n_obs) < adata.n_obs // 2, "a", "b")
    null_raw = two_group_counts(seed=1)
    calls = []

    def fake_construct_null(a, **kwargs):
        return null_raw.copy()

    def fake_rank_pvalues(a, groupby, group1, group2, **kwargs):
        calls.append(
            {
                "X": np.asarray(a.X).copy(),
                "groupby": groupby,
                "labels": a.obs[groupby].astype(str).to_numpy().copy(),
                "groups": (group1, group2),
            }
        )
        rng = np.random.default_rng(len(calls))
        return pd.Series(rng.uniform(size=a.n_vars), index=a.var_names, name="pval")

    monkeypatch.setattr(pipeline, "construct_null", fake_construct_null)
    monkeypatch.setattr(pipeline, "rank_pvalues", fake_rank_pvalues)
    return adata, null_raw, calls


def _null_call(calls):
    (call,) = [c for c in calls if c["groupby"] == "null_cluster"]
    return call


def _split(n, n_first, first, second):
    return [first] * n_first + [second] * (n - n_first)


def test_rank_pvalues_receives_raw_counts_for_null(stubbed):
    adata, null_raw, calls = stubbed
    find_markers(adata, "cluster", "a", "b")
    np.testing.assert_array_equal(_null_call(calls)["X"], np.asarray(null_raw.X))


def test_custom_cluster_fn_is_used(stubbed):
    adata, _, calls = stubbed
    n = adata.n_obs
    received = {}

    def cluster_fn(a, flag=None):
        received["flag"] = flag
        return _split(n, int(0.6 * n), "x", "y")

    find_markers(adata, "cluster", "a", "b", cluster_fn=cluster_fn, cluster_kwargs={"flag": 7})
    call = _null_call(calls)
    assert received["flag"] == 7
    assert call["groups"] == ("0", "1")
    np.testing.assert_array_equal(call["labels"], _split(n, int(0.6 * n), "0", "1"))


def _labels_of_type(kind, n, n_first):
    # The minority label sorts first and comes first in category order, so a
    # mapping by sorted value or category order would get it wrong.
    strings = _split(n, n_first, "z", "a")
    if kind == "list":
        return strings
    if kind == "int_array":
        return np.array(_split(n, n_first, 9, 1))
    if kind == "categorical":
        return pd.Categorical(strings, categories=["a", "z"])
    if kind == "series":
        return pd.Series(strings, index=[f"other{i}" for i in range(n)])
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", ["list", "int_array", "categorical", "series"])
def test_cluster_fn_label_types(stubbed, kind):
    adata, _, calls = stubbed
    n = adata.n_obs
    n_first = int(0.6 * n)
    labels = _labels_of_type(kind, n, n_first)
    find_markers(adata, "cluster", "a", "b", cluster_fn=lambda a: labels)
    np.testing.assert_array_equal(_null_call(calls)["labels"], _split(n, n_first, "0", "1"))


def test_cluster_fn_tie_uses_first_appearance(stubbed):
    adata, _, calls = stubbed
    n = adata.n_obs
    labels = _split(n, n // 2, "b", "a")
    find_markers(adata, "cluster", "a", "b", cluster_fn=lambda a: labels)
    assert _null_call(calls)["labels"][0] == "0"


@pytest.mark.parametrize("case", ["one_group", "three_groups", "wrong_length"])
def test_cluster_fn_wrong_group_count_raises(stubbed, case):
    adata, _, _ = stubbed
    n = adata.n_obs
    labels = {
        "one_group": ["a"] * n,
        "three_groups": ["a"] * (n - 2) + ["b", "c"],
        "wrong_length": ["a", "b"] * (n // 2 - 1),
    }[case]
    with pytest.raises(ValueError):
        find_markers(adata, "cluster", "a", "b", cluster_fn=lambda a: labels)


def test_cluster_fn_mutation_does_not_leak(stubbed):
    adata, null_raw, calls = stubbed
    n = adata.n_obs

    def cluster_fn(a):
        a.X[:] = 0
        return _split(n, n // 2, "x", "y")

    find_markers(adata, "cluster", "a", "b", cluster_fn=cluster_fn)
    np.testing.assert_array_equal(_null_call(calls)["X"], np.asarray(null_raw.X))
