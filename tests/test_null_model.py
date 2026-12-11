import numpy as np
import pytest
from anndata import AnnData

import clusterde_py.null_model as null_model
from clusterde_py import construct_null
from clusterde_py.null_model import validate_simulator


class FakeSimulator:
    """Records its fit and sample calls and returns a fixed AnnData."""

    def __init__(self):
        self.fit_calls = []
        self.sample_calls = []

    def fit(self, adata, **kwargs):
        self.fit_calls.append((adata, kwargs))

    def sample(self, obs):
        self.sample_calls.append(obs)
        adata = self.fit_calls[-1][0]
        self.sampled = AnnData(
            X=np.ones(adata.shape, dtype=np.float32), obs=obs, var=adata.var
        )
        return self.sampled


def test_simulator_object_is_fit_then_sampled(two_group_counts):
    adata = two_group_counts()
    sim = FakeSimulator()
    out = construct_null(adata, simulator=sim, fit_kwargs={"max_epochs": 3})

    assert len(sim.fit_calls) == 1
    fit_adata, fit_kwargs = sim.fit_calls[0]
    assert fit_adata is adata
    assert fit_kwargs == {"max_epochs": 3}
    assert len(sim.sample_calls) == 1
    assert sim.sample_calls[0] is adata.obs
    assert out is sim.sampled


def test_default_builds_negbin_copula(two_group_counts, monkeypatch):
    adata = two_group_counts()
    built = []

    class RecordingNegBinCopula(FakeSimulator):
        def __init__(self, **kwargs):
            super().__init__()
            built.append(kwargs)

    monkeypatch.setattr(null_model, "NegBinCopula", RecordingNegBinCopula)
    construct_null(adata)
    assert built == [
        {
            "mean_formula": "~ 1",
            "dispersion_formula": "~ 1",
            "copula_formula": "~ 1",
        }
    ]


def test_formula_and_init_arguments_are_not_accepted(two_group_counts):
    adata = two_group_counts()
    with pytest.raises(TypeError):
        construct_null(adata, mean_formula="~ cell_type")
    with pytest.raises(TypeError):
        construct_null(adata, init_kwargs={"top_k": 5})


def test_validate_simulator(two_group_counts):
    validate_simulator(FakeSimulator())
    with pytest.raises(TypeError):
        validate_simulator(object())
    with pytest.raises(TypeError):
        validate_simulator(lambda adata, **kw: adata)
    with pytest.raises(TypeError):
        construct_null(two_group_counts(), simulator=42)
