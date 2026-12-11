"""
Falsification test stubs — seed-wiring bug (falsification audit 2026-06-25).

HARD falsification of ADR-011 §2/§4: `BaselineModelCatalog` does not forward the
`seed` config to `ConflictologyModel`/`MixtureBaseline` (the factory methods
`_get_conflictology_model` / `_get_mixture_model` omit `seed=`; historical: since #212 the
catalog builds every model one way from `model/registry.py`), so
`config["seed"]` is silently ignored and every catalog-constructed distributional
model uses the hardcoded default `seed=42`. Consequences: WandB seed sweeps are
inert and any declared non-42 seed is dropped (risk C-10).

These tests encode the corrected contract and FAIL until the catalog forwards
`seed`. Per ADR-021 (Zero-Magic / Explicit-Defaults) the catalog forwards
`config["seed"]` **strictly** and must NOT silently default — the `DEFAULT_SEED`
constant is a sentinel for direct/test construction only.
"""

import inspect

import numpy as np
import pandas as pd
import pytest

from views_baseline.infrastructure.reproducibility_gate import ReproducibilityGate
from views_baseline.model.catalog import BaselineModelCatalog
from views_baseline.model.defaults import DEFAULT_SEED
from views_baseline.model.models import distributional, point

_PARTITION = {"test": (493, 540)}


def _df():
    """Balanced pgm-style panel with varied positive values (Mixture global pool)."""
    idx = pd.MultiIndex.from_product(
        [range(440, 500), [1, 2, 3]], names=["month_id", "priogrid_id"]
    )
    vals = np.random.default_rng(0).integers(0, 6, size=len(idx)).astype(float)
    return pd.DataFrame({"y1": vals}, index=idx)


# Every catalogued model whose class takes a `seed`, so that a new seeded model is tested here
# without anyone having to add it (#207). Read from the classes, not from the genome table:
# whether the genome lists `seed` is one of the things checked below.
_CATALOGUED = BaselineModelCatalog(config={}, partition_dict={}, loa="pgm").list_models()
_CLASSES = {name: getattr(distributional, name, None) or getattr(point, name)
            for name in _CATALOGUED}
_SEEDED = [name for name, cls in _CLASSES.items()
           if "seed" in inspect.signature(cls.__init__).parameters]
_SEED = 7919  # a value no factory would plausibly hard-code

# Keys one model needs that the shared config cannot give every model.
_EXTRA = {
    "ParametricConflictology": {"family": "nb", "transform": "none"},
    "ParametricHurdleConflictology": {"family": "gamma", "transform": "none"},
}



def test_the_seeded_list_is_not_empty():
    assert len(_SEEDED) >= 10, f"found only {_SEEDED}: the class lookup is broken"


@pytest.mark.parametrize("algo", _SEEDED)
def test_every_seeded_model_requires_seed_in_its_genome(algo):
    """A model that takes a seed must declare it, or the gate passes a config without one and
    the catalog fails on a bare KeyError, or uses a default (ADR-021, #207)."""
    assert "seed" in ReproducibilityGate.Config.ALGORITHM_GENOMES[algo], (
        f"{algo} takes a seed but its genome does not list 'seed'."
    )

def _catalog(seed, algo):
    cfg = {
        "regression_targets": ["y1"],
        "window_months": 6,
        "n_samples": 16,
        "lambda_mix": 0.5,
        "bandwidth": 1.0,
        "alpha": 0.5,
        "country_column": "c_id",
        "pool_by": "map",
        "radius": 1,
        "backtest_cutoffs": 1,
        "backtest_horizon": 6,
        "stability_refits": False,
        "dolls": ["cell", "near", "country", "map"],
        "seed": seed,
        **_EXTRA.get(algo, {}),
    }
    return BaselineModelCatalog(config=cfg, partition_dict=_PARTITION, loa="pgm")


@pytest.mark.parametrize("algo", _SEEDED)
def test_catalog_forwards_seed(algo):
    """The catalog must forward config['seed'] to the model (ADR-011 §2)."""
    model = _catalog(seed=_SEED, algo=algo).get_model(algo)
    assert model.seed == _SEED, (
        f"{algo}: catalog did not forward config seed (model.seed={model.seed}); "
        f"config['seed'] is silently ignored (C-10)."
    )


# Not MatryoshkaConflictology: its fit needs 120 months of history and a country column, which
# _df() does not have; its seed-changes-output test is in test_matryoshka.py
# (test_same_seed_same_output_and_seed_matters).
@pytest.mark.parametrize("algo", [a for a in _SEEDED if a != "MatryoshkaConflictology"])
def test_different_seed_produces_different_output(algo):
    """Different config seeds must produce different draws (ADR-011 §4, converse)."""
    df = _df()
    m1 = _catalog(seed=123, algo=algo).get_model(algo)
    m1.fit(df)
    o1 = m1.predict(df=df, sequence_number=0, output_length=3)["y1"].values
    m2 = _catalog(seed=456, algo=algo).get_model(algo)
    m2.fit(df)
    o2 = m2.predict(df=df, sequence_number=0, output_length=3)["y1"].values
    assert not np.array_equal(o1, o2), (
        f"{algo}: seeds 123 and 456 produced identical output — the seed sweep "
        f"is inert because config['seed'] is ignored (C-10)."
    )
    m3 = _catalog(seed=123, algo=algo).get_model(algo)
    m3.fit(df)
    o3 = m3.predict(df=df, sequence_number=0, output_length=3)["y1"].values
    assert np.array_equal(o1, o3), (
        f"{algo}: seed 123 twice gave different output — the draws are not seeded (ADR-011)."
    )


@pytest.mark.parametrize("algo", _SEEDED)
def test_catalog_requires_seed(algo):
    """ADR-021: the catalog must NOT silently default seed — a config without it fails loud."""
    cfg = {
        "regression_targets": ["y1"], "window_months": 6, "n_samples": 8, "lambda_mix": 0.5,
        "bandwidth": 1.0,
        "alpha": 0.5,
        "country_column": "c_id", "pool_by": "map", "radius": 1, "backtest_cutoffs": 1,
        "backtest_horizon": 6,
        "stability_refits": False,
        "dolls": ["cell", "near", "country", "map"],
        **_EXTRA.get(algo, {}),
    }
    cat = BaselineModelCatalog(config=cfg, partition_dict=_PARTITION, loa="pgm")
    with pytest.raises(ValueError, match="seed"):
        cat.get_model(algo)


def test_direct_construction_uses_default_seed_sentinel():
    """Direct construction without a seed uses the single DEFAULT_SEED sentinel (ADR-021).

    This is the construction-ergonomics path, not the production path (which is the catalog).
    """
    from views_baseline.model.models.distributional import ConflictologyModel, MixtureBaseline

    conf = ConflictologyModel(
        targets=["y1"], window_months=6, partition_dict=_PARTITION, loa="pgm", n_samples=8
    )
    mix = MixtureBaseline(
        targets=["y1"], window_months=6, lambda_mix=0.5, n_samples=8,
        partition_dict=_PARTITION, loa="pgm",
    )
    assert conf.seed == DEFAULT_SEED
    assert mix.seed == DEFAULT_SEED
