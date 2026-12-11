"""`model/registry.py` is the one list the catalog and the gate read (ADR-025, #212)."""

import pytest

from views_baseline.infrastructure.reproducibility_gate import ReproducibilityGate
from views_baseline.model import registry
from views_baseline.model.catalog import BaselineModelCatalog


def test_each_model_is_listed_once():
    names = [cls.__name__ for cls in registry.MODELS]
    twice = sorted({n for n in names if names.count(n) > 1})
    assert not twice, f"listed twice: {twice}"


def test_the_catalog_lists_exactly_the_registry_in_its_order():
    catalog = BaselineModelCatalog(config={}, partition_dict={}, loa="pgm")
    assert catalog.list_models() == [cls.__name__ for cls in registry.MODELS]


def test_the_gate_and_the_catalog_read_the_registry_genomes():
    assert ReproducibilityGate.Config.ALGORITHM_GENOMES is registry.GENOMES
    assert BaselineModelCatalog.MODEL_GENOMES is registry.GENOMES


def test_the_catalog_builds_the_registered_class_with_its_config_keys():
    """Every model is built one way: its class, the universal three, and its CONFIG_KEYS read
    from the config. Each key's value reaches the instance unchanged (checked for all 16 on
    2026-12-11; every model stores its keys under the same names)."""
    config = {"regression_targets": ["y"], "window_months": 6, "n_samples": 16,
              "lambda_mix": 0.25, "bandwidth": 1.5, "alpha": 0.4, "country_column": "c_id",
              "pool_by": "map", "radius": 2, "backtest_cutoffs": 2, "backtest_horizon": 6,
              "stability_refits": True, "dolls": ["cell", "near", "country", "map"],
              "seed": 7919}
    # ParametricConflictology's count families allow only transform="none", which is also its
    # constructor default, so a dropped `transform` cannot show here; the pin in
    # test_reproducibility_gate.py and the constructor-parameter test cover its declaration.
    extra = {"ParametricConflictology": {"family": "nb", "transform": "none"},
             "ParametricHurdleConflictology": {"family": "lognormal", "transform": "log1p"}}
    for cls in registry.MODELS:
        name = cls.__name__
        model = BaselineModelCatalog(config={**config, **extra.get(name, {})},
                                     partition_dict={"test": (493, 540)},
                                     loa="pgm").get_model(name)
        assert type(model) is cls, f"{name}: built {type(model).__name__}"
        c = {**config, **extra.get(name, {})}
        for key in cls.CONFIG_KEYS:
            got = getattr(model, key, None)
            assert got == c[key] and type(got) is type(c[key]), (
                f"{name}.{key} is {got!r}, config gave {c[key]!r}"
            )


def test_a_model_added_to_the_registry_is_listed_and_built_by_the_catalog(monkeypatch):
    """The catalog holds no list of its own: a class added to the registry is listed and
    built with its keys, and one taken out is no longer available (ADR-025)."""
    from views_baseline.model import catalog as catalog_module

    class NewModel:
        CONFIG_KEYS = ("window_months",)

        def __init__(self, targets, partition_dict, loa, window_months):
            self.window_months = window_months

    monkeypatch.setattr(catalog_module, "MODELS", (NewModel,))
    catalog = BaselineModelCatalog(config={"regression_targets": ["y"], "window_months": 4},
                                   partition_dict={"test": (493, 540)}, loa="pgm")
    assert catalog.list_models() == ["NewModel"]
    assert catalog.get_model("NewModel").window_months == 4
    with pytest.raises(ValueError, match="not in the catalog"):
        catalog.get_model("ZeroModel")
