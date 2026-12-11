"""`model/registry.py` is the one list the catalog and the gate read (ADR-025, #212)."""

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
    assert registry.GENOMES == {cls.__name__: list(cls.CONFIG_KEYS) for cls in registry.MODELS}


def test_the_catalog_builds_the_registered_class_with_its_config_keys():
    """Every model is built one way: its class, the universal three, and its CONFIG_KEYS read
    from the config. Each key's value reaches the instance unchanged (checked for all 16 on
    2026-12-11; every model stores its keys under the same names)."""
    config = {"regression_targets": ["y"], "window_months": 6, "n_samples": 16,
              "lambda_mix": 0.25, "bandwidth": 1.5, "alpha": 0.4, "country_column": "c_id",
              "pool_by": "map", "radius": 2, "backtest_cutoffs": 2, "backtest_horizon": 6,
              "stability_refits": True, "dolls": ["cell", "near", "country", "map"],
              "seed": 7919}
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
            assert getattr(model, key, None) == c[key], (
                f"{name}.{key} is {getattr(model, key, None)!r}, config gave {c[key]!r}"
            )
