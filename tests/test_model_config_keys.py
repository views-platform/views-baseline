"""Each catalogued model declares the config keys it takes, on its own class (ADR-025, #211).

`CONFIG_KEYS` is what the gate requires and, once #212 lands, what the catalog passes to
the constructor (beyond `targets`, `partition_dict` and `loa`). Checks:
- it equals the gate's `ALGORITHM_GENOMES` entry, keys and order;
- it is declared in the class's own body, so a subclass cannot inherit a list that is
  wrong for it;
- it equals the constructor's own parameters (other than the universal three), defaulted
  or not: a key the constructor does not take would fail at construction, and a parameter
  missing from the keys could never be set from a config.
"""

import importlib
import inspect

import pytest

from views_baseline.infrastructure.reproducibility_gate import ReproducibilityGate
from views_baseline.model.catalog import BaselineModelCatalog

_UNIVERSAL = {"self", "targets", "partition_dict", "loa"}
_NAMES = BaselineModelCatalog(config={}, partition_dict={}, loa="pgm").list_models()


def _class(name):
    for package in ("distributional", "point"):
        module = importlib.import_module(f"views_baseline.model.models.{package}")
        if hasattr(module, name):
            return getattr(module, name)
    raise AssertionError(f"{name} is catalogued but not exported from model.models")


def test_every_catalogued_model_is_checked():
    assert len(_NAMES) >= 16, f"found only {_NAMES}: the catalog lookup is broken"


@pytest.mark.parametrize("name", _NAMES)
def test_config_keys_equal_the_gate_entry(name):
    assert list(_class(name).CONFIG_KEYS) == ReproducibilityGate.Config.ALGORITHM_GENOMES[name]


@pytest.mark.parametrize("name", _NAMES)
def test_config_keys_are_declared_on_the_class_itself(name):
    cls = _class(name)
    declared = "CONFIG_KEYS" in vars(cls)
    assert declared, f"{name} inherits CONFIG_KEYS; declare it in the class body (ADR-025)."
    assert isinstance(cls.CONFIG_KEYS, tuple), f"{name}: CONFIG_KEYS must be a tuple (immutable)."


@pytest.mark.parametrize("name", _NAMES)
def test_config_keys_equal_the_constructor_parameters(name):
    cls = _class(name)
    params = set(inspect.signature(cls.__init__).parameters) - _UNIVERSAL
    keys = set(cls.CONFIG_KEYS)
    assert keys == params, (
        f"{name}: keys not taken by the constructor {sorted(keys - params)}; "
        f"constructor parameters missing from CONFIG_KEYS {sorted(params - keys)}"
    )
    assert len(cls.CONFIG_KEYS) == len(keys), f"{name}: CONFIG_KEYS has a duplicate"
