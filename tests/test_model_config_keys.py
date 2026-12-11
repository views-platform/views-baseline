"""Each catalogued model declares the config keys it takes, on its own class (ADR-025, #211).

`CONFIG_KEYS` is what the gate requires and what the catalog passes to the constructor
(beyond `targets`, `partition_dict` and `loa`); since #212 the gate's table is derived from it.
The keys themselves are pinned in `tests/test_reproducibility_gate.py` (`EXPECTED_GENOMES`).
Checks here:
- every class exported from `model.models` is in `registry.MODELS`, and the reverse;
- it is declared in the class's own body, so a subclass cannot inherit a list that is
  wrong for it;
- it equals the constructor's own parameters (other than the universal three), defaulted
  or not: a key the constructor does not take would fail at construction, and a parameter
  missing from the keys could never be set from a config.
"""

import importlib
import inspect

import pytest

from views_baseline.model.registry import MODELS

_UNIVERSAL = {"self", "targets", "partition_dict", "loa"}
_CLASSES = {cls.__name__: cls for cls in MODELS}
_NAMES = list(_CLASSES)


def test_every_exported_model_class_is_registered():
    """A class exported from model.models but missing from registry.MODELS would be
    importable yet unreachable through the catalog (ADR-025, #213)."""
    exported = set()
    for package in ("point", "distributional"):
        exported |= set(importlib.import_module(f"views_baseline.model.models.{package}").__all__)
    assert exported == set(_NAMES), (
        f"exported but not registered: {sorted(exported - set(_NAMES))}; "
        f"registered but not exported: {sorted(set(_NAMES) - exported)}"
    )


def test_every_catalogued_model_is_checked():
    assert len(_NAMES) >= 16, f"found only {_NAMES}: registry.MODELS looks empty"


@pytest.mark.parametrize("name", _NAMES)
def test_config_keys_are_declared_on_the_class_itself(name):
    cls = _CLASSES[name]
    declared = "CONFIG_KEYS" in vars(cls)
    assert declared, f"{name} inherits CONFIG_KEYS; declare it in the class body (ADR-025)."
    assert isinstance(cls.CONFIG_KEYS, tuple), f"{name}: CONFIG_KEYS must be a tuple (immutable)."


@pytest.mark.parametrize("name", _NAMES)
def test_config_keys_equal_the_constructor_parameters(name):
    cls = _CLASSES[name]
    params = set(inspect.signature(cls.__init__).parameters) - _UNIVERSAL
    keys = set(cls.CONFIG_KEYS)
    assert keys == params, (
        f"{name}: keys not taken by the constructor {sorted(keys - params)}; "
        f"constructor parameters missing from CONFIG_KEYS {sorted(params - keys)}"
    )
    assert len(cls.CONFIG_KEYS) == len(keys), f"{name}: CONFIG_KEYS has a duplicate"
