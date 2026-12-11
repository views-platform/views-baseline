import pytest
from conftest import model_test_config

from views_baseline.model.catalog import BaselineModelCatalog
from views_baseline.model.protocol import BaselineModel, DistributionalBaselineModel
from views_baseline.model.registry import MODELS

# Every registered model (#213, ADR-025). Point and distributional are told apart by the
# package the class lives in, not by its `distributional` attribute, which is what the
# protocol tests below check.
_POINT = [cls.__name__ for cls in MODELS
          if cls.__module__.startswith("views_baseline.model.models.point")]
_DISTRIBUTIONAL = [cls.__name__ for cls in MODELS
                   if cls.__module__.startswith("views_baseline.model.models.distributional")]


def _build(name):
    catalog = BaselineModelCatalog(config=model_test_config(name),
                                   partition_dict={"test": (493, 540)}, loa="pgm")
    return catalog.get_model(name)


def test_every_registered_model_is_point_or_distributional():
    # Sanity floors against an empty or mis-split registry; the exact set of models is pinned
    # in test_reproducibility_gate.py (EXPECTED_GENOMES).
    assert len(_POINT) >= 3 and len(_DISTRIBUTIONAL) >= 13, (_POINT, _DISTRIBUTIONAL)
    assert len(_POINT) + len(_DISTRIBUTIONAL) == len(MODELS), "a model outside both packages"


@pytest.mark.parametrize("name", _POINT + _DISTRIBUTIONAL)
def test_model_satisfies_baseline_protocol(name):
    assert isinstance(_build(name), BaselineModel)


@pytest.mark.parametrize("name", _DISTRIBUTIONAL)
def test_distributional_models_satisfy_distributional_protocol(name):
    model = _build(name)
    assert isinstance(model, DistributionalBaselineModel)
    # isinstance on a runtime-checkable Protocol only checks the attribute EXISTS; pin its value.
    assert model.distributional is True


@pytest.mark.parametrize("name", _POINT)
def test_non_distributional_models_reject_distributional_protocol(name):
    assert not isinstance(_build(name), DistributionalBaselineModel)
