"""The one list of catalogued baseline models (ADR-025).

To add a model: give its class `CONFIG_KEYS` (the config keys its constructor takes beyond
`targets`, `partition_dict` and `loa`), export it from its package, and add it to `MODELS`
below. The catalog builds it from this list, and the reproducibility gate reads its keys
from here. The order of `MODELS` is the order of `BaselineModelCatalog.list_models()`.

This module imports only the model packages; model classes must not import it (ADR-002).
"""

from views_baseline.model.models.distributional import (
    ConflictologyModel,
    EmpiricalKDEMixtureConflictology,
    InterpolatedQuantileConflictology,
    KDEConflictology,
    MatryoshkaConflictology,
    MixtureBaseline,
    NeighbourhoodConflictology,
    ParametricConflictology,
    ParametricHurdleConflictology,
    PooledConflictology,
    RollingConflictology,
    RollingNeighbourhoodConflictology,
    RollingPooledConflictology,
)
from views_baseline.model.models.point import AverageModel, LocfModel, ZeroModel

MODELS = (
    ZeroModel,
    LocfModel,
    AverageModel,
    ConflictologyModel,
    MixtureBaseline,
    ParametricConflictology,
    ParametricHurdleConflictology,
    InterpolatedQuantileConflictology,
    KDEConflictology,
    EmpiricalKDEMixtureConflictology,
    RollingConflictology,
    PooledConflictology,
    RollingPooledConflictology,
    NeighbourhoodConflictology,
    RollingNeighbourhoodConflictology,
    MatryoshkaConflictology,
)

# The config keys each model requires beyond CORE_GENOME, by model name. The gate audits
# against this (`ReproducibilityGate.Config.ALGORITHM_GENOMES` is this object).
GENOMES = {cls.__name__: list(cls.CONFIG_KEYS) for cls in MODELS}
