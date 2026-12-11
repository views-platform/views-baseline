# Class Intent Contract: BaselineModelCatalog

**Date:** 2026-03-13
**Owner:** Project maintainers
**Status:** Active
**Related ADRs:** ADR-001, ADR-006, ADR-009, ADR-025 (one model registry; updated 2026-12-11, epic #209)

---

## Purpose

`BaselineModelCatalog` is a factory that translates a flat configuration dictionary into a fully instantiated (but unfitted) baseline model object. It builds every model the same way from the one explicit list in `model/registry.py` (ADR-025), and checks that the model's required configuration keys (its `CONFIG_KEYS`) are present before instantiation. It holds no list of models of its own. This separates the concerns of "which model to build" from both the model classes themselves and the manager that drives the training pipeline.

---

## Non-Goals

- Does not fit any model. The returned object is always unfitted.
- Does not own the model lifecycle (training, evaluation, forecasting). That is `BaselineForecastingModelManager`'s responsibility.
- Does not validate the semantic correctness of config values (e.g., whether `months` is positive). It validates only key presence, not value validity.
- Does not cache or reuse model instances between calls.

---

## Responsibilities and Guarantees

- **`__init__(config, partition_dict, loa)`**: Stores all three arguments.
- **`get_model(model_name)`**:
  1. Finds the class named `model_name` in `registry.MODELS`; raises `ValueError` listing the available names if there is none.
  2. Raises `ValueError` listing all missing required keys if any key in the class's `CONFIG_KEYS` is absent from `self.config`.
  3. Returns `cls(targets=self.targets, partition_dict=..., loa=..., **{k: self.config[k] for k in cls.CONFIG_KEYS})`. No defaults are applied; every model is built this one way.
- **`list_models()`**: The names of `registry.MODELS`, in that order.
- **`MODEL_GENOMES`**: Class attribute; the same object as `registry.GENOMES` and `ReproducibilityGate.Config.ALGORITHM_GENOMES`, mapping each model name to its `CONFIG_KEYS` as a list. All model-specific parameters must be declared in the model's `config_hyperparameters.py` in views-models.

**Required keys per model:** each model class's `CONFIG_KEYS` (see that model's CIC). The full table is pinned in `tests/test_reproducibility_gate.py` (`EXPECTED_GENOMES`).

---

## Inputs and Assumptions

| Parameter | Type | Notes |
|---|---|---|
| `config` | `dict` | Must contain `"regression_targets"` (List[str]) for all models — read once in `__init__` as `self.targets`. Model-specific keys per `MODEL_GENOMES`, read lazily in `get_model()`. |
| `partition_dict` | `dict` | Passed directly to each model constructor. Must contain `"test"` key. |
| `loa` | `str` | Level-of-analysis string. Passed directly to each model constructor. |

The catalog stores a reference to `config` (not a copy). Mutations to `config` after catalog construction will be visible in subsequent `get_model()` calls.

---

## Outputs and Side Effects

- **`get_model()`**: Returns an unfitted model instance. Raises `ValueError` on validation failure. No side effects.
- **`list_models()`**: Returns `list[str]`. No side effects.
- No logging. No I/O.

---

## Failure Modes and Loudness

| Failure | Loudness | Notes |
|---|---|---|
| Unknown `model_name` | `ValueError` with message listing available names | `"Model '{model_name}' is not in the catalog. Available: ..."` |
| Required config key missing | `ValueError` listing missing keys | `"Model '{model_name}' requires config keys {missing} but they are missing"` |
| `config` missing `"regression_targets"` | `KeyError` at **construction**, not at `get_model()` | Declared in `CORE_GENOME` since #85, so a pipeline run fails earlier and louder at `audit_manifest`. A direct caller that skips the gate still gets a `KeyError` — now from `__init__`, where the key is read, rather than from inside a factory method. |
| `partition_dict` missing `"test"` | Deferred to model | Not validated in catalog; surfaces when the model calls `partition_dict["test"]`. |

---

## Boundaries and Interactions

- **Imports:** only `MODELS` and `GENOMES` from `views_baseline.model.registry` (ADR-025). It does not import the gate or any model class directly; `tests/test_falsification_reorg_principles.py::test_ocp_catalog_does_not_hardcode_model_registry` enforces that.
- **Imported by:** `BaselineForecastingModelManager._setup_model_and_data()`.
- **No external runtime dependencies** beyond the registered model classes.
- Every config key maps to the constructor parameter of the same name (`tests/test_model_config_keys.py`).

---

## Examples of Correct Usage

```python
from views_baseline.model.catalog import BaselineModelCatalog

partition_dict = {"test": (493, 528)}

# ZeroModel — no model-specific keys required
config = {"regression_targets": ["y1", "y2"]}
catalog = BaselineModelCatalog(config=config, partition_dict=partition_dict, loa="pg_id")
model = catalog.get_model("ZeroModel")

# AverageModel — requires "window_months"
config = {"regression_targets": ["y1", "y2"], "window_months": 6}
catalog = BaselineModelCatalog(config=config, partition_dict=partition_dict, loa="pg_id")
model = catalog.get_model("AverageModel")
assert model.window_months == 6

# MixtureBaseline — all model-specific params required
config = {"regression_targets": ["y1"], "window_months": 18, "lambda_mix": 0.05,
          "n_samples": 256, "seed": 42}
catalog = BaselineModelCatalog(config=config, partition_dict=partition_dict, loa="pg_id")
model = catalog.get_model("MixtureBaseline")
assert model.window_months == 18
assert model.lambda_mix == 0.05

# List available models
names = catalog.list_models()
assert "ConflictologyModel" in names
```

---

## Examples of Incorrect Usage

```python
# Unknown model name
catalog.get_model("BayesianModel")
# ValueError: "Model 'BayesianModel' is not in the catalog. Available: ..."

# Missing required key for AverageModel
config = {"regression_targets": ["y1"]}  # no "window_months"
catalog = BaselineModelCatalog(config=config, partition_dict=partition_dict, loa="pg_id")
catalog.get_model("AverageModel")
# ValueError: "Model 'AverageModel' requires config keys ['window_months'] but they are missing"

# Missing "regression_targets" — now fails at CONSTRUCTION, not inside a factory
config = {"window_months": 6}
BaselineModelCatalog(config=config, partition_dict=partition_dict, loa="pg_id")
# KeyError: 'regression_targets' from __init__
# (In a pipeline run this never gets that far: `regression_targets` is in CORE_GENOME,
#  so audit_manifest raises MissingHyperparameterError naming the key first.)

# Mutating config after construction still affects MODEL-SPECIFIC keys, which are read
# lazily in get_model() — but NO LONGER affects targets, which are copied in __init__.
config = {"regression_targets": ["y1"], "window_months": 6}
catalog = BaselineModelCatalog(config=config, partition_dict=partition_dict, loa="pg_id")
config["regression_targets"] = []      # no longer visible to the catalog
config["window_months"] = 999          # still visible
model = catalog.get_model("AverageModel")
assert model.targets == ["y1"]         # copied at construction (#85)
assert model.window_months == 999      # read at get_model() time
```

---

## Test Alignment

Files: `tests/test_catalog.py` and `tests/test_baseline.py` (the `list_models` coverage)

| Test | File | What it verifies |
|---|---|---|
| `test_catalog_lists_all_models` | `test_catalog.py` | `list_models()` includes the expected names. |
| `test_catalog_forwards_all_config_params` | `test_catalog.py` | For every registered model, each config-supplied constructor parameter arrives with its value. |
| `test_the_catalog_lists_exactly_the_registry_in_its_order` and others | `test_registry.py` | The catalog lists, builds and drops exactly what the registry holds; gate and catalog share `registry.GENOMES`. |
| `test_ocp_catalog_does_not_hardcode_model_registry` | `test_falsification_reorg_principles.py` | `catalog.py` imports only the registry and names no model. |
| `test_catalog_returns_zero_model` | `test_catalog.py` | `get_model("ZeroModel")` returns correct type; `targets`, `partition_dict`, `loa` are wired correctly. |
| `test_catalog_returns_locf_model` | `test_catalog.py` | Same structural check for `LocfModel`. |
| `test_catalog_returns_average_model` | `test_catalog.py` | `window_months` wired from `config["window_months"]`. |
| `test_catalog_returns_conflictology_model` | `test_catalog.py` | `window_months` wired from `config["window_months"]`. |
| `test_catalog_raises_for_unknown_model` | `test_catalog.py` | `ValueError` with model name in message. |
| `test_catalog_returns_mixture_model` | `test_catalog.py` | All three required params correctly wired from config. |
| `test_catalog_missing_n_samples_for_conflictology_raises` | `test_catalog.py` | `ValueError` when `n_samples` missing for `ConflictologyModel`. |
| `test_catalog_missing_keys_for_mixture_raises` | `test_catalog.py` | `ValueError` when `window_months` missing for `MixtureBaseline`. |
| `test_catalog_get_zero_model` | `test_baseline.py` | `get_model("ZeroModel")` returns `ZeroModel` instance. |
| `test_catalog_get_average_model` | `test_baseline.py` | `window_months` wired from `config["window_months"]`. |
| `test_catalog_unknown_model_raises` | `test_baseline.py` | Error message contains the unknown name. |
| `test_catalog_missing_required_key_raises` | `test_baseline.py` | `"window_months"` appears in error message when missing for `AverageModel`. |

---

## Evolution Notes

- To add a new model, follow ADR-012: give the class `CONFIG_KEYS`, export it, and add it to `registry.MODELS`. The catalog needs no change (ADR-025, 2026-12-11). Before that, each model needed a `MODEL_GENOMES` entry, a `self.models` entry and a `_get_*` factory.
- ~~If `"targets"` should also be validated…~~ **Done (#85):** `regression_targets` and `level` are declared in `CORE_GENOME`, so both are audited by `audit_manifest` before the catalog is constructed.

---

## Known Deviations

- ~~The `"targets"` key is universally required … surfaces as a `KeyError` inside the factory method~~ — **resolved 2026-09-09 (#85).** This deviation was recorded in April 2026 and was the shape of the August outage: pipeline-core retired the key, the catalog kept reading it, and the failure was the predicted opaque `KeyError`. Now `regression_targets` is in `CORE_GENOME` and is read once in `__init__`.
- The catalog stores a reference to `config`, not a copy, so post-construction mutations still affect the **model-specific** keys read lazily in `get_model()`. The target list is no longer affected: `self.targets = list(config["regression_targets"])` copies at construction (#85). This is a partial, not a full, fix — noted rather than extended, since no caller mutates a config mid-construction today.
