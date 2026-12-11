# ADR-012: Model Addition Protocol and Catalog Registration

**Status:** Accepted
**Date:** 2026-03-13
**Deciders:** Project maintainers

---

## Context

Adding a new baseline model to views-baseline requires coordinated changes across multiple files. There is no single document that enumerates all the touch points. Contributors have had to reverse-engineer the registration path by reading existing model implementations.

This is error-prone: a model that is defined in `baseline.py` but not registered in `catalog.py` will be importable but invisible to the pipeline. A model registered in the catalog but missing from the test parametrization will have no automated coverage. The protocol tests will not catch it unless the parametrize list is updated.

This ADR serves as the authoritative checklist for adding a new model.

---

## Decision

> **Rewritten 2026-12-11 for ADR-025 (epic #209).** The ~10-model threshold below
> (Alternative B) is answered: models are registered in one explicit list,
> `model/registry.py`, and each class declares its config keys. The steps below replace the
> 2026-12-07 version, which still listed a catalog dispatch entry, a `_get_*` factory and a
> genome table entry.

**Adding a new baseline model takes these steps, in order:**

### Step 1: Define the model class, with its config keys

**File:** `views_baseline/model/models/point/<name>.py` or
`views_baseline/model/models/distributional/<name>.py` (one model per file; a model with
several parts gets its own package, as `matryoshka/` does).

- `fit(self, df)` and `predict(self, df, sequence_number: int, output_length: int)`, where `df`
  is a `pd.DataFrame` or a `FeatureFrame` (ADR-019). Read the input through
  `model/frames/input.py` (`to_feature_frame`, `panel`, `to_level`).
- `predict()` returns `dict[str, PredictionFrame]` (ADR-017): `(N, 1)` for point models,
  `(N, n_samples)` for distributional ones.
  - **Point models:** build it with `build_prediction_frame()` from `model/frames/output.py`.
  - **Distributional models:** set `distributional = True` and build it with
    `sample_prediction_grid(..., draw_cell)` from `model/frames/output.py`, which keeps the
    entity → time → target RNG order (ADR-011) and fails on an empty entity set. A model that
    draws blocks of cells keeps that order itself.
- Get the train/test boundary from `model/grid.py` (`train_test_boundary`).
- Constructor: `targets`, `partition_dict`, `loa`, plus the model's own keys, by name. Store each
  key on the instance under the same attribute name (`self.window_months = window_months`); the
  catalog tests read it back.
- **Declare `CONFIG_KEYS: tuple[str, ...]`** in the class body: exactly the constructor's
  parameters beyond `targets`, `partition_dict` and `loa` (ADR-025). A subclass declares its
  own; it does not inherit it. A stochastic model includes `seed` and defaults it to
  `DEFAULT_SEED` from `model/defaults.py` for direct construction; the config path still
  requires it (ADR-021). A parametric-family model also lists `family` and `transform`
  (ADR-022). Explain the keys in a comment above it.
- Never import `views_pipeline_core` (ADR-013; `tests/test_pipeline_core_boundary.py`).

### Step 2: Export it and register it

1. Export the class from `views_baseline/model/models/point/__init__.py` or
   `.../distributional/__init__.py` (import and `__all__`).
2. Add it to `MODELS` in `views_baseline/model/registry.py`. That one line makes the catalog
   list and build it, and the gate require its keys. Nothing else in `catalog.py` or
   `reproducibility_gate.py` changes.

### Step 3: Tests

- **Its own file**, `tests/test_<name>.py`: fit/predict behaviour, reproducibility under a seed,
  failure modes, and an anchor to an existing model where one exists.
- **The one hand-written pin:** add the model and its keys, in order, to `EXPECTED_GENOMES` in
  `tests/test_reproducibility_gate.py`. It fails until you do, naming the model.
- **A real config:** add the model's merged views-models config to `MERGED_CONFIGS` in
  `tests/test_config_conformance.py`. It fails until you do.
- **A new config key** (one no model had before) also needs a valid value in `tests/conftest.py`
  (`MODEL_TEST_CONFIG`, or `MODEL_TEST_EXTRA` if only this model takes it), in the config of
  `test_catalog_forwards_all_config_params` in `tests/test_catalog.py`, and in the config of
  `test_the_catalog_builds_the_registered_class_with_its_config_keys` in `tests/test_registry.py`.
  Each fails loudly, naming the key.
- **Automatic, no edit** (when the model's keys already exist): the protocol,
  DataFrame-vs-FeatureFrame, seed-wiring, config-key, registry and catalog-forwarding tests read
  `registry.MODELS` and pick the model up. A model
  that cannot run on the small test frames may be left out of the DataFrame-vs-FeatureFrame
  test only through `_LEFT_OUT` in `tests/test_dual_input.py`, with the reason written there.

### Step 4: Documentation

- `docs/CICs/<Name>.md` (ADR-006), including its `CONFIG_KEYS`, and its line in
  `docs/CICs/README.md` (`docs/validate_docs.sh` checks that README entries resolve).
- `README.md`: the model list.
- ADR-001 (ontology) if it adds or changes a category; ADR-004 (stability class).

---

## Rationale

- A checklist reduces the risk of partial registration (model exists but is unreachable via the catalog, or reachable but untested).
- The ordering (define → register → test → document) matches the natural development flow and ensures each step can be verified before moving to the next.
- Requiring protocol tests ensures that new models satisfy the structural contract the manager relies on (every model returns `dict[str, PredictionFrame]`).

---

## Considered Alternatives

### Alternative A: Auto-discovery via metaclass or decorator

Automatically register models by scanning `baseline.py` for classes that implement the protocol.

- **Pros:** No manual registration step; impossible to forget.
- **Cons:** Implicit magic; harder to debug; `MODEL_GENOMES` (required config keys) cannot be inferred from the class alone; violates ADR-003 (inference over declaration).
- **Reason for rejection:** The manual checklist is 7 steps for an infrequent operation. The explicitness cost is low and the debuggability benefit is high.

### Alternative B: Single-file model registration

Define the model, its genome, and its factory in one file.

- **Pros:** All registration info co-located.
- **Cons:** Would require restructuring the existing `catalog.py` / `baseline.py` split. Not worth the churn for the current 5-model catalog.
- **Reason for rejection:** Current structure works. Revisit if the catalog grows past ~10 models.

---

## Consequences

### Positive

- New contributors have a clear, ordered checklist.
- Partial registration is detectable: an exported but unregistered class, or the reverse, fails `tests/test_model_config_keys.py`; a model missing from the pin fails `test_reproducibility_gate.py` (ADR-025).
- The checklist makes code review more systematic — reviewers can verify each step.

### Negative

- Since ADR-025 a new model with existing keys touches its own file, its package `__init__`, one line in `model/registry.py`, two test fixtures (the pin and the conformance config), its own tests and its docs. A new config key adds three test-config values.
- The checklist must be maintained. If a new file is added to the registration path (e.g., a validation schema), this ADR must be updated.

---

## Implementation Notes

Since ADR-025 (2026-12-11), which models exist is defined by `registry.MODELS` and checked
against the hand-written `EXPECTED_GENOMES` pin; the tests that read the registry cover every
model without a per-model edit.

---

## Validation & Monitoring

- Since ADR-025 (2026-12-11) the tests read `registry.MODELS`; a model exported but not
  registered, or registered but not exported, fails `tests/test_model_config_keys.py`.
- Code review should still verify that a PR adding a model does every step above.

---

## Open Questions

- ~~Should there be a CI check that verifies all classes in `baseline.py` are registered in `catalog.py`?~~ Answered 2026-12-07 (#207) from the other side, and fully on 2026-12-11 (ADR-025): an exported class that is not in `registry.MODELS` fails `tests/test_model_config_keys.py`.
- ~~Should `MODEL_GENOMES` be co-located with the model classes (e.g., as a class attribute)?~~ Answered 2026-12-11 (ADR-025): yes, as `CONFIG_KEYS`.

---

## References

- ADR-001: Ontology of the Repository
- ADR-002: Topology and Dependency Rules (lazy import mandate)
- ADR-003: Authority of Declarations over Inference (MODEL_GENOMES validation)
- ADR-004: Rules for Evaluation and Stability (stability classification)
- ADR-006: Intent Contracts for Non-Trivial Classes (CIC requirement)
- ADR-011: RNG Determinism Contract (iteration order for distributional models)
- `views_baseline/model/models/{point,distributional}/` — model definitions
- `views_baseline/infrastructure/reproducibility_gate.py` — `ALGORITHM_GENOMES`
- `views_baseline/model/registry.py` — the one list of models (ADR-025)
- `views_baseline/model/catalog.py` — builds a registered model from a config
- `tests/test_baseline.py`, `tests/test_catalog.py`, `tests/test_protocol.py` — test suites
