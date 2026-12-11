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

> **Superseded in part by ADR-025 (2026-12-11, epic #209).** The ~10-model threshold below is answered: the catalog had 16 models, and the registries are merged into one explicit list (`model/registry.py`) with `CONFIG_KEYS` on each class. The checklist below is rewritten when that work lands (#214).

> **Rewritten 2026-12-07 (#207)** to the current layout. The original steps named
> `model/baseline.py` and `model/helpers.py`, which the epic #47 reorg split up. The steps
> below are the files the most recent addition (NeighbourhoodConflictology, #178/#183)
> actually touched.

**Adding a new baseline model requires changes to all of the following files, in order:**

### Step 1: Define the model class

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
- Constructor: `targets`, `partition_dict`, `loa`, plus the model's own keys. `seed` defaults to
  `DEFAULT_SEED` from `model/defaults.py` for direct construction; the config path makes it
  required, through the genome (Step 3) and a strict read in the catalog (Step 4) (ADR-021).
- Never import `views_pipeline_core` (ADR-013; `tests/test_pipeline_core_boundary.py` fails).

### Step 2: Export it

**File:** `views_baseline/model/models/point/__init__.py` or
`views_baseline/model/models/distributional/__init__.py`.

### Step 3: Declare its required config keys

**File:** `views_baseline/infrastructure/reproducibility_gate.py`,
`ReproducibilityGate.Config.ALGORITHM_GENOMES` (the catalog's `MODEL_GENOMES` is the same
object). List every key beyond `CORE_GENOME`. A stochastic model includes `seed`; a
parametric-family model also `family` and `transform` (ADR-022).

### Step 4: Register it in the catalog

**File:** `views_baseline/model/catalog.py`

1. Import the class.
2. Add a factory `_get_<name>()` that reads each config key with `self.config[...]`, no
   defaults.
3. Add the name → factory entry to `self.models` in `__init__`.

### Step 5: Tests

- **Its own file**, `tests/test_<name>.py`: fit/predict behaviour, reproducibility under a seed,
  failure modes, and an anchor to an existing model where one exists.
- **Lists checked against the catalog**, which fail if the model is missing:
  - `tests/test_protocol.py` (`_POINT_MODELS` / `_DISTRIBUTIONAL_MODELS`);
  - `tests/test_dual_input.py` (`_MODELS`, or `_LEFT_OUT` with a written reason);
  - `tests/test_config_conformance.py` (a real merged config from views-models).
- **Hand-written expected sets**, which fail until you add the name: `tests/test_reproducibility_gate.py`
  (`test_algorithm_genomes_covers_all_catalog_models`) and `tests/test_baseline.py`
  (`test_catalog_list_models`).
- **Automatic:** `tests/test_falsification_seed_wiring.py` finds every catalogued class that takes
  a `seed`, and checks its genome, the catalog's forwarding and its draws. If the model needs a
  key the shared config lacks, add it to `_EXTRA`.
- `tests/test_catalog.py`: missing required keys raise `ValueError`.

### Step 6: Documentation

- `docs/CICs/<Name>.md` (ADR-006) and its line in `docs/CICs/README.md`
  (`docs/validate_docs.sh` checks that README entries resolve).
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
- Partial registration is detectable: since 2026-12-07 (#207) a catalogued model missing from the shared test lists fails the suite (Step 5).
- The checklist makes code review more systematic — reviewers can verify each step.

### Negative

- 7 files must be touched for a new model. This is inherent complexity, not accidental — but it is a non-trivial onboarding cost.
- The checklist must be maintained. If a new file is added to the registration path (e.g., a validation schema), this ADR must be updated.

---

## Implementation Notes

The table that stood here (written for the original seven models and the file
`model/baseline.py`) was removed on 2026-12-07 (#207). Which models exist is now checked by tests
against the catalog (Step 5), not tracked by hand.

---

## Validation & Monitoring

- Since 2026-12-07 (#207) the shared test lists are checked against the catalog (Step 5), so a
  model left out of one fails the suite. The genome table, the catalog and the conformance
  fixtures were already cross-checked.
- Code review should still verify that a PR adding a model touches every file in Steps 1–6.

---

## Open Questions

- ~~Should there be a CI check that verifies all classes in `baseline.py` are registered in `catalog.py`?~~ Answered 2026-12-07 (#207) from the other side: the shared test lists are checked against the catalog. A class that is exported but never catalogued is still not detected.
- Should `MODEL_GENOMES` be co-located with the model classes (e.g., as a class attribute) rather than centralized in the catalog?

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
- `views_baseline/model/catalog.py` — catalog registration
- `tests/test_baseline.py`, `tests/test_catalog.py`, `tests/test_protocol.py` — test suites
