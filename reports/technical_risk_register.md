# Technical Risk Register

| Register Info     | Details                              |
|-------------------|--------------------------------------|
| Project           | views-baseline                       |
| Owner             | Project maintainers                  |
| Last Updated      | 2026-12-11                           |
| Total Concerns    | 55                                   |
| Open Concerns     | 13                                   |
| Resolved Concerns | 42 (incl. 2 withdrawn — C-27, C-22)   |
| Last Review       | 2026-12-07 (`review-rr` strategic)    |

---

## Tier Definitions

| Tier | Severity | Description |
|------|----------|-------------|
| 1 | Critical | Silent data corruption or model output correctness risk. Requires immediate attention. |
| 2 | High | Structural fragility that will cause failures under realistic change scenarios. |
| 3 | Medium | Maintainability or coupling issues that increase cost of change. |
| 4 | Low | Code quality concerns that do not affect correctness or reliability. |

Tiers reflect **expected risk** (impact × likelihood), not impact alone. A silent-correctness risk with a low-likelihood trigger can sit at Tier 2 rather than Tier 1 — the narrative should state the impact-vs-likelihood reasoning when it does (see C-05, C-13).

---

## Causal Clusters

Root-cause groupings from the 2026-07-31 strategic review, refreshed 2026-12-07. Most are now resolved; the index
keeps the shared causes visible so a future regression is read against its cluster, not in
isolation.

| Cluster | Root cause | Entries | Status |
|---------|-----------|---------|--------|
| K1 — Frames boundary (DIP/SDP) | Model layer coupled to concrete platform data types; no baseline-owned seam | C-16, C-08, C-31, C-19, C-05, C-18, C-39 | Seam resolved (ADR-019/020). Open: C-39 (manager-side format dispatch can silently bypass the frame path). C-19's registry half resolved via K9 (epic #209) |
| K2 — numpy-port byte-identity (epic #47) | pandas→numpy rewrite risking silent forecast drift + weak guard tests | C-32, C-33, C-34, C-35, C-36, C-37, C-29, C-30 | **Closed** (C-32 moved to Resolved 2026-12-07) |
| K3 — Seed / reproducibility | Seed not wired; determinism-only tests | C-10, C-24, C-25, C-29 | **Closed** (ADR-021, #31); D-07/D-09 resolved; seed tests made genome-independent (#208) |
| K4 — PredictionFrame-as-sampled ecosystem | Platform treats PF as inherently distributional; point models don't fit | C-11, C-13, C-14, C-20 | C-11, C-14 resolved. Open: C-13 (pipeline-core) and C-20 (views-frames), both external |
| K5 — Input-boundary validation | Boundary doesn't validate index order / partition_dict / targets | C-05, C-06, C-07, C-42, C-48 | **Closed except one key.** C-05/C-06/C-07/C-42 all resolved: index validated at the boundary (`resolve_level`), partition dict validated (`train_test_boundary`), `regression_targets`+`level` declared and empty values rejected. Residual: `run_type` read past the gate (C-48) |
| K6 — Cross-references are prose, not assertions | Nothing checks that a path cited by a doc, ADR or register entry still exists — so every rename silently invalidates the artifacts describing it | C-21, C-28, C-40 | No open entries (C-40 resolved 2026-12-07, #207). **Root cause untouched:** still no path check, so a fourth recurrence is possible |
| K8 — Guards authored by the guarded | A guard is written by the author of the thing it guards, against that author's model of failure — so it encodes the same blind spot and cannot fire on it | C-44, C-50, C-52, C-53 | Open. Confirmed again 2026-12-07: clean-context guard audits found 7 survivors in #206 and 5 in #208, all fixed. `/falsify guard` now runs on every PR in the maintainer's Claude sessions; nothing makes it routine for other contributors |
| K7 — Distribution / packaging | Dependency declaration and installability | C-38, C-17, C-41, C-47 | Open: C-47 only (3.12/3.13 not installable; cause is viewser via pipeline-core) |
| K9 — Deferral past its threshold | A deferral tied to a size threshold is not re-examined when the threshold is crossed | C-19, C-55 | C-19 resolved 2026-12-11 by epic #209 (ADR-025), the week the review named it. C-55 open (T4): the shared mutable genome dict, the residual |

---

## Open Concerns

### C-13: No sample-count validation in PredictionFrame concat aggregation

| Field | Value |
|-------|-------|
| ID | C-13 |
| Tier | 2 |
| Source | expert-review (2026-06-02) |
| Trigger | When a future ensemble config lists constituent models with different `n_samples` (e.g., a baseline point model producing `(N, 1)` alongside distributional models producing `(N, 64)`) and uses `aggregation: "concat"` — the ensemble produces `(N, K_total)` where the point model contributes 1/K_total of samples, being statistically ignored while appearing to be included |
| Location | `views_pipeline_core/managers/ensemble/prediction_frame_ensemble.py:78-97` (`_aggregate_prediction_frames` validates `n_rows` and `identifiers` but not `y_pred.shape[1]`) |

`_aggregate_prediction_frames()` performs raw `np.concatenate(axis=1)` for the `concat` method without checking that all constituent PredictionFrames have the same number of samples. A point model PF with shape `(N, 1)` concatenated with three 64-sample PFs produces `(N, 193)` where the point model contributes 0.5% of samples — statistically negligible but appearing as a full ensemble member. Downstream CRPS and calibration metrics are computed on this lopsided distribution, producing valid-looking but misleading results. The `arithmetic_mean` path is accidentally stricter (`np.stack` fails on shape mismatch). The older DataFrame-based `AggregationModule` (`aggregator.py:365-444`) has weighted resampling that handles heterogeneous counts correctly, but PFE lacks this. Currently theoretical — no mixed ensemble exists and baselines serve only as evaluation benchmarks, not ensemble constituents — but the guard should exist regardless.

See also C-11 (related: both concern the PredictionFrame migration's interaction with ensemble infrastructure).

---

### C-20: `views_frames.PredictionFrame` silently accepts zero-sample `(N, 0)` arrays

| Field | Value |
|-------|-------|
| ID | C-20 |
| Tier | 4 |
| Source | pr-review (2026-06-24) |
| Trigger | When any platform code constructs a `PredictionFrame` from a zero-width sample array — e.g. a degenerate `n_samples=0` config reaching a distributional model — `views_frames.PredictionFrame` accepts it (`sample_count == 0`) instead of raising, producing a meaningless empty-sample frame that downstream evaluation/aggregation consumes as if valid |
| Location | External: `views_frames.PredictionFrame` (no sample-count > 0 guard). Mitigated in this repo at `views_baseline/model/frames/output.py` `to_prediction_frames` (raises on `y_pred.shape[1] == 0`); regression test `tests/test_baseline.py::test_conflictology_n_samples_zero_raises` |
| Narrative | The retired `views-pipeline-core` `PredictionFrame` rejected zero-sample arrays ("at least one sample column"); the extracted `views_frames` leaf dropped that validation (confirmed: `PredictionFrame(np.empty((2,0)), idx)` succeeds with `sample_count == 0`). For views-baseline this fail-loud guarantee (ADR-008) is **restored at the single construction seam** `to_prediction_frames`, so the repo's risk is mitigated. The platform-wide gap remains for any other code path that constructs `PredictionFrame` directly. Root-cause fix belongs in `views-frames` (a constructor guard); this entry tracks baseline's interaction and the cross-repo follow-up. |

See also C-13 (the related sample-axis validation gap in PFE concat aggregation) and C-16 (the views-frames migration that surfaced this).

> **Tier lowered to 4 (from 3) — 2026-12-07, `review-rr` strategic.** In this repo the risk is fully mitigated at the single construction seam, with a test. What remains is the views-frames constructor, which belongs to that repo.

---

### C-39: Frame-declared run silently degrades to the pandas path via the `_data_format` `getattr` default

| Field | Value |
|-------|-------|
| ID | C-39 |
| Tier | 2 |
| Source | repo-assimilation (2026-09-09) |
| Trigger | When views-pipeline-core renames, relocates, or stops setting the private `_data_format` attribute on `ForecastingModelManager` (or changes its assignment to run after `_load_source` is first called) — verify that a `data_format: feature_frame` config still takes the `load_frame_cache` branch rather than silently falling through to `read_dataframe` |
| Location | `views_baseline/manager/baseline_manager.py:70` (the `getattr(self, "_data_format", DATA_FORMAT_DATAFRAME)` dispatch), `:53-72` (the docstring that forbids exactly this fallback) |

`_load_source` dispatches the frame-native seam on `getattr(self, "_data_format", DATA_FORMAT_DATAFRAME)`. Its own docstring states the design intent explicitly — *"There is deliberately NO silent `getattr(..., None)` fallback from the frame path back to pandas: a frames-declared config that has lost its cache must fail loud, never silently degrade to a pandas run (pipeline-core register C-214)"* — but the dispatch expression itself is that fallback, entered through a different door. The guarded case is a *missing frame cache* (raised loudly by `_get_cached_frame_path()`); the unguarded case is a *missing or renamed attribute*, where the default silently selects pandas. Because both branches return a valid model input and every downstream model has accepted either shape since ADR-019, the run completes and emits plausible `PredictionFrame`s with no error, no warning, and no log line naming the format actually used — the declared `data_format` is simply not honoured. Likelihood is real rather than theoretical: `_data_format` is an underscore-private member of an external, actively-refactored package (see C-44), and no test would catch the rename because every manager test fakes the attribute (`tests/conftest.py:99-122` constructs via `__new__`).

**Tier rationale (impact vs. likelihood):** the outcome is a silent, unsignalled substitution of the data path — the pandas branch is byte-identical by design today, so the immediate numeric impact is nil, which keeps this off Tier 1. But it defeats a declared contract without any signal and its trigger is a routine upstream refactor, which is precisely Tier 2 structural fragility. Mitigation would be an explicit presence check plus a log line stating the resolved format.

See also C-44 (the private-API coupling that makes the trigger likely), C-09 (the sibling "enforced by convention only" topology gap; resolved 2026-12-07 for the pipeline-core rule, #205). Part of causal cluster **K1 — Frames boundary**.

---

### C-43: Point and distributional models derive their prediction grid from different sources and emit different row orders

| Field | Value |
|-------|-------|
| ID | C-43 |
| Tier | 3 |
| Source | repo-assimilation (2026-09-09) |
| Trigger | When a caller passes a different frame to `predict()` than to `fit()` — e.g. a future forecast path that fits on the training partition and predicts on a trimmed or extended panel, or a sweep that reuses a fitted model across partitions — verify that distributional models still cover the intended entity set, since they ignore the predict frame's entities entirely |
| Location | `views_baseline/model/models/point/locf.py:63-66` and `average.py:66-69`, `zero.py:52-54` (grid from the **predict** frame via `entities_at`) vs. `views_baseline/model/models/distributional/conflictology.py:65-71`, `mixture.py:97-104`, `parametric.py:87-95`, `parametric_hurdle.py:108-115` (grid from **fit-time** `self.entity_ids`); ordering divergence at `views_baseline/model/grid.py:78-91` (first-appearance) vs. `views_baseline/model/frames/pooling.py:109` (`np.unique`, ascending) |

The two model families answer "which entities am I predicting for?" from different places. Point models read the predict frame, select entities present at `train_end` via `entities_at`, and filter against fitted state. Distributional models call `to_level(df)` — deliberately the *lightest* input boundary, taking only the spatial level — and then build the grid from `self.entity_ids` captured during `fit`, so the predict frame's contents have **no influence on the output grid at all**. Today `_setup_model_and_data` hands the identical `df_source` to both calls, so membership agrees and nothing is wrong; the risk is that this equality is an accident of one call site rather than an enforced invariant, and nothing in the code or tests asserts it. A related consequence is already live: the two families order rows differently for the same input (first-appearance vs. ascending entity id), so any downstream consumer that aligns positionally rather than through the `SpatioTemporalIndex` would mis-join point against distributional frames. A third, quieter effect: `sample_prediction_grid`'s `filter_entities(entity_ids, fitted_state, model_name)` call is a structural no-op for all four distributional models, since both arguments derive from the same `window_pool` return — the entity-drop warning that exists on the point path has no counterpart on the sample path.

See also C-05 (the broader "index structure assumed, not validated" family, now mitigated at the boundary) and C-19 (the OCP registry — a new model must independently rediscover which convention to follow).

---

### C-44: Four private views-pipeline-core members are load-bearing, and every test defines them by mock

| Field | Value |
|-------|-------|
| ID | C-44 |
| Tier | 3 |
| Source | repo-assimilation (2026-09-09) |
| Trigger | When views-pipeline-core refactors any underscore-private member of `ForecastingModelManager` — specifically `_data_format`, `_get_cached_frame_path`, `_get_cached_data_path`, or `_resolve_evaluation_sequence_number` — verify views-baseline still runs, because the 449-line manager suite stubs all four and will stay green through the break |
| Location | `views_baseline/manager/baseline_manager.py:70-72` (`_data_format`, `_get_cached_frame_path()`, `_get_cached_data_path()`), `:97` (`_resolve_evaluation_sequence_number`), `:109-141` (`_model_path.get_latest_model_artifact_path`, `_config_manager.add_config`); mocked at `tests/conftest.py:90-122` (`__new__` bypass + `SimpleNamespace`) |

The manager is the single sanctioned coupling point to views-pipeline-core (ADR-013), but the surface it couples to is **private API**: four underscore-prefixed members of the base `ForecastingModelManager`, none of which carry a stability guarantee. This is a normal cost of the template-method integration and is not itself a defect. What makes it a tracked risk is that the coupling is verified against nothing: `make_manager` constructs the manager through `__new__`, bypassing `__init__` entirely, and attaches hand-built `SimpleNamespace` stand-ins for `_model_path`, `_data_loader`, and `_config_manager` plus a fake `_resolve_evaluation_sequence_number`. The mock, not the dependency, therefore defines the contract — a pipeline-core rename would leave the whole manager suite green while production breaks. There is no integration test that instantiates the real base class. (A sentence here said CI could not install pipeline-core, C-38; that is no longer true. Removed 2026-12-07.)

> **Fifth member (2026-11-05, #120/#121).** The manager now also overrides `_evaluate_model_artifact_streaming(eval_type, artifact_name, origin_sink)`. Its failure mode differs from the four above: if pipeline-core renames the hook or changes its signature, nothing breaks. The override just stops being called, pipeline-core's default batch-then-emit shim runs instead, and land-scale evaluation OOMs again (C-54). The `test_streaming_*` tests call the override directly, so they stay green through such a rename. **Check on any pipeline-core release that touches `managers/model/model.py`:** `type(manager)._evaluate_model_artifact_streaming.__qualname__` must start with `BaselineForecastingModelManager`. The models session verified exactly this on the pods before the 2026-11-04 runs.

See also C-39 (the specific silent-degradation instance this coupling enables), C-09 (topology rules enforced by convention only; resolved 2026-12-07 for the pipeline-core rule, #205), C-13/C-14 (the other cross-repo contracts asserted only from this side). Part of causal cluster **K4 — PredictionFrame-as-sampled ecosystem**.

> **Instance confirmed (2026-09-09, epic #85).** This entry predicted that "the mock, not the
> dependency, defines the contract." That is what happened, on a different surface than the four
> private members named above: `tests/conftest.py` manufactured the `targets` config key that
> views-pipeline-core had deleted, so **248 tests stayed green for five weeks while every production
> model raised `KeyError`**. The suite could not fail, because the fixture had drifted out of contact
> with the dependency and nothing compared them.
>
> Partially mitigated by #88, which builds every model from a checked-in copy of a real merged
> views-models config and asserts the fixtures carry no key pipeline-core would reject. The residual
> risk is unchanged and worth restating: a *copy* can still drift. It catches a key rename — the
> failure that happened — not a value change, and it does not exercise the four private
> pipeline-core members, which remain verified only against `SimpleNamespace` stand-ins.

---

### C-45: No public API surface — a published package whose every consumer imports deep private paths

| Field | Value |
|-------|-------|
| ID | C-45 |
| Tier | 3 |
| Source | repo-assimilation (2026-09-09) |
| Trigger | When the next internal reorganisation moves or renames a module under `views_baseline/model/` or `views_baseline/manager/` — verify which downstream import statements break, since there is no top-level re-export to absorb the move and the package now carries a public version number |
| Location | `views_baseline/__init__.py` (empty), plus 6 further empty package inits: `model/__init__.py`, `manager/__init__.py`, `infrastructure/__init__.py`, `evaluation/__init__.py`, `model/frames/__init__.py`, `model/models/__init__.py`; consumers import `views_baseline.manager.baseline_manager` and `views_baseline.model.models.distributional` directly |

The distribution root exports nothing — no names, no `__all__`, no docstring — so there is no stable façade between the internal module layout and the outside world. Downstream code (views-models, and every test in this repo) must reach through the full internal path: `from views_baseline.manager.baseline_manager import BaselineForecastingModelManager`, `from views_baseline.model.models.distributional import ConflictologyModel`. Every internal file move is therefore a breaking change for consumers, with nothing available to soften it. This is no longer hypothetical on two counts: epic #47 already performed exactly such a reorganisation (`model/baseline.py` → `model/models/**`), and the package now ships to PyPI under semantic versioning, where consumers reasonably expect a 1.x minor release not to move their import paths. The three inits that *do* re-export (`models/point`, `models/distributional`, `distributions`) show the pattern is understood — it simply stops one level below the root.

See also C-40 (the doc corpus that still cites the pre-reorg paths — the same move, unabsorbed on the documentation side).

---

### C-46: `MixtureBaseline`'s global pool is serialised into an artifact that exists only to carry a timestamp

| Field | Value |
|-------|-------|
| ID | C-46 |
| Tier | 4 |
| Source | repo-assimilation (2026-09-09) |
| Trigger | When `MixtureBaseline` is first run at `pgm` level (~10k grid cells × the full training panel) rather than the `cm` level and toy fixtures exercised so far — check the size of the written `.pkl` against the artifact directory's budget |
| Location | `views_baseline/model/models/distributional/mixture.py:64-72` (`self.global_pool[t] = v[v > 0].astype(np.float64)` — all positive values across the whole training panel, per target), pickled at `views_baseline/manager/baseline_manager.py:44-51` |

`MixtureBaseline.fit` retains, per target, every positive value in the entire training panel as a float64 array — deliberately, since the global pool is what avoids the zero-probability trap, and deliberately float64 to keep the seeded `rng.choice` stream byte-identical (ADR-011). `_train_model_artifact` then pickles the whole fitted object. The artifact, however, is never unpickled: `_evaluate_model_artifact` and `_forecast_model_artifact` both re-fit from scratch and read only `path_artifact.stem[-15:]` — the file exists solely so a downstream ensemble can resolve a timestamp from its filename. The result is that the largest fitted state in the package is written to disk on every training run for a filename. No correctness impact; the cost is disk and serialisation time, and it scales with the panel rather than with the window.

See also C-32 (the float64 retention is the byte-identity requirement that makes the pool expensive), C-22 (the same artifact's missing provenance metadata).

> **Trigger fired (2026-12-07, `review-rr` strategic).** Four pgm MixtureBaseline members (eager/faint/gentle/humble_sparrow; configs checked) ran on 2026-12-01 (read). **Discharge:** measure the `.pkl` size from that run, which views-models holds.

---

### C-47: `views-baseline` declares support for Python 3.12/3.13 but cannot be installed on either

| Field | Value |
|-------|-------|
| ID | C-47 |
| Tier | 3 |
| Source | repo-assimilation (2026-09-09, found by the #90 CI restoration) |
| Trigger | When anyone runs `pip install views-baseline` on Python 3.12 or 3.13 — trusting `requires-python = ">=3.11,<3.14"` or the `Programming Language :: Python :: 3.12/3.13` classifiers — the install fails building `pandas` from source. Also fires whenever someone restores the full CI matrix, which will go red again for this reason and not an obvious one. |
| Location | `pyproject.toml:14` (`requires-python`), `:22-23` (the 3.12/3.13 classifiers); `.github/workflows/run_tests.yml` (matrix narrowed to 3.11 with the explanation); external root cause `viewser 6.6.4` (`pandas<2.0.0,>=1.4.0`) reached via `views-pipeline-core>=3.0.0` |

`views-pipeline-core` depends on `viewser>=6.6.4`, which pins `pandas<2.0.0,>=1.4.0`. The last pandas 1.x release, 1.5.3, publishes wheels for **cp38-cp311 only**. On Python 3.12 or 3.13 the resolver therefore has to build pandas 1.5.3 from source, which fails immediately — `ModuleNotFoundError: No module named 'pkg_resources'` under modern setuptools build isolation, and would very likely fail on Cython/numpy incompatibility even if that were patched. The package's declared support for 3.12 and 3.13 is consequently **false, and has been false since the `>=3.0.0` pipeline-core floor was adopted** — it is not a regression introduced by the #85 work, which merely made it visible by getting CI far enough to resolve dependencies at all.

The metadata is deliberately **not** narrowed here. What a distribution claims to support is a release decision with downstream visibility, the constraint belongs to a dependency two hops upstream, and narrowing then re-widening `requires-python` across releases is worse than stating the gap once. The CI matrix is narrowed to 3.11 instead, so the pipeline is honestly green rather than permanently two-thirds red — the permanently-red condition being exactly what let C-42/#84 survive five weeks unnoticed.

**Discharge:** when `viewser` drops the `pandas<2` pin (pandas 2.x supports 3.12/3.13), or when views-pipeline-core drops viewser (retired platform-wide; pipeline-core 3.5.0 still requires `viewser>=6.6.4,<7`, checked 2026-12-07), restore the full matrix and confirm. If viewser does not move, narrow `requires-python` and the classifiers at the next release instead. See also C-38 (the prior packaging-claim entry, discharged), C-41 (undeclared `scipy` — the other way this package's dependency metadata is wrong). Part of causal cluster **K7 — Distribution / packaging**.

---

### C-48: `run_type` is dereferenced one line after the gate passes, and is not audited

| Field | Value |
|-------|-------|
| ID | C-48 |
| Tier | 3 |
| Source | expert-review (2026-09-09, #94 review finding 3) |
| Trigger | When a caller reaches `_train_model_artifact` with a config that has no `run_type` — a direct-API user, a downstream static validation built on the contract this gate advertises, or a pipeline-core change to when `run_type` is injected — the audit reports success and the next line raises a bare `KeyError: 'run_type'`, the exact #84 shape |
| Location | `views_baseline/manager/baseline_manager.py:44-46` (`_setup_model_and_data()` runs the audit, then `self.config["run_type"]`); absent from `views_baseline/infrastructure/reproducibility_gate.py` `CORE_GENOME`; `views-pipeline-core` `configuration.py:464` declares `_SAFETY_CRITICAL_KEYS = frozenset({"level", "run_type", "prediction_format"})` |

Epic #85 closed this gap for `level` and `regression_targets` and left it open one key over. pipeline-core names an authoritative trio of safety-critical keys; `CORE_GENOME` now covers two of the three.

It is **deliberately not** in `CORE_GENOME`, and the reason is the one C-24 taught: `run_type` is injected at runtime (it is a CLI argument, not a config-file key), so requiring it would break the *static* downstream validation this class exists to enable — the very contract its docstring advertises and C-42's sibling entry is about. Promoting it demands the same coordinated verification C-24 required for `seed`, and #85 did not do that work.

The honest interim is a documented asymmetry rather than a silent one: `tests/test_reproducibility_gate.py`'s `_KEYS_DEREFERENCED_ON_EVERY_RUN` now records `run_type`'s exclusion and why, so the completeness guard no longer certifies an incomplete list as complete. **Discharge:** verify `run_type` is present in the merged config at audit time for all run types, then promote it — or record that it cannot be, and move the read before the audit. See also C-24 (the sequencing precedent), C-42, C-44.

---

### C-50: the catalog reimplements pipeline-core's target vocabulary instead of consuming `combined_targets()`

| Field | Value |
|-------|-------|
| ID | C-50 |
| Tier | 3 |
| Source | expert-review (2026-09-09, #94 review finding 8) |
| Trigger | When views-pipeline-core retires or renames `regression_targets` the way it retired `targets` in #380 — this package breaks identically, and **every conformance test stays green**, because `tests/test_config_conformance.py` hardcodes the same literal the catalog does |
| Location | `views_baseline/model/catalog.py` (`self.config["regression_targets"]`); `tests/test_config_conformance.py` (`MERGED_CONFIGS` literals); the unused alternative is `views_pipeline_core.managers.configuration.configuration.combined_targets`, used at 13+ read sites inside pipeline-core |

`combined_targets(config)` is the canonical accessor pipeline-core created *in the same change* that caused #84, on a package already declared as a hard dependency. views-baseline is now the only reader in the platform reimplementing the vocabulary by hand.

Calling it directly from `model/catalog.py` is blocked by ADR-013 (no module-level pipeline-core imports under `model/`), and routing it through the manager was rejected in #85 on the grounds that it would leave one of seven config keys arriving by a different mechanism than the other six — a split convention. Both remain true, so this is a **recorded consequence of a deliberate decision, not an oversight**.

What the decision costs, stated plainly so a future reader can re-weigh it: the guard added in #88 cannot detect the failure it was built for. It pins the fixtures to the same literal as the code, so a rename moves both together and the tests pass while every model dies. Only the views-models runtime smoke test would catch it. **Discharge:** either adopt `combined_targets` at the manager seam (accepting the split convention) or add a test that asserts our literal still matches pipeline-core's derivation. See also C-19 (the OCP registry this is entangled with), C-42, D-04.

---

### C-52: the conformance fixture is keyed by algorithm, so broadening its coverage fails its own completeness test

| Field | Value |
|-------|-------|
| ID | C-52 |
| Tier | 4 |
| Source | expert-review (2026-09-09, #94 review addendum) |
| Trigger | When a contributor adds a second real config for an algorithm already covered — e.g. `ParametricConflictology` with `family="zinb"` — `test_every_catalogued_algorithm_has_a_conformance_fixture` fails, because it asserts set equality between algorithm names and fixture keys |
| Location | `tests/test_config_conformance.py` (`MERGED_CONFIGS` keyed by algorithm; the equality assertion in `test_every_catalogued_algorithm_has_a_conformance_fixture`) |

The completeness guard exists so the fixture set cannot silently shrink as the catalog grows. Keyed by algorithm name, it also caps the fixture set at exactly one config per algorithm — so the guard's shape punishes broadening it. views-models ships 29 baseline configs spanning 8 distinct `family x transform` combinations; this file covers 2. A constructor-level rejection introduced for an uncovered combination would ship green. **Discharge:** key `MERGED_CONFIGS` by a fixture label carrying its source model name, and assert that the set of algorithms *covered* is a superset of the catalog rather than equal to the fixture keys.

---

### C-53: the conformance fixtures are a static copy — an upstream config-shape change makes the sniffer test hollow until someone re-runs the refresh

| Field | Value |
|-------|-------|
| ID | C-53 |
| Tier | 4 |
| Source | pr-review (2026-09-17, #99) |
| Trigger | When views-models adds, renames or removes a key on any baseline config that `CoreConfigSniffer` inspects — the copy in `tests/test_config_conformance.py` keeps the old shape, `test_fixture_is_accepted_by_pipeline_cores_own_sniffer` keeps passing on it, and the real config fails in production on a check the fixture never reached. Re-run the refresh command in that file's module docstring and re-diff. |
| Location | `tests/test_config_conformance.py` — `MERGED_CONFIGS` (a verbatim copy of views-models `7743011d`, 2026-09-17), the refresh command and the two documented departures in the module docstring |

This is the residual that #99 states rather than hides. The 2026-09-09 fixtures were not copies at all — typed from a summary, every one of the seven drifted — and the cost surfaced on 2026-09-17 when pipeline-core rejected all three point baselines (`evaluation_mode='point'` without `aggregate_method`, views-models#477) while the fixture for the same three algorithms passed the same sniffer, because it omitted `evaluation_mode`. #99 replaced them with mechanical copies produced by a documented command, which removes the *typed-from-memory* failure. It cannot remove *staleness*: the copy is correct as of one commit and will lag the next views-models change until the command is re-run. The sniffer test is only as current as the last refresh, and nothing in this repo can tell when that was overtaken.

The obvious remedy — a test that reads views-models at test time — was rejected deliberately: it would run only where views-models is checked out (never in CI), and a guard that runs only on the author's machine is the K8 shape. The correct live check belongs in views-models' `tests/test_runtime_smoke.py`, which already builds this catalog from the real configs and needs only to call the sniffer; that is a views-models issue, not this repo's. Tier 4 because the failure is loud in production (the sniffer names the key), the fix is a paste, and the exposure is one file. **Discharge:** views-models' smoke test runs the sniffer, at which point this copy is a convenience rather than the only cross-repo check. See also C-50 (the `regression_targets`-specific instance of the same limitation), C-52 (the same file's coverage shape). Part of causal cluster **K8 — Guards authored by the guarded**.

---

### C-55: `registry.GENOMES` is one mutable dict of lists shared by the gate, the catalog and the registry

| Field | Value |
|-------|-------|
| ID | C-55 |
| Tier | 4 |
| Source | pr-review (2026-12-11, #218 code review) |
| Trigger | When downstream code (a views-models test, a notebook, a sweep script) modifies `ReproducibilityGate.Config.ALGORITHM_GENOMES[name]` or `BaselineModelCatalog.MODEL_GENOMES[name]` in place, e.g. `.append("x")` to validate an extra key — every later `audit_manifest` in that process requires the extra key, and the catalog's `MODEL_GENOMES` changes with it |
| Location | `views_baseline/model/registry.py` (`GENOMES = {cls.__name__: list(cls.CONFIG_KEYS) ...}`); aliased at `views_baseline/infrastructure/reproducibility_gate.py` (`ALGORITHM_GENOMES = GENOMES`) and `views_baseline/model/catalog.py` (`MODEL_GENOMES = GENOMES`) |

The gate, the catalog and the registry share one dict whose values are lists, so an in-place change by any caller is seen by all of them for the rest of the process. The shape is older than ADR-025 (`MODEL_GENOMES` was already an alias of the gate's dict); deriving the table made it visible. The catalog itself no longer reads `MODEL_GENOMES` (it checks `cls.CONFIG_KEYS`, a tuple), so a mutation now affects the gate's audit, not model construction. No caller mutates it today (checked 2026-12-11: views-models only mentions the dict in config comments). Tier 4: a mutation would fail loudly (`MissingHyperparameterError` names the key), not silently. **Discharge:** if a caller ever needs to mutate it, make the values tuples or hand out a copy; the type is part of the public contract (`dict[str, list[str]]`), so that is a deliberate change. Part of causal cluster **K9**.

---

## Disagreements

### D-01: Clean break vs. gradual dual-format migration for PredictionFrame adoption

| Field | Value |
|-------|-------|
| ID | D-01 |
| Source | expert-review (2026-06-02) |
| Perspectives | Feathers (gradual — the dual-format seam enables per-model testing and rollback if ensemble integration fails), Hickey/Ousterhout (clean break — baseline has 5 trivial models and 880 LOC, transient dual-format complexity is not justified, hydranet proved the direct switch works at larger scale), Beck (gradual only if integration-tested at each step; without an integration test, gradual is just slow risk accumulation) |
| Resolution | **Resolved in practice (2026-06-04).** Clean break implemented in PR #15: all point models switched directly to `dict[str, PredictionFrame]`, the isinstance dispatch was removed, and no dual-format path was introduced. Final on merge of PR #15. |

---

### D-02: Sample-count asymmetry — current defect vs. future concern

| Field | Value |
|-------|-------|
| ID | D-02 |
| Source | expert-review (2026-06-02) |
| Perspectives | Nygard/Kleppmann (design defect now — silent acceptance of invalid input should be fixed in pipeline-core regardless of current usage; the code validates 2 of 3 structural properties and the missing third enables silent data corruption), Feathers/Ousterhout (future concern — no ensemble triggers it today, golden_hour is homogeneous at 3×64, the fix is important but not urgent), Beck (write the test now — `test_aggregate_rejects_heterogeneous_sample_counts()` forces the design decision without requiring the full fix) |
| Resolution | Unresolved. Recommend fixing now — 5 lines of validation in pipeline-core, zero risk, prevents a class of silent corruption. See C-13. |

---

### D-03: Baseline migration deferral mechanism

| Field | Value |
|-------|-------|
| ID | D-03 |
| Source | expert-review (2026-06-02) |
| Perspectives | Feathers (event-triggered: un-defer baseline issues #8-#11 when golden_hour issue #126 closes — clear, concrete, no drift), Ousterhout (time-boxed: proceed independently if golden_hour hasn't shipped by a deadline — prevents indefinite blocking on another team's timeline), Hickey (permanent deferral until someone actually needs baselines in a PFE ensemble — don't build for hypothetical requirements; baselines currently serve only as evaluation benchmarks, not ensemble constituents) |
| Resolution | **Moot — overtaken by events (2026-06-04).** The deferral never took effect: the baseline migration proceeded directly (PR #15 in views-baseline, PR #76 in views-models) rather than waiting on golden_hour. The deferral-mechanism question (event-triggered vs time-boxed vs permanent) is therefore no longer live. Retained for audit trail. |

---

### D-04: Apply #21 site-by-site vs. route all construction through one boundary adapter

| Field | Value |
|-------|-------|
| ID | D-04 |
| Source | expert-review (2026-06-24) |
| Perspectives | Hickey/Ousterhout/Martin (one boundary module — the recurring break is a DIP/SDP/SAP violation; constructing the leaf at each site re-buys the same churn at the next platform change), Feathers/Beck (incremental is right, but via a *single* test-gated seam so the change is reviewable and the `:402` site cannot be missed), Nygard (either is acceptable provided dependency pins and a real-leaf canary test land) |
| Resolution | **Resolved toward the single boundary adapter (2026-06-24).** DIP/SDP/SAP decide it rather than preference; the maintainer confirmed a principle-driven framing (SOLID + component-cohesion + screaming architecture). Tracked by the views-frames-boundary epic (#21 and successors). See C-16, C-19. |

---

### D-05: Spatial level from observed entity index (#21) vs. declared `loa` (ADR-003)

| Field | Value |
|-------|-------|
| ID | D-05 |
| Source | expert-review (2026-06-24) |
| Perspectives | Kleppmann (derive from the *declared* `loa`, validated against the index — inference from `df.index.names[1]` risks a silent CM/PGM mislabel and conflates "declared" with "observed"), #21 author (derive from the *observed* `entity_idx` as the data's ground truth — pragmatic and local to the construction site) |
| Resolution | **Resolved (2026-07-31):** the epic #22 migration single-sourced `level` from the declared `loa` via `resolve_level`, validated against the index — the recommended reconciliation, decided in favour of Kleppmann / ADR-003 (declared over inferred). See C-18 (mitigated). |

---

### D-06: How much to invest given ~880 LOC and a single maintainer

| Field | Value |
|-------|-------|
| ID | D-06 |
| Source | expert-review (2026-06-24) |
| Perspectives | Ousterhout/Hickey (the trivial size makes the clean restructure *cheap* — that is the argument *for* doing the full boundary + one-class-per-file restructure now, not against), YAGNI counter (it is a benchmark library; recurring small edits at each platform change may be an acceptable tax rather than a restructure) |
| Resolution | **Resolved by the maintainer (2026-06-24)** toward the full principle-driven restructure (SOLID + REP/CCP/CRP/ADP/SDP/SAP + screaming architecture / one-concept-per-file). Scoped as the views-frames-boundary epic. |

---

### D-07: `seed` optional-with-default now vs required-in-genome now (the C-10 fix)

| Field | Value |
|-------|-------|
| ID | D-07 |
| Source | expert-review (2026-06-25) |
| Perspectives | Kleppmann / ADR-003 (declare `seed` in the genome and validate it — a reproducibility knob must not silently default), Feathers / Nygard (making it required breaks the ~9 downstream configs that omit `seed` → a config-time outage, C-24 → ship optional-with-default first and coordinate the required change separately), Hickey (both are lesser evils; give the gate an explicit "optional-with-default" notion to dissolve the dilemma) |
| Resolution | **Resolved.** Optional-with-default shipped first; `seed` is now required in every seeded genome (ADR-021; checked 2026-12-07 by `test_every_seeded_model_requires_seed_in_its_genome`). See C-10, C-24. |

---

### D-08: Patch the one dropped param vs fix the parallel-list root (C-19 registry)

| Field | Value |
|-------|-------|
| ID | D-08 |
| Source | expert-review (2026-06-25) |
| Perspectives | Martin / GoF / Ousterhout (the dropped `seed` is a symptom of three hand-maintained parallel param lists — constructor signature ↔ `MODEL_GENOMES` ↔ factory body; the durable fix is the C-19 registration table that makes "audited" and "forwarded" one list), Feathers / Beck + the bounded mandate (patch `seed` now with a param-completeness test; don't balloon into the registry) |
| Resolution | **Resolved.** Patch + param-completeness test done (#31; seed tests made genome-independent in #208). The C-19 registry half done by epic #209 (ADR-025, 2026-12-11): one registry, `CONFIG_KEYS` on each class. See C-19, C-10. |

---

### D-09: Where the default seed `42` lives

| Field | Value |
|-------|-------|
| ID | D-09 |
| Source | expert-review (2026-06-25) |
| Perspectives | Hickey / Kleppmann / Ousterhout (one module-level `DEFAULT_SEED` constant — single source of truth), minimal-diff view (inline `get("seed", 42)` is an acceptable two-line fix) |
| Resolution | **Resolved.** One `DEFAULT_SEED = 42` in `model/defaults.py` (checked 2026-12-07). |

---

## Resolved Concerns

### C-49: CI runs and passes but is not a required status check — green is advisory, not blocking — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-49 |
| Resolved | 2026-12-11 |
| Resolution | `check (3.11)`, `lint` and `build` are required status checks on both `main` and `development` (set by the maintainer 2026-12-11, `strict: false`), so a red run now blocks a merge. These are the job names the current workflows report; the stale `check (3.12)`/`check (3.13)` names named in the trigger were not used. Admin merges to `main` still go through the `enforce_admins` toggle, which also bypasses these checks for that one merge. |
| Tier | 3 |
| Source | expert-review (2026-09-09, #94 review finding 6) |
| Trigger | When a contributor merges a PR whose `check (3.11)` job is red — GitHub will not stop them, because neither branch declares required status checks. Also fires if someone enables required checks using a job name from a pre-2026-09-09 run (`check (3.12)`/`check (3.13)`), which no longer exist and would block every PR forever |
| Location | GitHub branch protection for `main` and `development` (both return `required_status_checks: null`); `.github/workflows/run_tests.yml` |

Epic #85's premise is that "nothing was gating merges" is a root cause of the five-week #84 outage. #90 fixed the *running* half — the suite now resolves and passes in CI for the first time since 2026-08-02 — but not the *gating* half: a red run still does not block a merge on either protected branch. `development` requires no review either, so a broken PR can land unimpeded.

This is a repository-settings change, not a code change, which is why it is registered rather than done: it is the maintainer's call, and it should be made now that the job is reliably green rather than while it was red. **Discharge:** add `check (3.11)`, `lint` and `build` as required status checks on `development` and `main`. Note the job-name hazard above when doing so. See also C-38/C-47 (why the job could not run), C-44.

---

### C-22: Baseline PredictionFrames carry no provenance metadata — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-22 |
| Resolved | 2026-12-11 |
| Resolution | **Withdrawn here by the maintainer's decision (2026-12-11):** run identity (data version, model, seed, run id) will be recorded in a standardized run card or run log for every model, owned by views-pipeline-core or views-models, not by each model library. views-baseline will not stamp `FrameMetadata` itself. If the platform's run card later asks the model libraries for something, that is a new requirement, tracked then. |
| Tier | 4 |
| Source | pr-review (2026-06-24) |
| Trigger | When a downstream consumer needs run identity (`model`, `run_type`, `seed`, `run_id`, `data_version`) attached to a baseline forecast — the frames built by `to_prediction_frames` carry an empty `FrameMetadata`, so provenance must be reconstructed from outside the frame |
| Location | `views_baseline/model/frames/output.py` `to_prediction_frames` — `PredictionFrame(y_pred, index)` is constructed with no `metadata` argument |

`to_prediction_frames` is the single construction chokepoint (ADR-020), which makes it the natural — and only — place to stamp `FrameMetadata` (views-frames v1.4.0 added `run_id`/`data_version`) if downstream ever wants run identity carried on the frame itself. Not required for the #21 migration and not a correctness issue; recorded as an enhancement opportunity that the seam makes trivial to add later. No current consumer requests it.

> **Note (2026-12-07, `review-rr` strategic).** On 2026-11-24 the served data store was rebuilt after UCDP withdrawals, and 16 held run archives were voided, partly because nothing tied their outputs to a data version (read: views-models). The run log is views-models' job, but `data_version` on the frame is one more place that link could live. Tier kept at 4 pending the maintainer's call.

---

### C-19: Output construction scattered across three sites; model addition is modification, not extension (OCP) — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-19 |
| Resolved | 2026-12-11 |
| Resolution | Epic #209 (ADR-025): each model class declares `CONFIG_KEYS`; `model/registry.py` holds the one explicit `MODELS` list; the gate's `ALGORITHM_GENOMES` and the catalog's single construction derive from it (the 16 `_get_*` factories and the dispatch dict are gone); the tests read the registry, with one hand-written pin (`EXPECTED_GENOMES`). Adding a model: the class with `CONFIG_KEYS`, its export, one registry line, one pin line, a conformance config (ADR-012). Checked: a planted model with no test edits is picked up by 12 tests and fails only the pin and the conformance fixture, each naming it. |
| Tier | 3 |
| Source | expert-review (2026-06-24) |
| Trigger | When the next model is added: count the files it touches. If a registry was missed and no test caught it, consolidate. Separately, the deferral threshold has passed (see the 2026-12-07 note) and needs a decision. |
| Location | **Post-reorg (2026-09-09):** `views_baseline/model/catalog.py:24-32` (dispatch dict) + `catalog.py:55-120` (seven `_get_*` factories) + `views_baseline/infrastructure/reproducibility_gate.py:27-41` (`ALGORITHM_GENOMES`) + `views_baseline/model/models/{point,distributional}/__init__.py` (re-export lists) + the `pytest.mark.parametrize` lists in `tests/test_protocol.py`, `tests/test_catalog.py`. **Pre-reorg (historical, files now deleted):** `model/baseline.py:285,402`, `model/helpers.py:136` |

`PredictionFrame` is constructed at three independent sites and #21's location list names only two of them — an omission surface that ships a working point/Conflictology path while `MixtureBaseline` (`baseline.py:402`) breaks. Separately, adding a model is an Open/Closed violation: it requires coordinated edits to the catalog dispatch dict, the genome table, and a `_get_*` factory method (ADR-012 codifies the ritual). Both are the same structural issue — construction and registration logic spread across files instead of localized behind one seam. No correctness impact today beyond the half-migration risk; the cost is maintainability and a recurring edit surface for every platform change and every new model. Mitigation: collapse all frame construction into one boundary adapter (point and sample), and replace the three registries with a single registration table keyed by model name.

See also C-08 (the duplicated lazy import the adapter subsumes), C-16 (the migration that exposes the three sites), D-04.

> **Status (2026-07-19):** the **distributional output-construction / predict-scaffold** half is **resolved**. All four distributional models (`ConflictologyModel`, `MixtureBaseline`, `ParametricConflictology`, `ParametricHurdleConflictology`) now build output through one helper — `helpers.sample_prediction_grid(..., draw_cell)`, the distributional analogue of `build_prediction_frame` — which routes to the single `to_prediction_frames` seam; each `predict()` supplies only a per-cell `draw_cell(cid, target, rng)` closure. Behaviour-identical (byte-identity reproducibility tests, 174/174; ruff clean; `baseline.py` 586→529 LOC). The original half-migration trigger (`MixtureBaseline` old constructor) was already closed by the views-frames epic (ADR-020). **Still deferred:** the three-parallel-registries OCP half (catalog dispatch + `ALGORITHM_GENOMES` + `_get_*` factory) per ADR-012. (tech-debt-cleanup)

> **Re-confirmed (2026-07-20, falsify probe P2):** the PR-1 reorg did not change the OCP posture — `catalog.py` still hardcodes a 7-entry dispatch dict + seven `_get_*` methods, so adding a model remains a modification of existing files plus an `ALGORITHM_GENOMES` edit (not a pure extension). Guarded by `tests/test_falsification_reorg_principles.py::test_ocp_catalog_does_not_hardcode_model_registry` (strict xfail — ratchets when a single registration table replaces the three registries). Consolidation stays deferred per ADR-012 (catalog < ~10 models).

> **Re-confirmed (2026-09-09, repo-assimilation):** the registry count has grown from three sites to **five**. The epic #47 reorg added the per-package re-export lists (`models/point/__init__.py`, `models/distributional/__init__.py`) as a fourth coordinated edit, and the model-parametrized test lists are a fifth; the construction half remains resolved (one `to_prediction_frames` seam). Location field refreshed to post-reorg paths — the pre-reorg paths recorded above are retained as history and are also cited as *current* by eight ADRs (see C-40). Consolidation still deferred per ADR-012.

> **Threshold passed (2026-12-07, `review-rr` strategic).** The deferral was "per ADR-012 (catalog < ~10 models)"; ADR-012 says "Revisit if the catalog grows past ~10 models". The catalog has 16 (checked). Decision due: consolidate the registries, or record that explicit lists are preferred at this size and retire the threshold. Since #208 the shared test lists are checked against the catalog, which removes the silent-omission half of the risk; the edit-in-several-places half remains. Part of causal cluster **K9**.

---

### C-12: `skip_predictions_delivery` config key added without effect analysis — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-12 |
| Resolved | 2026-12-07 |
| Resolution | The runtime effect has been understood since 2026-06-04 (the flag controls only the Track-B parquet write). The remaining 'check no consumer reads Track-B parquet' has not been needed in six months, and baseline output is consumed as PredictionFrames (see C-11). Moved 2026-12-07 (`review-rr` strategic). |
| Tier | 4 |
| Source | expert-review (2026-06-02) |
| Trigger | When `skip_predictions_delivery: True` is added to baseline configs per GitHub issue #10 — prediction file delivery may be suppressed in the pipeline-core stage layer, causing downstream consumers to find no output files |
| Location | GitHub issue #10, `views_pipeline_core/managers/forecasting/stage.py` (delivery logic), `views_pipeline_core/managers/prediction/io.py` (save path) |

Issue #10 requires adding `skip_predictions_delivery: True` to all PredictionFrame baseline configs because pipeline-core's `CoreConfigSniffer` mandates this key when `prediction_format == "prediction_frame"`. However, views-hydranet — the only repo that completed this migration — does not use `skip_predictions_delivery` anywhere in its codebase. The flag's actual effect on baseline's simpler delivery path has not been analyzed. It may suppress the standard prediction file write in `ForecastingStage`, which baseline's ensemble integration may depend on. Adding config keys copied from a sniffer's mandatory list without understanding their runtime effect risks silently disabling file output.

**Status update (review-rr 2026-06-04):** The PFE production roadmap (pipeline-core `2026-06-01_pfe_production_roadmap.md` §4.4) clarifies that `skip_predictions_delivery` controls **only Track B** (the Arrow/parquet write); Track A+ (`.npy` for PF-ensemble consumption) is always written. PR #76 applied `True` to all 9 point-model configs, matching the deployed ranger models. The runtime effect is now understood; residual concern is only confirming no current downstream consumer reads baseline Track-B parquet. Likelihood downgraded; keep open until that consumer check is done.

See also C-11 (related: both concern the PredictionFrame migration's downstream effects).

> **Tier lowered to 4 (from 3) — 2026-09-09, `review-rr` strategic.** The PFE roadmap clarified the runtime effect; the residual is a single downstream-consumer check. Recorded here rather than in the Tier cell: the schema specifies that cell as a bare integer, and prose in it is where retired entries have twice gone unnoticed (C-27).

---

### C-11: Ensemble manager incompatibility untracked in PredictionFrame migration plan — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-11 |
| Resolved | 2026-12-07 |
| Resolution | Trigger passed without a break: baselines emit PredictionFrames and the PredictionFrame ensemble consumes them. The chrome_box ensemble of eight baseline members was delivered on 2026-12-01 (read: views-crafdapi and views-models reports). Moved 2026-12-07 (`review-rr` strategic). |
| Tier | 3 |
| Source | expert-review (2026-06-02) |
| Trigger | When baseline models switch to PredictionFrame output (GitHub #8) but the ensemble configuration still uses `EnsembleManager` (DataFrame-only) — ensemble evaluation fails with FileNotFoundError for all baseline constituents because it looks for `.parquet` files and finds `.npy` |
| Location | `views_baseline/manager/baseline_manager.py` (return types), `views_pipeline_core/managers/ensemble/ensemble.py:82` (DataFrame-only ensemble), `views_pipeline_core/managers/ensemble/prediction_frame_ensemble.py:109` (PF-only ensemble), GitHub issues #8-#11 |

GitHub issues #8–#11 migrate baseline output from DataFrame to PredictionFrame but do not track ensemble manager compatibility as a prerequisite. Pipeline-core has two separate ensemble managers: `EnsembleManager` (works exclusively with `pd.DataFrame`, loads `.parquet` prediction files) and `PredictionFrameEnsembleManager` (works exclusively with `PredictionFrame`, loads `.npy` files). After migration, baseline predictions can only be consumed by the PF ensemble. No issue verifies which ensemble currently consumes baseline outputs or tracks the ensemble config change as a dependency. This is the critical integration point — without it, the migration lands cleanly in views-baseline but breaks the monthly prediction cycle at ensemble evaluation time.

**Status update (review-rr 2026-06-04):** Investigation during the migration established that no ensemble lists any baseline model as a constituent (`models` list) — baselines appear only in `regression_point_baselines`/`regression_sample_baselines` for evaluation benchmarking. The realistic likelihood of a production ensemble break is therefore much lower than first assessed. Prerequisite tracked in GitHub issue #12. Keep open until the migration (PR #15) merges and issue #12 confirms the consuming ensemble's manager/format.

> **Tier lowered to 3 (from 2) — 2026-09-09, `review-rr` strategic.** Its own status note establishes that no ensemble lists any baseline as a constituent, so it did not belong beside C-13 and C-39, neither of which carries a likelihood discount. Recorded here rather than in the Tier cell: the schema specifies that cell as a bare integer, and prose in it is where retired entries have twice gone unnoticed (C-27).

---

### C-32: Byte-identity risk of the PR-2 numpy-on-FeatureFrame migration (silent forecast drift) — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-32 |
| Resolved | 2026-12-07 |
| Resolution | Discharged 2026-07-20 (see its notes): the numpy port merged with `test_golden.py` byte-identical. Kept Open since as a 'standing boundary note', which the filing convention does not allow. The float32 boundary is recorded in ADR-019. Moved 2026-12-07 (`review-rr` strategic). |
| Tier | 4 |
| Source | falsify (2026-07-20, PR-1 reorg audit — forward risk of the P1 remediation); plan (epic #47 PR-2) |
| Trigger | When PR-2 S6–S8 (issues #53–#55) rewrite `window_pool` and the point/Mixture/parametric `fit` aggregations from pandas (`groupby(...).tail`, `.xs`, sort order) to numpy-on-FeatureFrame — any change to entity ordering, tail-selection order, or float dtype silently shifts the seeded RNG stream and therefore the sampled `y_pred` |
| Location | `views_baseline/model/frames/pooling.py` (`window_pool`), the model `fit()` aggregations under `views_baseline/model/models/**`; gated by `tests/test_golden.py` (byte-identity) + `tests/test_pooling.py` |

The distributional models' output is reproducible only because a single seeded `np.random.default_rng` is advanced in a fixed **entity→time→target** order over pandas-derived pools (ADR-011). Re-deriving those pools with numpy changes nothing *if and only if* the entity order, the per-entity tail (last `window_months`) order, and the emitted float dtype are bit-for-bit preserved. A subtle divergence (e.g. numpy sort vs pandas `sort_index` stability, `unique()` ordering, `float64` vs `float32`) produces **different draws with no error signal** — wrong forecasts that pass every structural test. Impact is high (silent forecast incorrectness); likelihood is real during the rewrite; it is **not Tier 1** only because the golden characterization tests (C-29) provide a loud, total catch *if run at every step*. Mitigation: port one model at a time, gate each step on `test_golden.py` + `test_pooling.py` byte-identity, and treat any golden diff as a stop-the-line defect (not a regenerate-the-baseline event) until the change is proven order-preserving.

See also C-29 (the golden tests that gate this), C-30 (their numpy-Generator coupling), C-31 (the DIP migration this executes), C-11/C-25 (the RNG-order reproducibility contract this must preserve).

> **Decision (2026-07-20) — FeatureFrame is float32; golden regenerated once, deliberately.** S5 (the `to_feature_frame` adapter) surfaced that `views_frames.FeatureFrame` is a **float32** container by design (class contract; `coerce_values` casts; no float64 option), while the existing pools and golden tests are float64. Strict float64 byte-identity through a FeatureFrame is therefore impossible. The maintainer chose **FeatureFrame-canonical (float32)** with a **one-time, deliberate** golden regeneration to the platform's real precision (not a maintenance regen). To keep the migration safe despite the regen, the ordering/logic guard is **decoupled from the precision change**: (1) the ported numpy `window_pool` is proven byte-identical to the pandas `window_pool` on a **float64** panel (built directly from the df) — this pins entity order, tail order, and RNG advance independent of dtype (`test_pooling`, permanent); (2) only then is the model source switched to the float32 FeatureFrame and the model-level golden regenerated **once**, with the diff reviewed to confirm it is float32-rounding-only and nothing else. After the flip, `test_golden.py` pins the float32-canonical output and byte-identity holds going forward.

> **Discharged (2026-07-20, PR-2 S6–S10).** The migration landed with the ordering guard intact and **no golden regeneration was actually required**: the distributional golden fixtures use small-integer data (`(t*3+u*7)%9`), which is float32-exact, so routing it through the float32 FeatureFrame is lossless and `test_golden.py` stayed **byte-identical unchanged** — confirming the numpy port preserved entity/tail/RNG order and per-cell logic. The float64 ordering guard (`test_pooling::test_window_pool_arrays_matches_pandas_reference_in_float64`, using non-float32-exact values) independently pins the order/logic. The float32 precision change is therefore invisible on the golden set and only affects non-integer production magnitudes (the accepted trade-off). One deliberate behaviour change shipped alongside: `window_months <= 0` now fails loud (`ValueError`) at fit for all windowing models, replacing the pre-PR-2 accidental KeyError / silent-NaN. Risk retained at Tier 2 as documentation of the precision boundary; the acute trigger (a non-order-preserving rewrite) has passed.

> **Merged (2026-07-20, code-review #60 finding #6).** Two additions from the max-effort review: (1) the `_from_dataframe` code comment `"float64 block ... byte-identity with the pandas path"` (`model/frames/input.py`) is **now false** — `FeatureFrame.from_2d` immediately downcasts to float32, so the whole model layer (production df path included) computes on float32-rounded values; the comment is corrected in WS4. (2) The reach is a **reproducibility**, not merely precision, effect for non-float32-exact targets: `MixtureBaseline`'s global pool `v[v > 0]` and `ParametricHurdleConflictology`'s `pool == 0.0` / `pool > 0` zero-spike split are computed on float32 values, so a value that rounds across the 0 boundary changes the pool contents/size and reindexes the seeded `rng.choice` — the draws diverge from the pre-PR float64 path (still within the accepted FeatureFrame-canonical decision, but broader than "rounding").

> **Re-tiered 2→4 (2026-07-31, strategic review):** the acute non-order-preserving-rewrite trigger has passed — the numpy port merged and `test_golden.py` stayed byte-identical. Retained as documentation of the float32 precision boundary, not a live structural risk; kept Open as a standing boundary note.

---

### C-40: ADR source-path drift after the epic #47 reorg — eight ADRs cite deleted files, including the model-addition checklist — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-40 |
| Resolved | 2026-12-07 |
| Resolution | #207: every current-state reference in ADRs 003, 004, 008, 011, 012, 013, 018, 020, 021 and 022 now names the post-reorg file; ADR-012's checklist is rewritten from the files the #178 addition actually touched; ADR-013's coupling inventory is replaced. Remaining old paths are marked as history (ADR-001's move map, ADR-011's original snippets, ADR-020's context). No CICs or README lines named a missing file (checked by script). Residual: no automatic check was added, so a future reorg can drift the docs again; that is how this recurred three times. |
| Tier | 3 |
| Source | repo-assimilation (2026-09-09) |
| Trigger | When a contributor follows ADR-012 to add a new baseline model, or runs ADR-013's stated compliance command `grep -n "from views_pipeline_core" views_baseline/model/baseline.py` to verify the coupling contract — both target files deleted by the reorg, so the checklist misdirects and the verification cannot execute |
| Location | `docs/ADRs/012_model_addition_protocol.md:25,29,164`; `docs/ADRs/013_pipeline_core_coupling.md:27,30,35,38,41,49,143,154,171`; `docs/ADRs/011_rng_determinism_contract.md:138,148,181`; `docs/ADRs/003_authority_of_declarations_over_inference.md:155,157,162,197`; `docs/ADRs/020_views_frames_adapter_and_level_contract.md:28,100`; `docs/ADRs/004_rules_for_evaluation_and_stability.md:175`; `docs/ADRs/018_predictionframe_use_in_views_baseline.md:29`; `docs/ADRs/021_zero_magic_and_explicit_defaults.md:89`; `docs/CICs/ConflictologyModel.md`, `docs/CICs/MixtureBaseline.md`; the missing check in `docs/validate_docs.sh` |

The epic #47 reorg split `views_baseline/model/baseline.py` into `model/models/point/*.py` + `model/models/distributional/*.py` and `model/helpers.py` into `model/grid.py` + `model/frames/{input,output,pooling}.py`, but the ADR corpus was not swept. Eight ADRs and two CICs still give those paths as *current-state prescriptions*, not as history. Two sites are load-bearing rather than cosmetic: **ADR-012** is the authoritative model-addition checklist and its Step 1 reads `**File:** views_baseline/model/baseline.py`, also directing distributional models to "construct `PredictionFrame` objects directly" — the exact practice ADR-020's single-seam decision superseded; and **ADR-013** publishes a grep command against `model/baseline.py` as its compliance verification, so the coupling contract now has no working check. The drift is structurally invisible to the repo's own tooling: `docs/validate_docs.sh` validates header fields, template status, and cross-document links, but never that a **source path cited by a doc exists on disk**. Against a governance ratio of 3.3 lines of prose per line of source, a contributor's most likely first action is to trust the ADR over the tree.

See also C-21 and C-28 (the two prior, now-resolved drift instances — this is the third recurrence, and the first to survive because no check was added when they were closed). Part of causal cluster **K6 — Governance-doc drift**.

---

### C-51: the lint gate resolves an unpinned `ruff`, so an upstream release can red every open PR — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-51 |
| Resolved | 2026-12-07 |
| Resolution | The CI lint step runs `uvx ruff@0.15.0 check .`, and the dev group pins `ruff==0.15.0`, so CI and local lint use the same version (#207). A newer ruff is now a deliberate bump. Note: ruff skips the git-tracked `.py` files under `reports/` because `.gitignore` lists `reports/`; they are research scripts and are not linted (83 errors there under 0.15.0, found by the #208 review). |
| Tier | 4 |
| Source | expert-review (2026-09-09, #94 review addendum) |
| Trigger | When Astral stabilises or changes a rule in the selected `E`/`F`/`W`/`I` sets — every open PR goes red on code that passes locally under the dev-group ruff, with no repo change to bisect |
| Location | `.github/workflows/run_tests.yml` (`uvx ruff check .`, no version); `pyproject.toml` `[dependency-groups] dev` (`ruff>=0.8`, a floor with no ceiling) |

The lint job deliberately runs project-independently so it stays green when the project cannot resolve — which was the right call while `check` was red, and is why it was the only signal for five weeks. The cost is that it pins nothing: `uvx ruff` takes whatever is newest at job time, which is also a different version than the dev group installs locally. This is the "gate red for a reason nobody re-diagnosed" class the workflow header now spends ten lines apologising for, one layer up. Low tier because the failure is loud, immediate, and fixed by a one-line pin. **Discharge:** pin `uvx ruff@<version>` in step with the dev group.

---

### C-41: `scipy` is an undeclared runtime dependency of the shipped `evaluation` module — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-41 |
| Resolved | 2026-12-07 |
| Resolution | scipy is declared in `pyproject.toml` (`scipy>=1.11,<2`), added with MatryoshkaConflictology's knob search (ADR-024); the comment there names `evaluation/closeness.py` too. Found still Open in the #207 debt pass; closed as already fixed. Its secondary defect, the `model/distributions/__init__.py` docstring claiming "numpy + scipy", is corrected to "numpy only" (#207). |
| Tier | 4 |
| Source | repo-assimilation (2026-09-09) |
| Trigger | When `views-evaluation` (or anything else in the pipeline-core dependency tree) stops requiring `scipy` — this package imports it directly while declaring nothing, so the break arrives with no signal from our own metadata. **Not** on install: scipy is supplied transitively today via `views-baseline → views-pipeline-core → views-evaluation (scipy>=1.11,<2)`, verified at 1.15.1/1.17.1 in clean environments. |
| Location | `views_baseline/evaluation/closeness.py:18` (`from scipy.stats import energy_distance, wasserstein_distance`, module level); `pyproject.toml:31-43` (declares only `numpy`, `views-frames`, `views-pipeline-core`); `views_baseline/model/distributions/__init__.py:11` (docstring claims "numpy + scipy only" for a numpy-only package) |

`evaluation/closeness.py` imports scipy at module level and is packaged into the wheel (`[tool.hatch.build.targets.wheel] packages = ["views_baseline"]` ships all of `views_baseline/`), yet scipy appears in no dependency list. Neither declared dependency supplies it transitively: `views-pipeline-core` declares no scipy requirement, and `views-frames` declares `scipy>=1.11,<2` only under its **`docs` extra**, which a normal install does not pull. The module is not incidental — it is the closeness harness that operationalises ADR-022's "indistinguishable from conflictology" verdict (C2ST / Wasserstein / energy distance) and backs `reports/closeness_experiment/FINDINGS.md`, so the first person to independently re-run the epic #33 evidence from a published wheel is the one who hits it. The failure is currently masked everywhere it would be noticed: the `views_pipeline` conda env has scipy installed, and CI never reaches the test step (C-38). A secondary inaccuracy compounds the confusion: `model/distributions/__init__.py` advertises a scipy dependency for a package whose families are implemented purely in numpy.

See also C-17 (the same failure mode — an undeclared dependency working locally and only surfacing off the dev machine — previously registered for `views-frames` and resolved by declaring it). Part of causal cluster **K7 — Distribution / packaging**.

> **TRIGGER CORRECTED (2026-09-09, #94 review).** The entry claimed the import "raises
> `ModuleNotFoundError: scipy`" on a clean install because "views-pipeline-core declares no scipy
> requirement". Directly true, and misleading: `views-baseline -> views-pipeline-core ->
> views-evaluation` requires `scipy>=1.11,<2.0` (and `views-transformation-library`,
> `scikit-learn` and `pyod` do too, all reached the same way), so **scipy is installed on any real
> install of this package** — verified at 1.15.1 in the working env, and `tests/test_closeness.py`
> passes on it. The stated failure cannot fire on the install path the trigger names, and the
> "masked because CI never reaches the test step" clause is retired by #90.
>
> The residual defect is real but different, and smaller: `evaluation/closeness.py` imports scipy
> **directly** while declaring nothing, so the package depends on a transitive pin it does not
> control. If views-evaluation drops scipy, this breaks with no signal from our own metadata. That
> is dependency hygiene (PEP 508: declare what you import), not a live install failure — the tier
> stays 3 but the trigger becomes "when views-evaluation or pipeline-core stops requiring scipy",
> not "when anyone installs".

> **Tier lowered to 4 (from 3) — 2026-09-09, `review-rr` strategic.** The stated trigger was falsified — scipy arrives transitively via views-evaluation — leaving declaration hygiene with a remote trigger. Recorded here rather than in the Tier cell: the schema specifies that cell as a bare integer, and prose in it is where retired entries have twice gone unnoticed (C-27).

---

### C-09: Dependency topology rules enforced by convention only — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-09 |
| Tier | 3 |
| Resolved | 2026-12-07 |
| Resolution | `tests/test_pipeline_core_boundary.py` (#205) parses every module in `views_baseline/` and fails if any module other than `manager/baseline_manager.py` imports `views_pipeline_core`: at module level, inside a function, under `TYPE_CHECKING`, or by name in a string (importlib); a second test imports every other module in a fresh interpreter with `views_pipeline_core` blocked, which also catches a module that imports the manager. Guard audit on PR #206: the mutations that survived the first version are caught. Not caught: a module name built at runtime inside a function body, or `exec`. Residual: the other ADR-002 topology rules (e.g. direction of imports inside `model/`) stay convention-only, apart from the pandas guard (C-36) and the acyclic-import test. |
| Source | repo-assimilation (2026-06-01) |
| Trigger | When a contributor adds a module-level `from views_pipeline_core import ...` in any `model/` file — the foundation-layer testability guarantee (ADR-002, ADR-013) is silently broken with no CI feedback |
| Location | `views_baseline/model/` (entire package — 4 source files) |

(Original narrative, 2026-06-01; superseded by the resolution above.) ADR-002 and ADR-013 define strict dependency topology rules: `model/` must have zero module-level imports from views-pipeline-core. These rules are enforced only by code review. No `import-linter` config, ruff plugin, or CI grep check exists. ADR-013 explicitly notes this as a known gap and suggests a CI lint rule. A single forbidden import would break the foundation-layer testability guarantee — `test_baseline.py`, `test_catalog.py`, and `test_protocol.py` would fail in environments where pipeline-core is absent or broken, and the failure would be attributed to pipeline-core rather than the import violation.

> **Partial mitigation (2026-07-31):** an AST guard now walks all `Import` nodes and fails CI on a runtime `import pandas` in the model layer (C-36 resolution, `tests/test_falsification_reorg_principles.py`) — concrete enforcement of one topology rule. The general “no module-level `views_pipeline_core` import in `model/`” rule remained convention-only (no import-linter). Kept Open then; resolved 2026-12-07 (#205).

---

### C-02: `_evaluate_sweep` method has no test coverage — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-02 |
| Resolved | 2026-05-19 |
| Resolution | `test_manager_evaluate_sweep` added in `tests/test_baseline_manager.py`. Verifies that `_evaluate_sweep` loads data and delegates to `_generate_predictions`, returning identical output to direct model invocation. |

---

### C-04: `artifact_name` parameter silently ignored in evaluate/forecast — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-04 |
| Resolved | 2026-05-19 |
| Resolution | `if artifact_name:` branching implemented in both `_evaluate_model_artifact` and `_forecast_model_artifact`, following the stepshifter pattern. Tested by `test_uses_specified_artifact_timestamp` in `tests/test_falsification_ship_readiness.py`. |

---

### C-01: Version floor admits unreleased views-pipeline-core — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-01 |
| Resolved | 2026-04-28 |
| Resolution | views-pipeline-core bumped to `v2.3.0` (commit `0f87358`) on its `fix/C-59-cached-data-path-coupling` branch. Both branches ship together; the `>=2.3.0` floor in `pyproject.toml` now resolves correctly. |

---

> **Archived from Open (2026-07-31, strategic review).** The entries below were resolved-and-merged to `main`/`development` (verified against the working tree) but had been left in Open by now-stale “stays Open until merge” caveats. Relocated verbatim — full narratives and status trails preserved. C-17 is resolved as *superseded by C-38*.

---

### C-08: Duplicated lazy `PredictionFrame` import in distributional predict() methods

| Field | Value |
|-------|-------|
| ID | C-08 |
| Tier | 4 |
| Source | repo-assimilation (2026-06-01) |
| Trigger | When views-pipeline-core renames or restructures the `data.prediction_frame` module path — both lazy import sites must be updated simultaneously, and omitting one produces a `ModuleNotFoundError` only when that specific model's `predict()` is exercised |
| Location | `views_baseline/model/baseline.py:259,380` |

`ConflictologyModel.predict()` and `MixtureBaseline.predict()` each contain an identical lazy import: `from views_pipeline_core.data.prediction_frame import PredictionFrame`. The duplication is mandated by ADR-002 (no module-level pipeline-core imports in `model/`) and acknowledged in ADR-002 and ADR-013. The risk is low — Python's module cache makes it functionally equivalent to a single site — but the pattern scales linearly with each new distributional model (ADR-012 Step 1 requires it). Currently mitigated by the fact that both sites are tested by the distributional model tests.

---

### C-10: `seed` is never forwarded from config to the distributional models (config/sweep seed silently ignored)

| Field | Value |
|-------|-------|
| ID | C-10 |
| Tier | 2 |
| Source | repo-assimilation (2026-06-01); mechanism corrected + re-tiered via model-review of white_ranger (2026-06-25) |
| Trigger | When any config or WandB sweep sets `seed` for `ConflictologyModel`/`MixtureBaseline` (e.g. white_ranger's sweep over `[42, 123, 456]`) — the value is silently dropped and the model always uses the hardcoded default `seed=42`. Seed sweeps are therefore inert (every leg identical), and any config-declared non-42 seed produces results that differ from the declared config with no warning |
| Location | `views_baseline/model/catalog.py` `_get_conflictology_model` / `_get_mixture_model` — **neither factory passes `seed=` to the constructor**; `views_baseline/model/baseline.py` (`seed: int = 42` default; `np.random.default_rng(self.seed)`); `views_baseline/infrastructure/reproducibility_gate.py` `ALGORITHM_GENOMES` (`seed` absent → not audited). Evidence: `views-models/models/white_ranger/configs/config_sweep.py` (inert `seed` sweep) |

**Mechanism corrected (2026-06-25):** the original entry framed this as "seed is not *audited*, so a *misspelled* key defaults." The actual defect is stronger — the catalog factory methods for both distributional models omit `seed` entirely, so `config["seed"]` **never reaches the model constructor**; both models always use the hardcoded default `42` regardless of what the config (correctly spelled or not) declares. Consequences: (1) a WandB **seed sweep is a no-op** — white_ranger sweeps `seed ∈ {42, 123, 456}` and every leg produces identical draws, which can support a false "results are seed-robust" conclusion; (2) any deployed baseline that declares `seed != 42` silently diverges from its own config. white_ranger is correct only by accident (its `seed: 42` equals the default). Re-tiered from 3 to 2: the failure is **silent** (no error), **already realized** (the sweep is inert now), and can produce **misleading experimental conclusions** about seed sensitivity. Fix is small: forward `seed=self.config.get("seed", 42)` in both factories, and add `seed` to `ALGORITHM_GENOMES` so it is audited (ADR-014 §4). Under investigation on a dedicated fix branch (2026-06-25).

See also C-14/ADR-014 (the reproducibility-gate contract this should extend to `seed`).

> **Status (2026-06-25):** fixed in the working tree (`fix/distributional-seed-not-forwarded`) under **ADR-021** — the catalog forwards `config["seed"]` strictly, `seed` is a required+audited `ALGORITHM_GENOMES` key, and a single `DEFAULT_SEED` sentinel backs direct construction. Enforced by `tests/test_falsification_seed_wiring.py`, catalog forwarding + param-completeness tests, and a gate rejects-missing-seed test (114 green). Stays Open until the **coordinated merge** with views-models #233 (declare `seed` in the 9 configs) lands together.
>
> **RESOLVED (2026-07-17):** merged — views-models#234 (declares `seed`, commit `d1187be`) then views-baseline#31 (genome + strict forward, merge `506523b`) landed on `development` in the safe order. All 20 distributional configs now declare `seed`; the fix is live.

---

### C-15: Dead `build_prediction_grid` DataFrame builder retained and tested post-migration

| Field | Value |
|-------|-------|
| ID | C-15 |
| Tier | 4 |
| Source | repo-assimilation (2026-06-05) |
| Trigger | When a contributor adds a sixth model or modifies output handling and reuses `build_prediction_grid()` believing it is a supported output path — they build on a helper that no production code path exercises after the PredictionFrame migration |
| Location | `views_baseline/model/helpers.py:12-48` (`build_prediction_grid`); `tests/test_helpers.py` (`test_build_prediction_grid_empty`) |

`build_prediction_grid()` — the legacy DataFrame builder that returns a MultiIndexed `pred_{target}` frame — is retained in `helpers.py` and still carries a unit test for its empty case, but is **called by nothing** in production after PR #15 (all models now use `build_prediction_frame()` → `dict[str, PredictionFrame]`). ADR-018 documents it as "retained for reference, called by nothing." The risk is purely drift: a maintainer reading `helpers.py` may infer a live DataFrame output path still exists, because the function is present and green-tested. No correctness or reliability impact; single-developer scope. Candidate for deletion or an explicit `@deprecated`/docstring marker disambiguating it from `build_prediction_frame()`.

---

### C-16: views-baseline un-migrated to the extracted `views-frames` PredictionFrame (governed break; DIP/SDP root cause)

| Field | Value |
|-------|-------|
| ID | C-16 |
| Tier | 2 |
| Source | repo-assimilation (2026-06-24) |
| Trigger | When any model's `predict()` executes against a `views-pipeline-core` that carries #188/PR #206 (the local editable checkout is already on `development` past #206; any clean install resolving to 3.0.0 likewise) — `PredictionFrame.__init__()` raises `TypeError: got an unexpected keyword argument 'identifiers'`, because the constructor is now the `views_frames` leaf `(y_pred, index: SpatioTemporalIndex(time, unit, level), metadata=None)` while the code passes `identifiers={...}` |
| Location | `views_baseline/model/helpers.py:136` (`build_prediction_frame`), `views_baseline/model/baseline.py:285` (`ConflictologyModel.predict`), `views_baseline/model/baseline.py:402` (`MixtureBaseline.predict`); contract also asserted in `README.md:38,70`; protocol return typed `-> dict` not `dict[str, PredictionFrame]` at `views_baseline/model/protocol.py:23,41` |

This is **not accidental dependency drift** but an un-adopted **governed platform migration**: the platform's Frame types were extracted into a standalone `views-frames` package (the "frames replace dataframes" program; ADR-017/018/019), and `views-pipeline-core` #188 (PR #206) retires its local `PredictionFrame` to re-export the `views_frames` leaf — a breaking change destined for pipeline-core **3.0.0**. The local editable `views-pipeline-core` checkout is already on `development` past #206 (its `prediction_frame.py` is now `from views_frames import PredictionFrame`), so the suite is **26/98 red in this env** even though pip metadata still reads `2.3.0`; the 72 green tests are exactly those that never construct a real frame. The failure is loud (`TypeError`) and total, not silent — hence Tier 2, not Tier 1. The **root cause is architectural, not a version number**: the model layer depends directly on the *concrete, volatile* platform leaf, constructing it inline at three sites, and baseline owns no boundary abstraction of its own (a DIP/SDP/SAP violation — high-level policy depending toward the least-stable component). That is why C-01, this break, and the pending FeatureFrame *input* migration are the same root cause surfacing repeatedly. The fix is a baseline-owned frames boundary (one adapter), not a pin bump alone. Specced and tracked by **views-baseline #21** (lockstep with pipeline-core #188).

See also C-01 (RESOLVED — its resolution rationale is invalidated here), C-08 (the lazy-import workaround the boundary adapter subsumes), C-05/C-14 (the same input/output complecting), C-17 (dependency-declaration hygiene), C-18 (level-inference correctness), C-19 (scattered construction / OCP), and D-04/D-06. Tracked by GitHub issue #21.

---

### C-17: `views-frames` undeclared and pin admits the breaking pipeline-core release

| Field | Value |
|-------|-------|
| ID | C-17 |
| Tier | 2 |
| Source | expert-review (2026-06-24) |
| Trigger | When `poetry update`/`poetry lock` or a clean install resolves dependencies — `views-pipeline-core` may resolve to the breaking `3.0.0` (admitted by `<=3.0.0`), and `views-frames` (now the owner of the core `PredictionFrame`/`SpatioTemporalIndex`/`SpatialLevel` types) is not declared at all, so the break is pulled in with no lockfile or contract-test guard |
| Location | `views_baseline/pyproject.toml:11-13` (`[tool.poetry.dependencies]`, single dep `views-pipeline-core >=2.3.0,<=3.0.0`; no `views-frames`) |

`pyproject.toml` declares exactly one runtime dependency and pins it `>=2.3.0,<=3.0.0` — a range whose upper bound *includes* the release (3.0.0) that retires the old `PredictionFrame` (C-16). The package that now owns the data structures flowing through the entire system, `views-frames`, is undeclared, so its version floats uncontrolled in any environment that has it transitively. There is no committed lockfile guarantee and no contract test that constructs the *real* leaf, so in a clean install pinned at 2.3.0 the break is invisible until 3.0.0 lands. This is a Stable-Dependencies / Stable-Abstractions failure: baseline depends toward an unmanaged, volatile surface. Mitigation (none applied yet): declare `views-frames` with a compatible range, bump the pipeline-core pin to `>=3.0.0,<4.0.0` per #21, commit the lockfile, and add one canary test that builds a real `views_frames.PredictionFrame` through the boundary adapter.

See also C-16 (the realized break), C-01 (RESOLVED — same pin-discipline class).

> **SUPERSEDED (2026-07-31, strategic review):** the trigger references `poetry update`/`poetry lock`, but the repo migrated to hatchling / PEP 621 / uv this session, so that trigger is obsolete; and the mitigation this entry asked for — declare `views-frames`, bump the pin to `>=3.0.0,<4.0.0` — is now applied in `pyproject.toml`. The forward risk (the required 3.0.0 is absent from PyPI) is carried by **C-38**. Resolved as superseded, not by pin change alone.

---

### C-18: Spatial-level mislabel if `SpatialLevel` is inferred from the positional entity index

| Field | Value |
|-------|-------|
| ID | C-18 |
| Tier | 2 |
| Source | expert-review (2026-06-24) |
| Trigger | When the #21 migration derives `SpatialLevel` from `df.index.names[1]` (e.g. `_level_from_entity_idx`: `"country_id"→CM`, else `PGM`) rather than from the declared `loa`, and a loader later renames the entity level (`priogrid_gid`/new alias), flips index order, or introduces a third level — the output `PredictionFrame` is stamped with the wrong `SpatialLevel` and no error is raised |
| Location | Prospective per #21 at `views_baseline/model/helpers.py:~138` and `views_baseline/model/baseline.py:285,402`; positional-index root at `views_baseline/model/baseline.py:30-31,83-84,143-144,223-224,329-330` |

The #21 spec derives the required `SpatialLevel` by string-matching the entity index name (`df.index.names[1]`). This is the same unvalidated positional-index assumption already tracked as C-05, but with a new and more dangerous consequence: the level is now *written into the output frame's identity*. A fall-through default (`else PGM`) means a renamed or reordered entity level produces a frame labelled `PGM` when it is `CM` (or vice versa) — a **silent mislabel** that downstream evaluation, aggregation, and joins consume as truth. Impact is Tier-1-shaped (silent output incorrectness, no signal); it sits at Tier 2 because the likelihood is gated on *how* #21 is implemented — the risk is fully preventable by single-sourcing the level. ADR-003 ("authority of declarations over inference") favours deriving from the declared `loa`; #21 chose inference; the two are independent sources of truth for one fact and can disagree. Mitigation: derive `level` once from a single source, and assert `df.index.names == (time_idx, entity_idx)` **and** `loa ⇔ entity_idx` agreement at the model boundary, raising on mismatch.

See also C-05 (acute new instance of the same positional-index root cause) and D-05 (the declared-vs-inferred level disagreement).

---

### C-23: `value_fn` invoked once per horizon step though point baselines are constant across the horizon

| Field | Value |
|-------|-------|
| ID | C-23 |
| Tier | 4 |
| Source | pr-review (2026-06-24) |
| Trigger | When a point model's `value_fn` becomes non-trivial (e.g. a per-cell computation rather than a constant or a `.loc` lookup) — `build_prediction_frame` calls it `output_length` times per entity even though the value is identical across the forecast horizon, so the redundancy becomes a real cost |
| Location | `views_baseline/model/helpers.py` `build_prediction_frame` inner loop (`for _ in time_ids: values[idx, 0] = value_fn(cid, target)`) |

Point baselines are constant across the horizon, so `value_fn(cid, target)` returns the same value for every `tid`; calling it once per `(cid, target)` and broadcasting across `time_ids` would be equivalent. Correct as written and negligible today (the `value_fn`s are constants or single `.loc` lookups); flagged only so it is revisited if a point model with an expensive `value_fn` is ever added. Any change must preserve the entity→time→target fill order (ADR-011).

> **Status (2026-06-25):** resolved in the working tree by tech-debt-cleanup — `value_fn` is now evaluated once per `(entity, target)` and filled across the horizon (helpers.py `build_prediction_frame`), preserving the ADR-011 order and all values (104 tests green). Stays Open until merge.

---

### C-24: Promoting `seed` to a required genome key without updating downstream configs is a config-time outage

| Field | Value |
|-------|-------|
| ID | C-24 |
| Tier | 3 |
| Source | expert-review (2026-06-25) |
| Trigger | When the C-10 fix promotes `seed` to a **required** key in `ALGORITHM_GENOMES` (the ADR-003-correct end state) and ships **before** the distributional views-models configs that omit `seed` are updated — `audit_manifest` raises `MissingHyperparameterError` for every one of them, converting the silent C-10 bug into a hard config-time failure of all distributional baseline runs |
| Location | `views_baseline/infrastructure/reproducibility_gate.py` (`ALGORITHM_GENOMES` for `ConflictologyModel`/`MixtureBaseline`); downstream `views-models/models/{lucid_dream + the 8 MixtureBaseline models}/configs/config_hyperparameters.py` (currently omit `seed`) |

The correct long-term resolution of C-10 is to *declare* `seed` in the genome so `audit_manifest` validates it (ADR-003 declarations-over-inference; ADR-014 gate). But `seed` is currently optional-with-default, and ~9 distributional configs don't set it — making it required raises the gate for all of them at config time. This is a sequencing hazard, not a reason to avoid the genome change: forward `seed` as optional-with-default first (the C-10 code fix), then promote it to required only in a **coordinated views-baseline + views-models PR pair** after every distributional config sets `seed`. See also C-10 (the bug), C-14/ADR-014 (the gate contract), D-07.

> **Status (2026-06-25):** ADR-021 chose the declared-required end state directly (no optional-with-default interim), so the sequencing is now live: **views-models #233** filed to declare `seed` in the 9 configs that omit it; the views-baseline side (genome + strict forward) is ready on `fix/distributional-seed-not-forwarded`. **Must land together** — if views-baseline merges first, `audit_manifest` rejects those 9 configs (the intended loud failure, but only wanted post-config-update).
>
> **DISCHARGED (2026-07-17):** the coordinated merge completed in the safe order (views-models#234 first, then views-baseline#31) — no config-audit outage occurred.

---

### C-25: Fix that re-hardcodes the default seed `42` creates a third divergent copy

| Field | Value |
|-------|-------|
| ID | C-25 |
| Tier | 4 |
| Source | expert-review (2026-06-25) |
| Trigger | When the C-10 fix forwards `seed=self.config.get("seed", 42)` in the catalog and a later change alters the constructor default (`seed: int = 42` in `baseline.py`) without updating the catalog literal — catalog-built models silently use a different default than directly-built ones |
| Location | `views_baseline/model/baseline.py` (`seed: int = 42` in `ConflictologyModel.__init__` and `MixtureBaseline.__init__`) + the proposed `catalog.py` `get("seed", 42)` |

The default `42` already appears twice in `baseline.py`; the naive C-10 fix would add a third copy in `catalog.py`. Mitigation is trivial and should be part of the fix: introduce one module-level `DEFAULT_SEED = 42` referenced by both constructors and the catalog, so the default has a single source. See also C-10, D-09.

> **Status (2026-06-25):** resolved in the working tree — a single `DEFAULT_SEED = 42` in `baseline.py` backs both constructor defaults; the catalog reads `config["seed"]` strictly (no duplicated literal). `grep '= 42' views_baseline/model/` returns only the one definition.
>
> **RESOLVED (2026-07-17):** merged in views-baseline#31 (`506523b`).

---

### C-26: `ParametricHurdleConflictology` positive-part family can emit negative magnitudes (ℝ-support gumbel, no floor)

| Field | Value |
|-------|-------|
| ID | C-26 |
| Tier | 2 |
| Source | review-diff (2026-07-18, epic #33 S6) |
| Trigger | When a positive-part family whose support includes negatives (today `gumbel`; tomorrow any new `CONTINUOUS_FAMILIES` member, or a negative-capable transform) is fit and its samples are routed to output **without** passing through `clamp_floor` — the model emits negative conflict magnitudes, which no error signals and which silently distort the S8 closeness metrics against (non-negative) conflictology |
| Location | `views_baseline/model/baseline.py` (`ParametricHurdleConflictology.predict`, positive-part draw); `views_baseline/model/distributions.py` (`EMIT_FLOOR`/`clamp_floor`) |

The hurdle model's docstring calls `family` a "continuous **positive-part** family", but `scipy`/`numpy` `gumbel_r` has support on all of ℝ: its left tail draws below zero directly for `transform="none"`, and via `expm1(x)∈(-1,0)` for `x<0` under `transform="log1p"` (the `clamp_log`/`EMIT_LOG_CEIL` guard bounds only the *upper* tail). For a window with a heavy outlier the fitted gumbel `loc` goes negative and ≈40% of positive-part draws are negative pre-floor. A distributional baseline emitting negative fatalities violates the implicit non-negativity contract and biases the very metrics S8 uses to rank families. It went undetected because `test_hurdle_log1p_round_trips_to_raw_scale` asserted non-negativity but passed only *probabilistically* (~0.15% flake at seed 42). This is Tier 2 not Tier 1: the impact is silent output incorrectness, but the trigger is confined to the ℝ-support families and the fix closes it deterministically. See also C-20 (zero-sample PF), C-13 (sample-count validation) as sibling numeric-boundary guards.

> **Status (2026-07-18):** resolved in the working tree (same story, S6) — added a single-sourced `EMIT_FLOOR = 0.0` + `clamp_floor()` in `distributions.py` (mirror of `EMIT_LOG_CEIL`/`clamp_log`, WARN on floor), applied to the positive-part draws on the raw emitted scale in `ParametricHurdleConflictology.predict`. Guarded by `test_clamp_floor_*` unit tests and a deterministic `test_hurdle_gumbel_floors_negative_tail_to_nonnegative` (heavy-outlier window forces gumbel `loc<0` so the floor genuinely engages). Floor policy recorded in ADR-022 §3. 148 tests green, ruff clean.

---

### C-28: Governance-doc drift after the parametric-baseline epic (stale model/test counts + current-state claims)

| Field | Value |
|-------|-------|
| ID | C-28 |
| Tier | 3 |
| Source | review-base-docs (2026-07-18, epic #33 close-out) |
| Trigger | When a contributor or reviewer relies on a governance doc's current-state claim to scope work — e.g. reads `CICs/BaselineModelCatalog.md` to learn which classes the catalog imports/returns, or ADR-010/017/018 to confirm the return-type invariant, or a contributor-protocol "five model classes" enumeration — and acts on the stale count (under-tests a new model, mis-lists imports, mis-scopes a protocol touch) |
| Location | `docs/ADRs/{000,005,009,010,017,018}`, `docs/CICs/{BaselineModelCatalog,ReproducibilityGate,BaselineForecastingModelManager}.md`, `docs/INSTANTIATION_CHECKLIST.md`, `docs/contributor_protocols/{carbon_based_agents,silicon_based_agents,hardened_protocol_template}.md` |

Adding `ParametricConflictology` + `ParametricHurdleConflictology` (now **7** model classes, not 5) and running the epic (**165** tests across **14** files, not the documented "51 across 4") left standing current-state claims stale. **High** items are claims now factually wrong: "all 5/five baseline models return `dict[str, PredictionFrame]`" (ADR-010:27, ADR-017:35, ADR-018:27 — 7 do); the `BaselineModelCatalog` CIC's imports list (5 classes; code imports 7) and its "`list_models()` returns all 5" test-alignment rows; the `ReproducibilityGate` CIC's "All 5 model names are registered". **Medium** items are present-tense "five model classes" package descriptions and the (largely pre-existing) "51 tests across 4 files" counts. **Explicitly out of scope** (immutable per ADR-000): historical/decision records and dated snapshots that were accurate when written (ADR-002/003/008/011/020/021 model-pair references; ADR-010:11 "As of 2026-06-02…"; ADR-018:11 "98 tests"; ADR-020:18 "26/98 red"). See also C-21 (governance docs describing removed dispatch — the same drift class).

> **Status (2026-07-18):** resolved in the working tree — current-state claims corrected and brittle counts reworded to be durable (e.g. "every baseline model" rather than a hardcoded count) in the same pass; historical/dated records left intact per ADR-000. `docs/validate_docs.sh` green.

---

### C-29: No golden/characterization test pins the distributional sampling output (reproducibility tests are determinism-only)

| Field | Value |
|-------|-------|
| ID | C-29 |
| Tier | 2 |
| Source | test-review (2026-07-19) |
| Trigger | When a future refactor alters the RNG draw order or per-cell draw logic in `helpers.sample_prediction_grid` or a model's `draw_cell` closure while preserving output shape and marginal distribution — the change ships silently because every existing test still passes |
| Location | `tests/test_parametric.py`, `tests/test_baseline.py` (distributional predict tests); `views_baseline/model/helpers.py::sample_prediction_grid` |

The "reproducibility" tests (`test_reproducible_under_seed`, `test_no_hurdle_zinb_reproducible`, `test_hurdle_reproducible_under_seed`, `test_mixture_predict_reproducible`) build **two instances of the current code with the same seed and assert they agree** — verifying **determinism, not regression**. Both runs use whatever the current sampling does, so a draw-path change that keeps shape + marginal distribution passes all 174 tests. This is exactly the risk class of the `sample_prediction_grid` extraction (C-03/C-19 fix): its real safety came from mechanical faithfulness + the shape/distribution tests, not these self-referential "byte-identity" tests. Fix: a golden/characterization test — fixed seed + fixed tiny window → assert the exact `y_pred` array (or hash) for `ConflictologyModel`/`MixtureBaseline`/`ParametricConflictology`/`ParametricHurdleConflictology`. See also C-03/C-19 (the refactor this would guard), C-25/C-10 (the seed contract these depend on).

> **Status (2026-07-19):** **resolved in the working tree** — `tests/test_golden.py` added, pinning the exact `y_pred` of all four distributional models on a fixed seed + fixed window (`assert_array_equal` for the count families, `assert_allclose` for gamma). A draw-path change now fails loudly. Verified: 185 tests pass, ruff clean.

---

### C-31: Model layer depends on concrete pandas on the INPUT path; no FeatureFrame boundary (DIP — input side)

| Field | Value |
|-------|-------|
| ID | C-31 |
| Tier | 3 |
| Source | falsify (2026-07-20, PR-1 reorg principles audit — probe P1; folds P4) |
| Trigger | When an upstream producer switches the model input from a pandas `DataFrame` to a `views_frames.FeatureFrame` (the ADR-019 / PR-2 migration, issues #52–#58), every model `fit()`/`predict()` breaks because they read the concrete `df.index`/`groupby`/`.loc` API directly — there is no boundary adapter to absorb the switch |
| Location | `views_baseline/model/models/point/{zero,locf,average}.py`, `views_baseline/model/models/distributional/{conflictology,mixture,parametric_hurdle,parametric}.py`, `views_baseline/model/frames/pooling.py` — 8 modules `import pandas`; ~40 concrete-pandas call sites in `models/`. Guard: `tests/test_falsification_reorg_principles.py::test_dip_model_classes_do_not_import_pandas` (strict xfail) |

The PR-1 reorg established the screaming-architecture layout but is behaviour-preserving — it did **not** invert the pandas dependency. High-level model logic still imports and operates on the concrete pandas `MultiIndex` (`df.index.get_level_values`, `groupby(...).tail`, `.xs`, `.loc`), so the model layer depends toward a concrete, external data representation rather than a baseline-owned abstraction (a DIP violation on the *input* side — the mirror of C-16's now-resolved *output*-side leaf coupling). Consequence: baseline is a **high-effort** consumer of any platform input-format change (unlike adapter-fronted engines). This is the architectural gap ADR-019 / PR-2 (`to_feature_frame` adapter + numpy-on-FeatureFrame internals) is designed to close; a `strict=True` xfail ratchets it — it flips to a hard failure the moment PR-2 removes pandas from the model classes, forcing conversion to a permanent guard. **Secondary (P4, screaming architecture, Tier-4 cosmetic):** `frames/pooling.py` currently takes a `pd.DataFrame` and returns numpy dicts — it never touches a `views_frames` Frame, so its placement under `frames/` (the frame-boundary folder) screams the wrong responsibility until PR-2 S6 makes `window_pool` Frame-native. Mitigation: the PR-2 `to_feature_frame` boundary adapter (issue #52) confines pandas to one module; internals run on the FeatureFrame's numpy arrays.

See also C-16 (output-side DIP/SDP root cause, resolved via the `to_prediction_frames` seam), C-19 (the sibling OCP coupling), C-01 (direct MultiIndex consumption), ADR-019 (proposed → to be accepted in PR-2/S11). Same DIP/SDP root-cause family as C-16.

> **Resolved (2026-07-20, PR-2 S5–S9).** The DIP boundary is built: `to_feature_frame`
> (`model/frames/input.py`) is the single pandas reader; `window_pool` and every model
> fit/predict run on the FeatureFrame's numpy panel. No model module imports pandas at
> module scope (only under `TYPE_CHECKING`); pandas is confined to the lazy import inside
> `to_feature_frame`. The ratcheting guard flipped to a permanent passing test
> (`test_dip_model_layer_has_no_runtime_pandas_import`), and the folded P4 is resolved —
> `frames/pooling.py` is now Frame-native (`test_screaming_frames_package_is_only_about_frames`).
> ADR-019 accepted. Models accept `pd.DataFrame | FeatureFrame`; both routes are exactly
> equivalent (`test_dual_input.py`). Residual: the pure-FeatureFrame path has no upstream
> producer yet (architectural readiness, not a defect).

---

### C-33: Pooling models silently propagate NaN targets (NaN-skipping lost in the numpy port)

| Field | Value |
|-------|-------|
| ID | C-33 |
| Tier | 2 |
| Source | code-review (2026-07-20, PR #60 findings #2/#3) |
| Trigger | When `fit()` runs on a panel whose training window (`time <= train_end`) contains a NaN target value — a unit entering/leaving the panel, a missing boundary month, or a gappy feature. |
| Location | `views_baseline/model/frames/pooling.py:window_pool_arrays`; `views_baseline/model/models/point/locf.py:47`, `average.py:51` |

The pandas→numpy port dropped the pre-PR NaN tolerance. OLD `LocfModel` used `groupby(entity)[targets].last()` (last **non-null** value per target); the numpy port takes `window_pool(...,1)` then `pools[cid][t][0]` — the literal last row, NaN or not (and forces all targets to one row). OLD `AverageModel` used pandas `.tail(w)[targets].mean()` (skipna, divides by non-NaN count); the numpy port uses `np.ndarray.mean()`, which propagates NaN and divides by the full window. By extension the Conflictology/parametric/Mixture pools resample/fit on NaN too. A single NaN in a training window therefore becomes a NaN (or garbage) forecast **with no error signal**. Not silent enough to be Tier 1 — a NaN forecast surfaces as NaN evaluation metrics downstream — and likelihood is gated (VIEWS target panels are mostly dense), hence Tier 2. The one NaN-window test was replaced by a `window_months=0` fail-loud test, so NaN-in-window is now covered by neither the old nor the new suite. **Remediation (chosen: fail-loud):** a shared NaN guard in `window_pool_arrays` raises `ValueError` when a pooled value is NaN (WS1). Cross-ref C-32 (same numpy-port cluster), C-31.

> **Resolved (2026-07-20, re-review + fix).** A follow-up max-effort code-review found the WS1 guard was **incomplete**: `tail_pools` guarded only each entity's tail, but `MixtureBaseline`'s global pool consumes the *whole* train panel and silently dropped NaN there (`NaN > 0` is False) — empirically reproduced. Maintainer chose **fail-loud, whole-fit, everywhere**: the guard now also raises on any NaN in Mixture's global-pool source (`mixture.py` fit). Both tail and global paths fail loud; tested by `test_nan_in_training_window_fails_loud` (in-tail) + `test_mixture_nan_outside_window_fails_loud` (out-of-tail).

---

### C-34: predict/fit over-use the full input adapter — target-column precondition + wasted N×F lift

| Field | Value |
|-------|-------|
| ID | C-34 |
| Tier | 3 |
| Source | code-review (2026-07-20, PR #60 findings #1/#7/#8) |
| Trigger | When a caller passes `predict()` (or `ZeroModel.fit()`) a frame that omits a declared target column — a features-only or targets-not-yet-merged forecast frame; or when profiling a large-`pgm` predict. |
| Location | all 7 `views_baseline/model/models/**` predict/fit sites; `views_baseline/model/frames/input.py:_from_dataframe` |

Every `predict()` calls `to_feature_frame(df, targets)` even though it uses only `ff.index.level` (distributional) or `level` + predict-frame entities (point) — never the target **values**. Two consequences: (a) `_from_dataframe` reads `df[targets]` and raises `ValueError: missing required target column(s)` if a target column is absent — a **new precondition** the old index-only predict didn't have, which is worst for `ZeroModel` (whose entire purpose is data-independence, now data-dependent at both fit and predict — empirically verified to raise); (b) an N×F float64 block + N×F float32 block is built and discarded on every predict, ×7 models. Fails loud (not silent) and the standard VIEWS queryset carries the columns, so Tier 3 (contract widening + wasted work + test gap), not Tier 2. **Remediation:** a light `to_index(x,*,loa) -> (level, time, unit)` boundary that reads only the index; predict uses it; `ZeroModel.fit` stops requiring target columns (WS2). Cross-ref C-31 (the DIP boundary), C-07.

> **Resolved (2026-07-20, WS2 + re-review refinement).** `to_index` landed; point predict uses it, and the re-review added an even lighter `to_level(x,*,loa) -> SpatialLevel` for the 4 distributional predicts (they need only the level, not the identifier arrays `to_index` was building and discarding). Target-less predict is tested (`test_predict_does_not_require_target_columns`, now with a grid-shape assertion) and `ZeroModel` is data-independent again (`test_zero_model_is_data_independent`). Residual (accepted, C-34-adjacent): predict no longer errors on a *misnamed* target column — a silent-success where an error used to surface — the intended column-agnostic tradeoff.

---

### C-35: Input boundary missing guards — multi-sample frame truncated; float/NaN index corrupted

| Field | Value |
|-------|-------|
| ID | C-35 |
| Tier | 2 |
| Source | code-review (2026-07-20, PR #60 findings #4/#5) |
| Trigger | When a caller passes a directly-constructed `(N, F, S>1)` FeatureFrame as observed input (ADR-019 dual-input allows it); or a DataFrame whose time/entity index level is float-typed and contains NaN (common after a merge/reindex). |
| Location | `views_baseline/model/frames/input.py:_validate_feature_frame` (S), `_from_dataframe:100-101` (index cast), `panel:135` (S slice) |

Two silent boundary holes. (1) `_validate_feature_frame` checks loa↔level and target presence but **not** `sample_count`; `panel` then does `col[:, 0]`, so a multi-sample FeatureFrame is silently reduced to its first sample and every model fits/pools on sample 0 only — wrong result, no error. The df-lift path is always `S==1`, so only a directly-passed frame hits it. (2) `_from_dataframe` hard-casts both index levels with `.to_numpy(dtype=np.int64)` **before** views_frames' identifier validation runs, so a NaN in a float-typed index maps to a platform garbage id (e.g. `-9223372036854775808`) that flows into `entities_at`/`window_pool` and mis-keys the grid — bypassing the very NaN-rejection views_frames provides. Both are silent-corruption paths with low VIEWS likelihood (int ids, df path), hence Tier 2. **Remediation:** `S==1` guard in `_validate_feature_frame`; integer-dtype + NaN-free validation before the int64 cast in `_from_dataframe` (WS1).

> **Resolved (2026-07-20, re-review + fix).** The WS1 index guard was **partial** — `lvl.hasnans` caught NaN but not a fractional float (`2.9 -> 2`) or an out-of-int64-range value, which still silently truncated to a garbage id (the exact thing the guard's message claimed to prevent). Now `_index_arrays` requires an **exact integer cast** (`np.array_equal(raw.astype(int64), raw)`), rejecting NaN, non-integer, and overflow. Tested by `test_from_dataframe_rejects_nan_index` + `test_from_dataframe_rejects_fractional_index` + `test_rejects_multisample_featureframe`.

---

### C-36: PR-2 reorg guard tests under-verify their claims

| Field | Value |
|-------|-------|
| ID | C-36 |
| Tier | 3 |
| Source | code-review (2026-07-20, PR #60 findings #10/#11/#12) |
| Trigger | When a future change relies on these guards to catch a regression: a model reintroducing a float64 DataFrame fast-path; an in-`fit` `import pandas`; or a `catalog.py` registry refactored to a dict comprehension. |
| Location | `tests/test_dual_input.py:48`; `tests/test_falsification_reorg_principles.py:90` (DIP), `:116` (OCP) |

Three guards give false confidence. (1) The headline df≡FF equivalence test is near-tautological — both branches converge to the same float32 lift (`to_feature_frame`) and the dummy data is float32-exact integers, so a float64 df fast-path divergence would still compare equal. (2) The DIP AST guard scans only `ast.parse(...).body` (module top-level), so an in-function `import pandas` in a model — a genuine runtime DIP violation — is invisible and `offenders==[]` stays green. (3) The OCP strict-xfail measures the max size of any top-level dict **literal** in `catalog.py`; a still-hardcoded registry built via a dict comprehension or `dict(...)` drops the count to 0, flipping the strict-xfail to a false XPASS ("OCP resolved"). Maintainability/false-confidence, hence Tier 3. **Remediation:** non-float32-exact equivalence case; DIP guard walks all `Import` nodes; OCP check robust to comprehensions (WS3).

> **Re-review note (2026-07-20).** The WS3 float32-equivalence fix was itself **still tautological** — the re-review empirically proved the output `PredictionFrame` is always float32, so `out.values == np.float32(val)` holds regardless of the internal path. Fixed properly by asserting on the **fitted state** (`model.last_observations[cid][t]`, which carries the internal-path precision), not the output. The DIP-guard (now walks all `Import` nodes, excludes `frames/input.py`) and OCP-comprehension fixes stand; the OCP fix's residual limitation (a *legitimate* dict-comp OCP solution would also read as hardcoded, so the ratchet can't flip for that shape) is accepted since C-19 is deferred.

---

### C-37: pandas→numpy port residue (dead state, None-log, retained pool, double sort)

| Field | Value |
|-------|-------|
| ID | C-37 |
| Tier | 4 |
| Source | code-review (2026-07-20, PR #60 findings #9/#13/#14/#15) |
| Trigger | When a contributor extends a model and copies the dead `self.time_idx` assignment as if load-bearing, reads a fit log expecting the level, or profiles Mixture fit memory/CPU. |
| Location | all 7 `views_baseline/model/models/**`; `views_baseline/model/models/distributional/mixture.py:63`; `parametric.py:70`, `parametric_hurdle.py:74` |

Cleanup from the reorg: `self.time_idx` is assigned in every model's `fit()` but read nowhere; `self.entity_idx` only feeds a fit-log line that — because the reorg moved the assignment below the log — now always reads `on level: None`; `ParametricConflictology`/`Hurdle` retain `self.pools` on the fitted object though only `self.params` is read at predict (needlessly pins the entities×window array, including in pickled artifacts); `MixtureBaseline.fit` re-`lexsort`s and re-masks the same panel that `window_pool_arrays` already sorted for the local pool. No correctness impact — Tier 4. **Remediation:** WS4.

> **Resolved (2026-07-20, WS4 + re-review).** Dead `self.time_idx`/`self.entity_idx` deleted across all 7 models; fit logs now use `self.loa` (no more `on level: None`); parametric `self.pools` is a fit-local; `MixtureBaseline` derives local+global pools from one shared `sort_train_panel` (no re-sort). Re-review added: `tail_pools` builds+NaN-checks in one loop, the dead `block.size==0` guard removed, `_check_ff_level` dedups the loa↔level check across `to_index`/`to_feature_frame`, and a `train_test_boundary(partition_dict)` helper homes the `train_end = test_start-1` convention. Golden byte-identical throughout.

### C-06: `partition_dict` structure assumed but never validated — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-06 |
| Resolved | 2026-07-31 |
| Resolution | `train_test_boundary` (`model/grid.py`) now validates the partition-dict shape (a dict with a `'test'` key whose value is a non-empty `(start, end)` of ints) and raises `ValueError` at the model boundary; the 4 distributional `predict()`s were routed through it, closing the former Pattern-B inline `self.partition_dict['test'][0]` bypass so every fit/predict site is guarded once. Tests: `tests/test_grid.py`. |

---

### C-07: No enforcement that `targets` columns exist in input DataFrame — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-07 |
| Resolved | 2026-07-31 |
| Resolution | Target-presence is validated on the fit path of all 6 non-Zero models — `_from_dataframe` raises `missing required target column(s)` and `_validate_feature_frame` raises `missing required target feature(s)` (`model/frames/input.py`, C-34 work). Predict is deliberately column-agnostic (C-34) and `ZeroModel` deliberately data-independent, so the deep-`KeyError` path this entry described is closed with no remaining code gap. Covered by `tests/test_input.py` (`*_rejects_missing_target_*`). |

---

### C-21: Governance docs still describe the removed `isinstance` manager dispatch — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-21 |
| Resolved | 2026-07-31 |
| Resolution | Doc sweep completed. Active docs edited in place — `contributor_protocols/carbon_based_agents.md`, `hardened_protocol_template.md`, `CICs/ConflictologyModel.md`, `INSTANTIATION_CHECKLIST.md`; immutable ADR bodies given prepended Status notes per ADR-000 — `ADRs/009` (Boundary 3) and `ADRs/004`. The register's stale location list is corrected: `ADRs/005:51` (legitimate protocol-conformance text) and `CICs/BaselineForecastingModelManager.md:56` (already correct) were NOT drift. `validate_docs.sh` green; remaining `isinstance` mentions are historical/decision records or protocol-conformance statements. |

---

### C-30: Golden tests are coupled to the numpy Generator version (no numpy pin) — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-30 |
| Resolved | 2026-07-31 |
| Resolution | `numpy>=1.26,<3` declared in `pyproject.toml` `[project] dependencies`, matching sibling house style (views-frames, views-datafactory) and making numpy a first-class direct dependency (imported across ~10 runtime modules). The golden-test/Generator-stream coupling note stays in `tests/test_golden.py`; the `<3` ceiling matches siblings and those streams are stream-stable (NEP-19). |

### C-03: Duplicated index extraction across all 5 model classes — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-03 |
| Resolved | 2026-09-09 |
| Resolution | Dissolved by the epic #47 reorg rather than fixed directly. The duplicated `df.index.names[0]/[1]` extraction no longer exists anywhere in the package — verified 2026-09-09: `grep -rn 'index.names\[0\]' views_baseline/` returns nothing. Index handling is single-sourced in `model/frames/input.py` (`_index_arrays`) and `model/spatial.py` (`resolve_level`), and the `partition_dict['test'][0]` half was closed by `train_test_boundary` (C-06). No model class extracts index names positionally. |

---

### C-05: Unvalidated MultiIndex structure assumption across all model classes — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-05 |
| Resolved | 2026-09-09 |
| Resolution | Closed at the boundary. `model/spatial.py::resolve_level` validates the DataFrame's index names against the **declared** `loa` and raises when they disagree (ADR-003 — declarations are authoritative), and `model/frames/input.py::_index_arrays` additionally rejects NaN, fractional and out-of-int64 identifiers before the cast. The positional `df.index.names[0]/[1]` assumption the entry describes no longer exists — verified 2026-09-09. Tests: `tests/test_input.py`, `tests/test_dual_input.py`. |

---

### C-14: Point baselines cannot satisfy views-models' PF readiness contract (cross-repo catch-22) — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-14 |
| Resolved | 2026-09-09 |
| Resolution | Resolved **downstream, not here** — and the entry was stale for some time before anyone checked. views-models rewrote its readiness contract to expect exactly this shape: point models omit `n_posterior_samples` and emit `(N, 1)`, stochastic models declare a positive int. Verified 2026-09-09 by running `views-models/tests/test_pfe_production_readiness.py`: **291 passed, 0 failed**, with all 9 point baselines declaring `prediction_format: prediction_frame` and correctly omitting `n_posterior_samples`. The catch-22 does not exist. The original trigger is preserved verbatim, because the wrong claim is this entry's whole value: *"When a contributor enables a point baseline (`ZeroModel`/`LocfModel`/`AverageModel`) for production by setting `prediction_format: "prediction_frame"` in its views-models config and runs the integration suite or `TestPFModelConfigReadiness` — the check fails (`n_posterior_samples` got `None`, `regression_targets` got `None`) because a deterministic model has no posterior samples."* Found by a falsification audit of the claim "nothing downstream is blocked by this repo" — the register was asserting an outbound block that had already been cleared, which is the one kind of staleness that can stop someone else's work for no reason. |

---

### C-38: views-baseline 1.0.0 is published to PyPI but not installable until views-pipeline-core 3.0.0 ships there — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-38 |
| Resolved | 2026-09-09 |
| Resolution | Discharged by evidence. views-pipeline-core reached PyPI on 2026-08-03 (3.0.0; now 3.2.0), and `views-baseline 1.0.2` was published 2026-09-09 (run 34340933613). A clean-room `uv pip install views-baseline==1.0.2` into an empty 3.11 venv **resolved and installed** — the first time any version of this package has done so; 1.0.0 and 1.0.1 remain installable in name only and should be treated as unusable. Verified in that environment that `audit_manifest` accepts a real `black_ranger` config and `get_model('MixtureBaseline')` returns `targets == ['lr_os_best']`. Residual (Python 3.12/3.13 unusable) is tracked separately as C-47. |

---

### C-42: The reproducibility gate does not audit `level` or `targets`, the two config keys every model path dereferences — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-42 |
| Resolved | 2026-09-09 |
| Resolution | Closed by epic #85, and the entry's own calibration error is preserved in its history rather than erased: it was registered at Tier 3 as a diagnostics concern with a hypothetical trigger, while in fact all 29 baseline models had been dead for five weeks. `CORE_GENOME` now declares `regression_targets` and `level`; the catalog reads `regression_targets`; empty and scalar-string values are rejected (a later finding — `regression_targets: []` had passed the whole gate and produced a run that wrote nothing). Merged `2b3d3b4`, released v1.0.2. Residual: `run_type` is still read past the gate — tracked as C-48. |

---

### C-27: Tweedie `lam` is unbounded when the derived index `p` clamps to the ceiling (OOM + unclamped magnitude) — WITHDRAWN — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-27 |
| Resolved | 2026-07-18 |
| Resolution | **Withdrawn 2026-07-18**, not fixed: the Tweedie family was removed from the parametric registry after the S9 closeness evaluation excluded it (ADR-022 / `reports/closeness_experiment/FINDINGS.md`). `fit_tweedie`/`sample_tweedie` no longer exist, so the unbounded-`lam` path is unreachable. Filed here rather than under Open Concerns, where it had been sitting with its status encoded in the Tier cell. |

---

### C-54: Evaluation held every rolling origin in memory, so land-scale evaluation OOMed — RESOLVED

| Field | Value |
|-------|-------|
| ID | C-54 |
| Source | pod run (views-models session, 2026-11-04), issue #120 |
| Resolved | 2026-11-05 |
| Resolution | #121: `BaselineForecastingModelManager` overrides `_evaluate_model_artifact_streaming`. One generator, `_iter_predictions`, drives both paths. Streaming hands each origin to the sink before predicting the next and keeps no reference to it; the batch path (sweeps) is unchanged. Output is byte-identical (`test_streaming_output_equals_batch_output`). One log line at the end records the origin count and the peak RSS so far. |

Evaluation peak memory was proportional to the number of rolling origins: 64,818 cells × 36 steps × 256 samples × 3 targets × 4 B = 7.17 GB per origin, × 13 = 93.2 GB. The first land-scale evaluation (views-models#695 control `plain_burlap`, S = 256) was killed at 87.3 GB against the pod's 87.5 GiB cgroup limit; training was fine. The defect was hidden by the platform: pipeline-core already defines the streaming hook (`managers/model/model.py:730`), but its default calls the batch method first, *"memory footprint is unchanged relative to the old code path"*. A manager that doesn't override it gets the interface with none of the benefit. views-hydranet overrides it; views-baseline did not.

**Verified (2026-11-04):** all ten #695 models ran with the override at global `land`, S = 64, and all exited 0. The override was confirmed live by qualname on each pod.

**Residual, not resolved here:** the step after evaluation, pipeline-core's scoring, reloads the saved origins. On the pod, RSS was 2.3 GiB during prediction and 11.3 GiB during scoring, about 6× one origin at S = 64. If that scales linearly it is roughly 45 GB at S = 256: inside 87.5 GiB, but not by much. These are `ps` samples, not traced peaks; the cgroup `memory.peak` was not captured before the pods were deleted. That ceiling belongs to pipeline-core. Separately, at S = 256 the binding limit is now disk (~180 GB written per model), not memory.

**Same pattern elsewhere:** views-r2darts2 and views-stepshifter don't override the hook either; issues filed there. Cross-refs: C-44 (the override is a fifth private pipeline-core member, and a rename would silently undo this fix).

---

## Register Conventions

- **ID format:** `C-xx` for concerns, `D-xx` for disagreements. IDs are permanent — gaps in numbering indicate merged or resolved entries
- **Sources:** `repo-assimilation`, `expert-review`, `test-review`, `falsification-audit`, `clean-architecture-review`, `pr-review`, `tech-debt-audit`, `incident`
- **Resolution:** Move to "Resolved Concerns" with resolution date and summary when addressed
- **Header counts:** Manually maintained — update whenever a concern is added or resolved. `Open + Resolved = Total`; there is no separate Withdrawn count (folded into Resolved, 2026-09-09 — a separate row let a withdrawn entry sit under Open Concerns while the arithmetic still balanced). Guarded by `tests/test_falsification_done_claim.py`.
- **Status and filing must agree:** an entry whose body declares itself RESOLVED, or whose stated discharge condition is met, belongs in `## Resolved Concerns`. Same guard.
- **Cross-repo:** This register tracks views-baseline-specific risks only. Entries may reference external code locations (e.g., pipeline-core ensemble managers) when the risk is about baseline's interaction with that code. The root-cause fix may belong in another repo, but the risk to baseline is tracked here. (A reference to "C-59" here named an entry that does not exist in this register; removed 2026-12-07.)
