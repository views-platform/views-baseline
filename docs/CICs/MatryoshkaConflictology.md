# Class Intent Contract: MatryoshkaConflictology

**Date:** 2026-11-07 (dolls setting added 2026-11-12, #153; one-doll sets 2026-11-22, #193)
**Owner:** Project maintainers
**Status:** Active
**Related ADRs:** ADR-008, ADR-011, ADR-019, ADR-021, ADR-024 (with its amendments of 2026-11-06 and 2026-11-12)

---

## Purpose

`MatryoshkaConflictology` is conflictology that answers one extra question: **which set of past
observations should a cell's forecast draw from?** Each forecast draw is a value that was really
observed. It is picked in three steps:

1. **A doll:** the cell itself, its neighbourhood (cells within 5 grid cells, closer ones more
   likely), the rest of its country, or the rest of the map. Doll `k` is picked ∝
   `weight[k] · exp(−h / memory[k])`, where `h` is how many months after the last observed month the
   forecast month lies. Each doll's share changes with `h` at its own rate: the dolls with the longest
   memories gain share as the forecast looks further ahead. The fitted memories decide which those
   are. The ADR expected the inner dolls to forget fastest, so that the forecast would open outward;
   the fitted knobs do not always do that (one-sided violence: the neighbourhood's memory, about 14
   months, is shorter than the cell's, about 23). This is a finding, not a property of the model.
2. **A month** ∝ `exp(−(c − s) / memory[k])`, over every history month `s` up to the last observed
   month `c`.
3. **A cell in that doll:** a neighbour at distance `d` ∝ `exp(−d / ℓ)`; uniform within the country
   and map shells.

There are **8 knobs** per target (3 weights, the cell's fixed at 1; 4 memories; the length scale `ℓ`)
when all four dolls are used. They are fitted once, by backtest on data up to `train_end`.

**Which dolls are used is a setting, `dolls`** (#153). The cell is always used. A doll that is off has an
empty shell, and its cells move outward to the next doll that is on:
- **without `near`:** the country doll holds the cell's same-country neighbours, and the map the others;
- **without `country`:** the map doll holds the cell's country;
- **without `map`:** its cells are in no doll (the map is outermost).

**Or exactly one doll** (#193): `["near"]`, `["country"]` or `["map"]`. The cell then joins that doll:
near-only is the cell (distance 0, kernel weight 1) and its neighbours within radius 5; country-only the
whole country, and a cell without a country (code ≤ 0) draws from itself; map-only every cell. The weight is 1 and
not fitted; the memory is, and `ℓ` for near-only. These are the single levels with fitted memory
(ADR-024, amendment 2026-11-22).

An off doll's knobs are left out of the search (not pinned), so a model with fewer dolls has fewer
knobs: 2 per doll used, minus the cell's weight, plus `ℓ` if `near` is used. A single doll without the
cell fits no weight: 1 knob, or 2 for near-only. This is how the paper's
"does adding a level help?" comparisons are fitted with the same code and backtest. The data itself runs up to each forecast
origin: origin `k` draws from history ending at `c = train_end + k`.

Plain conflictology with a moving window (`RollingConflictology`) is the special case where only the
cell has weight, nothing fades, and the history is the last 36 months.

---

## Non-Goals

- Does not forecast at country level (cm); `fit` raises for any level other than pgm.
- Does not invent values: no smoothing between observed values (ADR-024, amendment: KDE rejected).
- Does not separate *whether* violence happens from *how big* it is (#137, rejected). In a quiet
  place the size of a possible outbreak comes from the world pool, which is dominated by ongoing wars.
- Does not refit its knobs at predict time; only the data moves with the origin.
- Does not fill or skip missing data. A gap anywhere in the panel stops the run.

---

## Responsibilities and Guarantees

- `fit(df)`:
  - reads the targets and `country_column` for months ≤ `train_end`;
  - requires a **complete panel**: every cell in every month from the first month in `df` to
    `train_end`, exactly once, with no NaN;
  - requires each cell's country code to be an integer that never changes (≤ 0 means no country);
  - per target, searches the knobs of the dolls in use (8 with all four) with L-BFGS-B on the exact log score over 7 size classes and
    its exact slope (`knob_fit.py`). The backtest has `backtest_cutoffs` cutoffs, 12 months apart,
    the last one `backtest_horizon` months before `train_end`. Each is scored on the
    `backtest_horizon` months after it;
  - with `stability_refits`, repeats the search with each cutoff left out in turn;
  - stores the result in `self.knobs[target]`: `dolls` (the names used), `weight`, `memory`,
    `length_scale` (an off doll: weight 0 and memory NaN; `length_scale` NaN without `near`), `score`,
    `start_score`, `floored`, `converged`, `message`, `steps`, `evaluations`, `seconds`, and
    `leave_one_cutoff_out` (with stability refits). `seconds` is wall-clock time, the one field
    that differs between identical fits. It also stores `self.entity_ids` (ascending priogrid
    ids), `self.country` and `self.history_start`.
- `predict(df, sequence_number, output_length)`:
  - reads the targets for months ≤ `c = train_end + sequence_number`. The panel must be complete up
    to `c`, over the same cells as at fit, and must start in the same month as the fit history;
  - forecast month `t = test_start + sequence_number + j` is drawn with `h = t − c = j + 1`;
  - **never draws a month after `c`**, and never a forecast month;
  - returns `dict[str, PredictionFrame]`, one per target. Each has shape
    `(N · output_length, n_samples)`, with rows in entity → time order.
- **Draws are exactly the fitted distribution.** The sampler (`draw.py`) and the exact probabilities
  (`forecast_probability.py`) are checked against each other in the tests.
- **RNG (ADR-011):**
  - one fresh `default_rng(seed)` per `predict` call;
  - the seed does not depend on `sequence_number`;
  - three uniforms per sample, consumed in entity → time → target order. Cells are drawn in blocks
    of about `BLOCK_UNIFORMS` uniforms (128 MiB), which consume the same stream in the same order,
    so the block size changes memory and speed only (tested).
- **No zero-probability pick.** Row lookups are capped at the row's last positive entry, so floating
  rounding of the row shift cannot reach a sea neighbour or a month past `c` (code review of
  `702f17d`).

---

## Inputs and Assumptions

| Parameter | Type | Notes |
|---|---|---|
| `targets`, `partition_dict`, `loa`, `n_samples`, `seed` | | As the other distributional baselines. `loa` must be `pgm`. |
| `country_column` | `str` | The column with each cell's GAUL country code. In views-models' pgm input this is `c_id` (renamed from `gaul0_code`). It must not be a target. |
| `backtest_cutoffs` | `int ≥ 1` | Number of backtest cutoffs; 4 in the prototype. |
| `backtest_horizon` | `int ≥ 1` | Months scored after each cutoff; 36 in the prototype. |
| `dolls` | `list[str]` | The dolls to use: distinct names from `cell`, `near`, `country`, `map`, in that order, including `cell` (its weight is the reference), or exactly one of them (#193). All four is ADR-024's model. Required, no default (ADR-021). |
| `stability_refits` | `bool` | Refit with each cutoff left out in turn (needs ≥ 2 cutoffs). This multiplies the fit time by about `backtest_cutoffs + 1`. |

**Fixed by ADR-024, not configured:**
- the doll definitions and the 5-cell radius (which dolls are used is `dolls`);
- the seven size classes;
- the knob limits: weights 1e-6–1e3, memories 1–600 months, `ℓ` 0.25–10 cells;
- the starting values;
- the search settings: `ftol = 1e-13`, `gtol = 1e-9`, at most 200 steps;
- at least 120 months of history before the earliest cutoff.

**The history is all the data passed.** There is no window. With the calibration input that is months
121 up to the origin. Passing a shorter or longer history changes the forecast.

**Assumption:** in the pipeline's evaluation runs, the `df` passed to `predict` holds the observed months
up to `train_end + k` for every cell, as for `RollingConflictology`.

**Exception to C-34.** The other baselines' `predict` reads only the index (level and entities), never
the target values (C-34, `tests/test_dual_input.py`). This one reads the targets, because origin `k`
draws from the history up to `train_end + k`. A frame without the target columns fails loudly by name
(`test_matryoshka_predict_needs_its_target_columns`).

**Cost**, measured 2026-11-09 at pgm `land` on the pinned calibration input, on one laptop under
other load:
- **Fit,** three targets, no stability refits: 594 s, with a peak of 4.3 GiB
  (`reports/matryoshka/results/package_check.json`). Stability refits multiply
  the search time by about 5.
- **Predict,** one origin, all cells, 36 months: 49–52 s for one target at S = 64, and 86–91 s for
  the draw before #147, timed alternately in one session at commit 84fd824
  (`reports/matryoshka/results/predict_timing.json`, `reports/matryoshka/predict_timing.py`).
  Later commits changed predict only by small checks (per block, and once before drawing for at
  most 8 cells per target) and by skipping a sort; not re-timed.
  The 61.8 s in `package_check.json` is a separate run, straight after the fit. Draw time scales with targets × S, so the full
  3 targets × S = 256 is roughly 10 minutes per origin at this speed; less on a quieter machine.
- **Output:** the output alone is about 7 GB per origin at that size, the same as conflictology's.

---

## Failure Modes and Loudness

| Failure | Loudness | Notes |
|---|---|---|
| A missing or duplicated cell-month, or non-consecutive months, up to `train_end` (fit) or `c` (predict) | `ValueError` with counts | The shells and their sizes assume a complete panel. |
| NaN in a target or the country column | `ValueError` naming the column, a cell and a month | |
| A negative, infinite or non-integer target value | `ValueError` naming the cell and month (and `classify` refuses all three) | Such a value would otherwise be binned silently (a negative one as the largest size class) and bias the fit. |
| Predict data starting at a different month from the fit history | `ValueError` naming both months | The history is all the data passed, so a different start would draw from a different distribution than the one fitted. |
| A cell's country changes over time, or is not an integer | `ValueError` | |
| Fewer than 120 months before the earliest cutoff | `ValueError` with the months available | ADR-024: at least 10 years. |
| `stability_refits` with a single cutoff | `ValueError` | |
| `dolls` not a list of distinct known names in `DOLLS` order, or two or more without `cell` | `ValueError("…dolls must be…")` at construction | No silent reordering. |
| A config without `dolls` | `ValueError` from the catalog (genome) | ADR-021. |
| Knobs fitted with other dolls than the model now uses (`self.dolls` changed after fit) | `ValueError` naming the target and both doll lists, before predict draws | Hand-set knobs without a `dolls` key are taken as fitted with the model's dolls. |
| Hand-set knobs with a non-zero weight on a doll that is off | `ValueError("…off must have weight 0…")` when predict builds its sampler | An off doll's memory and (without `near`) `ℓ` are not checked and may be NaN, as the fit stores them. |
| `loa` other than `pgm` | `ValueError` at fit | |
| `predict` before `fit`; `sequence_number < 0`; `output_length < 1`; data ending before `c` | `ValueError` | |
| Different cells from fit | `ValueError` naming up to 5 unfitted and 5 missing cells | A cell that appears after `train_end` has no fitted country or shells. |
| `country_column` among the targets; empty `targets`; a setting of the wrong type or range (a bool or float count, a string for `stability_refits`, `n_samples < 1`, a negative seed). A numpy bool is accepted for `stability_refits` | `ValueError` at construction, naming the setting | ADR-008. |
| Knobs set by hand that are out of range: not 4 weights and 4 memories, a weight negative or infinite, a memory ≤ 0 or NaN, a length scale ≤ 0, NaN or infinite (an infinite memory is allowed: no fading) | `ValueError("knobs out of range…")` when predict builds its sampler | The fit cannot produce these. A length scale so small that a cell's neighbour weights all round to 0 is not an error: that cell's neighbourhood counts as empty and is never picked (the fit's smallest length scale, 0.25, never does this). |
| Hand-set knobs under which no doll can be drawn for some cell and month ahead (all weights fade to 0, or their sum overflows) | `ValueError("no doll can be drawn…")` naming the first such cell's priogrid id, the months ahead and the knobs, before predict draws anything (`Sampler.check_drawable`, one cell per pattern of drawable dolls) | Used to fall through to the map doll silently. |
| An infinite country code | `ValueError` (with the non-integer check) | |
| The search, or a stability refit, stops without converging, or its backtest probabilities hit the floor | **Not raised.** A WARNING per target and per refit; `knobs[t]["converged"]`, `message` and `floored` (and the same in each `leave_one_cutoff_out` entry) keep the details | The knobs and scores of every fit and every stability refit are logged at INFO. |

---

## Boundaries and Interactions

- **Package:** `views_baseline/model/models/distributional/matryoshka/`, one idea per module:
  - `geometry` (the grid, neighbours, country). Its `neighbour_table(cells, radius)` is also used by
    `NeighbourhoodConflictology` (#178), so a change to the neighbourhood changes that control too;
  - `size_classes`;
  - `doll_counts` (sparse per-month class counts, shell sizes);
  - `forecast_probability` (the exact probabilities, the score and its slope);
  - `knob_fit` (the search);
  - `draw` (the sampler);
  - `model`.
- **Depends on:** `frames.input` (`to_feature_frame`, `panel`, `to_level`), `frames.output`
  (`to_prediction_frames`), `grid`, `spatial`, and scipy (sparse matrices, `minimize`).
- **Instantiated by:** `BaselineModelCatalog.get_model("MatryoshkaConflictology")`, which builds every model one way from `model/registry.py`: `targets`, `partition_dict`, `loa` and each key in `CONFIG_KEYS` read from the config (ADR-025).
- **Fit diagnostics file (#197):** after every fit, `BaselineForecastingModelManager` writes
  `self.knobs` as JSON to `data/generated/fit_diagnostics_<run_type>_model_<timestamp>.json`, the
  only folder a pod run keeps. Every stage refits, so a run that trains and evaluates writes two.
  NaN is written as `null` and means "not in use" (an off doll's memory, `length_scale` without
  `near`). Nothing is rounded. A fit that leaves `knobs` empty raises; an existing file is never
  overwritten.
- **Config keys:** `CONFIG_KEYS = ("n_samples", "seed", "country_column", "backtest_cutoffs", "backtest_horizon", "stability_refits", "dolls")` on the class (ADR-025). The gate's `ALGORITHM_GENOMES["MatryoshkaConflictology"]` is derived from it; the keys are pinned in `tests/test_reproducibility_gate.py` (`EXPECTED_GENOMES`).
- **Explained** in `notebooks/matryoshka_conflictology.ipynb` (synthetic part runs in seconds; real-data
  part optional), which draws every plot when it is run.
- **Ported from** the prototype in `reports/matryoshka/prototype/` (branch
  `feat/127-matryoshka-prototype`). `reports/matryoshka/package_check.py` checks on real data that the
  package's knobs equal the prototype's.

---

## Examples of Correct Usage

```python
from views_baseline.model.models.distributional import MatryoshkaConflictology

m = MatryoshkaConflictology(
    targets=["lr_sb_best", "lr_ns_best", "lr_os_best"], partition_dict={"test": (457, 492)},
    loa="pgm", n_samples=256, country_column="c_id", backtest_cutoffs=4, backtest_horizon=36,
    stability_refits=True, dolls=["cell", "near", "country", "map"], seed=42,
).fit(df)                      # df: months 121..492 or later, lr_*_best and c_id
m.knobs["lr_sb_best"]["memory"]
pf = m.predict(df=df, sequence_number=12, output_length=36)["lr_sb_best"]
# draws come from months 121..468; the first forecast month is 469
```

## Examples of Incorrect Usage

```python
# The country column is missing: fit cannot build the country doll.
m.fit(df[["lr_sb_best"]])                                   # ValueError (missing column)
# No cell doll: the cell's weight is the reference.
MatryoshkaConflictology(..., dolls=["near", "country", "map"])  # ValueError (dolls)
MatryoshkaConflictology(..., dolls=["near"])                     # fine: near-only, the cell included
# A panel with a gap: no silent filling.
m.fit(df.drop(df.index[0]))                                 # ValueError (complete panel)
```

---

## Test Alignment

All in `tests/test_matryoshka.py`. The fixture has three cells without a country, apart, and holes.

| Test | What it verifies |
|---|---|
| `test_shells_are_disjoint_cover_every_cell_and_have_the_counted_sizes` | The four shells, built by brute force from pairwise distances, are disjoint, cover every cell, and have the sizes the counts use. |
| `test_doll_shares_equal_a_direct_kernel_weighted_average` | Every doll's class shares equal a direct (kernel-weighted) average over its cells, to 1e-10. |
| `test_exact_probabilities_match_an_independent_three_step_draw` | The closed form equals 200,000 three-step draws from the brute-force shells, for a full and a corner cell. |
| `test_exact_slope_matches_nudged_differences` | The exact slope equals nudged differences (rtol 1e-6, no absolute slack). |
| `test_kept_positions_skip_excluded_stretches`, `test_sampler_shells_are_exactly_the_brute_force_shells` | The sampler's uniform shell picks reach exactly the brute-force country and map shells, each cell once. |
| `test_sampler_matches_the_exact_probabilities` (h = 1, 12) | What predict draws equals what the fit scores. |
| `test_forecast_opens_outward_with_distance` | With memories that grow outward (set, not fitted), the cell's share shrinks and the map's grows with `h`. |
| `test_row_lookup_never_overflows_onto_a_zero_probability_entry`, `test_row_search_is_exact_and_ignores_where_a_row_sits` | The row search compares whole numbers: it equals a plain per-row search of `u ≥ cdf` (also for `u` exactly on an entry), stops at the last positive entry, and gives the same answer wherever the row sits in the table. |
| `test_a_panel_where_no_cell_has_a_country_still_works` | Counts, shares and draws with no country at all. |
| `test_special_case_is_conflictology_with_a_moving_window` | Cell only, no fading, 36 months: draws are uniform over the cell's last 36 values. |
| `test_fit_beats_the_cell_only_special_case_on_a_planted_neighbour_effect` | On data with spreading hotspots, the fit converges, beats the cell-only case, and gives the neighbourhood weight. |
| `test_backtest_cutoffs_are_spaced_and_end_a_horizon_before_train_end` | 456, 4, 36 gives 384, 396, 408, 420 (the prototype's design). |
| `test_predict_never_draws_a_month_after_the_history_end` | Marked future values never appear. |
| `test_predict_output_grid_and_shape`, `test_same_seed_same_output_and_seed_matters`, `test_block_size_changes_nothing`, `test_dataframe_and_featureframe_inputs_give_identical_output`, `test_stability_refits_leave_each_cutoff_out` | Output grid, reproducibility, ADR-011 order, both input types, stability refits. |
| `test_fails_loud_*` (incl. a negative value), `test_classify_rejects_negative_values`, `test_predict_fails_loud`, `test_predict_fails_loud_when_the_history_starts_elsewhere`, `test_stability_refits_need_two_cutoffs`, `test_country_column_must_not_be_a_target` | The failure table above. |
| `test_each_doll_draws_exactly_from_its_shell_with_the_right_cell_weights` (each doll), `test_a_cell_without_a_country_never_picks_the_country_doll`, `test_cdf_ends_exactly_at_one_from_the_last_positive_entry` | With values that encode their cell, every draw lands in its doll's brute-force shell in the right proportions (a full cell, a corner and a no-country cell). |
| `test_predict_uses_history_end_c_and_months_ahead_h` | With values that encode month and cell, the share drawn from the cell follows `P(cell \| h = j + 1)` per step, and its months follow `exp(−(c − s)/m)` up to and including `c`. |
| `test_rng_order_is_entity_then_time_then_target` | With two targets, predict equals one sampler call per (cell, month, target) in that order (ADR-011). |
| `test_the_120_month_history_boundary`, `test_stability_refits_are_searches_without_the_left_out_cutoff`, `test_outcomes_are_the_months_after_each_cutoff`, `test_log_score_equals_the_samplers_mix_on_a_grid_with_empty_shells` | The history boundary exactly, the refits, the scored months, and that fit and sampler use the same doll mix with empty shells. |
| `test_near_last_is_each_cells_farthest_present_neighbour`, `test_predict_rejects_a_negative_value_in_its_history`, `test_start_score_is_the_score_at_the_starting_values` | The overflow cap's per-cell limit, predict's own negative check, and the reported starting score. |
| `test_geometry_wraps_columns_at_the_date_line`, `test_geometry_rejects_unsorted_cells`, `test_fails_loud_on_duplicate_cell_months`, `test_fails_loud_on_non_consecutive_months`, `test_fails_loud_on_a_non_integer_country_code`, `test_fails_loud_when_the_data_ends_before_train_end`, `test_nan_in_the_predict_history_is_named`, `test_fit_names_nan_before_classifying`, `test_predict_fails_loud_on_same_count_but_different_cells` | Geometry edges and every fail-loud check, each by its own message. |
| `test_settings_are_type_checked_at_construction`, `test_targets_must_not_be_empty`, `test_predict_rejects_an_empty_forecast`, `test_fails_loud_on_a_target_that_is_not_a_count`, `test_classify_rejects_values_that_are_not_counts`, `test_predict_names_the_cells_that_were_not_fitted` | The checks added after code review #147. |
| `test_fit_logs_the_knobs_and_warns_when_the_search_stops_early`, `test_fit_warns_when_probabilities_hit_the_floor`, `test_fit_logs_each_refits_knobs_at_info` | The fit's INFO line, and its warnings, for the search and for each stability refit. |
| `test_a_real_fit_with_refits_is_saved_as_strict_json_with_null_for_off_dolls`; in `test_baseline_manager.py`: `test_every_matryoshka_fit_saves_its_own_diagnostics_file`, `test_a_diagnostics_file_is_never_overwritten`, `test_a_matryoshka_without_knobs_after_fit_fails_loud`, `test_other_models_write_no_diagnostics_file` | The fit diagnostics file (#197). |
| `test_each_target_draws_with_its_own_knobs` | With values that encode their cell, a cell-only target draws only from its cell and a neighbourhood target mostly from elsewhere: each target uses its own knobs. |
| `test_sampler_rejects_knobs_out_of_range` (each doll's weight and memory, the counts, the length scale), `test_sampler_accepts_an_infinite_memory_and_a_zero_cell_weight`, `test_draw_fails_loud_when_no_doll_can_be_drawn`, `test_the_no_doll_message_names_the_first_bad_cell_and_months_ahead`, `test_check_drawable_covers_every_pattern_and_every_months_ahead` (two grids), `test_the_two_grids_have_the_shell_cases_the_coverage_test_needs`, `test_predict_checks_the_knobs_for_every_cell_before_drawing`, `test_a_neighbourhood_whose_weights_all_underflow_is_never_drawn`, `test_fails_loud_on_an_infinite_country_code`, `test_a_numpy_bool_is_accepted_for_stability_refits`, `test_row_search_answers_a_chunk_with_a_single_lookup` | The checks added after the reviews of the #147 fixes. |
| `test_no_committed_graphics.py`: `test_every_tracked_file_follows_the_policy`, `test_the_notebooks_folder_follows_the_policy`, `test_the_scan_finds_each_case_in_a_made_up_repository`, `test_the_made_up_repository_covers_every_scanned_kind`, and the rule tests (`test_the_file_check_knows_each_extension`, `test_the_lists_hold_at_least_the_common_forms`, `test_markdown_embedding_is_caught`, `test_code_that_embeds_an_image_is_caught`, `test_attachments_are_caught_in_any_cell`, `test_names_and_code_are_left_alone`) | No committed graphics (#144), over every file git tracks (the list checked complete): no graphic files, on disk or not; no notebook outputs, execution counts or attachments; no embedded image (markdown image, RST image or figure directive, embedding HTML element, CSS url reference, base64 image URI) in notebook cells or metadata, or in markdown, RST and HTML files. One function holds the policy and is tested on a made-up repository with one example of each case. The scan is strict, so docs name these forms in words. |
| **Subsets of dolls (#153)** — parametrised over all 8 masks with the cell on: `test_shells_are_disjoint_cover_every_cell_and_have_the_counted_sizes`, `test_doll_shares_equal_a_direct_kernel_weighted_average`, `test_exact_probabilities_match_an_independent_three_step_draw`, `test_sampler_shells_are_exactly_the_brute_force_shells`, `test_sampler_matches_the_exact_probabilities`, `test_each_doll_draws_exactly_from_its_shell_with_the_right_cell_weights`, `test_exact_slope_matches_nudged_differences` | Every exactness guarantee above holds for each subset: shells (with the dropped cells exactly the map's when the map is off), shares, score = draw, uniform shell picks, and the slope of the free knobs (their number checked). |
| **One doll without the cell (#193)** — the same tests, parametrised over near-only, country-only and map-only too (the probability tests include a cell without a country); `test_a_single_doll_holds_the_cell_and_has_the_counted_sizes`; `test_the_near_only_disc_is_neighbourhood_conflictologys_radius_5_disc` | The cell joins the one doll; country-only gives a cell without a country itself; score = draw; no weight is fitted; the near-only disc is `NeighbourhoodConflictology`'s. |
| `test_the_brute_force_shells_move_an_off_dolls_cells_outward` | Pins the reference itself: without `near`, the country and map gain its same- and other-country cells; without `country`, the map gains it. |
| `test_an_off_doll_is_never_picked_for_any_cell`, `test_a_non_zero_weight_on_an_off_doll_raises`, `test_the_doll_mask_needs_four_booleans_with_the_cell_on_or_one_doll` | Off dolls have step-1 probability exactly 0 for every cell (with NaN knobs, as stored); the sampler's and the mask's checks. |
| `test_with_every_doll_on_the_search_fits_all_eight_knobs_from_the_same_start`, `test_each_free_knob_gets_its_own_start_value_and_bounds`, `test_a_search_stores_an_off_dolls_knobs_as_weight_zero_and_memory_nan`, `test_the_search_never_computes_an_off_dolls_shares`, `test_stability_refits_use_the_same_dolls` | The search's free knobs, start values and stored result per subset, and that off dolls cost nothing. |
| `test_every_subset_of_dolls_fits_and_predicts`, `test_with_the_country_off_the_country_codes_change_nothing`, `test_with_the_country_on_merging_two_countries_changes_the_fit`, `test_the_dolls_setting_is_checked`, `test_the_catalog_requires_dolls`, `test_predict_refuses_knobs_fitted_with_other_dolls` | The setting end to end: each subset fits and predicts; with the country off the country codes do not matter (and with it on they do); validation; no default. |
| `test_golden_matryoshka` (`test_golden.py`), `test_matryoshka_predict_needs_its_target_columns` (`test_dual_input.py`) | The exact seeded output with set knobs (C-29), and the C-34 exception. |
| Shared lists in `test_protocol.py`, `test_catalog.py`, `test_falsification_seed_wiring.py`, `test_reproducibility_gate.py` (incl. `test_matryoshka_genome_is_exact`), `test_baseline.py`, `test_config_conformance.py` | Protocol, catalog forwarding, seed wiring, exact genome, a derived conformance fixture. The shared dual-input and seed-output lists use a 60-month panel without a country column, so those two checks are in `test_matryoshka.py`. |
| `test_model_config_keys.py`, `test_registry.py` | `CONFIG_KEYS` is declared on the class and equals the constructor's parameters; the catalog builds this class from the registry with each key's value (ADR-025). |

---

## Evolution Notes

- **Evolving** (ADR-004).
- The conformance fixture is derived (light_strider with `algorithm` swapped and the Matryoshka keys,
  `dolls` all four) until views-models ships a config for this model (#127 stage 4).
- `dolls` (#153): with all four dolls the output is byte-identical to 1.3.0 (`GOLDEN_MATRYOSHKA`).
- One-doll sets (#193): every set with the cell is unchanged (`GOLDEN_MATRYOSHKA` passes).
- Fit diagnostics file (#197): additive; no forecast changes (`GOLDEN_MATRYOSHKA` passes).
- Known loose knobs (#140, accepted): the one-sided map memory sits at the 600-month ceiling; the
  non-state country weight and memory trade off against each other.
