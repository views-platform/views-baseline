# Post-mortem: why countries with no conflict history get large forecasts (2026-12-01)

**Status:** Cause 1 fixed from views-baseline 1.10.0. Since 2026-12-25 the global pool holds only outbreak values (ADR-026, #227, decided in views-models#838). Cause 2, the shared seed, is a views-models config question and is not decided.

## What was seen

Run `chrome_box_forecasting_20261201_044415`: state-based (`lr_sb_best`) forecasts for
2026-12 (month 564), 1,024 draws, as served by views-crafdapi on 2026-12-01. Each country's
value is the sum of its grid cells.

| Country | expected deaths | chance of any death | recorded deaths 2021-01 to 2026-11 | world rank |
|---|---|---|---|---|
| Canada | 107.1 | 0.092 | 0 | 16 |
| Poland | 69.9 | 0.104 | 0 | 25 |
| Croatia | 68.6 | 0.104 | 0 | 26 |
| Barbados | 59.4 | 0.125 | 0 | 29 |
| Nigeria | 235.3 | 0.960 | 12,385 | 10 |

112 countries had no recorded state-based deaths from 2021-01 to 2026-11. Their median
forecast was 14.1 expected deaths, and their median chance of any death was 0.10. The grid
maps look speckled: neighbouring cells differ a lot.

Source: views-crafdapi, measured on its served numbers. Not checked from this repo.

## The ensemble

`chrome_box` pools eight grid-level members, 128 draws each. Draw by draw, it is reconciled
with `chrome_crate`, which has the same eight designs at country level (the `*_condor`
models). The settings below were read from the views-models configs on 2026-12-01.

| Members | Model | window_months | lambda_mix | seed |
|---|---|---|---|---|
| ashen, brisk, candid, dusky | ConflictologyModel | 12, 18, 24, 36 | — | 42 |
| eager, faint | MixtureBaseline | 18, 36 | 0.1 | 42 |
| gentle, humble | MixtureBaseline | 18, 36 | 0.3 | 42 |

## Cause 1: MixtureBaseline gives every unit a share of history's largest months

This is in `views_baseline/model/models/distributional/mixture.py`.
- **`ConflictologyModel`** draws only from the unit's own last `window_months`. A unit with
  no recent deaths always draws 0.
- **`MixtureBaseline`**, in each draw, takes with probability `lambda_mix` a value from the
  **global pool**: every positive value of the target in the whole training panel, for
  every unit and every month, not only those in the window. Otherwise it takes a value from
  the unit's own window.
- The class says this is on purpose: "to avoid the zero-probability trap".

So, for a unit with no recent history:
- it is positive in exactly a `lambda_mix` share of a mixture member's draws;
- each positive draw is a random positive unit-month from anywhere in history, and that
  pool is heavy-tailed;
- pooled over the eight members, the expected chance of any death is
  (4 × 0 + 2 × 0.1 + 2 × 0.3) / 8 = 0.10.

Grid cells draw independently of each other, so on the grid level a cell next to a
positive draw usually has 0. That fits the speckled maps; I worked this out from the code
and did not measure it.

**Checked on the run's files** (views-models, 2026-12-01), for Canada at country level,
month 564:
- ashen, brisk, candid and dusky: 0 of 128 draws above zero.
- eager and faint: 12 of 128.
- gentle and humble: 35 of 128.
- The pooled share is 0.092, against 0.10 expected.
- Every positive value is a real past country-month, for example 29,941 (Ethiopia, month
  494), 20,462 (Eritrea, month 246) and 22,988 (Ethiopia, month 496).

So Canada's 107 is about 9 % of draws, averaging about 1,170 deaths each, taken from the
largest conflict months on record. The mean, and any ranking by the mean, is driven by
those few draws.

## Cause 2: members that share a seed are not independent

`frames/output.py`, `sample_prediction_grid`, makes one random number generator,
`np.random.default_rng(seed)`, for the whole grid. It draws in a fixed
entity → time → target order. Its docstring says: "the RNG advances identically for every
model (the reproducibility contract, ADR-011)". Every member uses seed 42, so:
- two mixture members with the same `lambda_mix` get the same random numbers. That means
  the same global-pool draws, in the same positions. `window_months` changes only the local
  values, and for a unit with no recent history those are all zeros. So the draws are
  identical.
- the 0.1 and 0.3 members share the same random numbers too. A global draw in the 0.1
  member (u < 0.1) always falls where the 0.3 member also draws globally (u < 0.3). So they
  are correlated as well.

**Checked on the run's files** (views-models, 2026-12-01):
- `eager_condor` is identical to `faint_condor`, and `gentle_condor` to `humble_condor`,
  draw for draw, in 4,286 of 7,272 country-month rows. That includes all 36 months for
  119 of the 202 countries (119 × 36 = 4,284; the other 2 rows are from other countries).
- The grid-level pairs (`*_sparrow`) are identical for Canada and Poland.

So the rare large draws come from half as many separate draws as the 1,024 suggest.

This is documented behaviour, not a bug: the seed is a required setting with no default,
and each member's seed is set in its views-models config.

## Not known

- **How the reconciliation spreads a positive country draw over grid cells that are all
  zero.** It is outside this repo and was not checked.
- **Whether the random number generator stays in step across local pools of different
  lengths in every case.** The 4,286 identical rows show that it does in this run.

## Options (as written on 2026-12-01; option 2 was chosen on 2026-12-25, as ADR-026)

1. **A different seed for each member** (a views-models config change). This makes the
   members independent. It changes the forecasts.
2. **Change MixtureBaseline's global pool** (a design change here). For example, draw from
   a smaller or more local pool, or use a lower `lambda_mix`. This changes what the model
   is.
3. **Report the median or the chance of any death next to the mean, for countries with no
   history** (views-crafdapi or the reader's side). This changes the reporting, not the
   forecast.
4. **Keep it as it is** and state it wherever these forecasts are published.

## Lesson

A model meant to avoid "zero probability" still has a mean that the rare draws dominate.
Ranking units by expected deaths then puts places with no history among the top 20. Check
a mixture ensemble's tail on units with no history before reading its means. Give
ensemble members their own seeds unless shared random numbers are intended.
