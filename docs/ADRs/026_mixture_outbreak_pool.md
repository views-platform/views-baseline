# ADR-026: MixtureBaseline's global pool holds only outbreak values

**Status:** Accepted. Implemented 2026-12-25 (#227).
**Date:** 2026-12-25
**Deciders:** Simon
**Consulted:** views-models#838 (the defect and the member scores); `reports/mixture_ensemble_postmortem/POSTMORTEM.md` (#204); views-crafdapi (the served numbers); `reports/matryoshka/LOG.md` (outbreak sizes in quiet cells)
**Informed:** UFFAC research team

---

## Context

`MixtureBaseline` exists "to avoid the zero-probability trap". A unit whose last `window_months` values are all zero would otherwise always forecast 0. With probability `lambda_mix`, each draw comes from a global pool instead of the unit's window.

Until 1.9.0 that pool held **every** positive value in the training panel, for every unit and every month. At country level it held Rwanda, April 1994: 701,202 one-sided deaths. So any quiet country, in any month, could draw it.
- In the CRAF'd run `chrome_box_forecasting_20261201_044415`, 28 country-months in 28 countries held such a draw (views-crafdapi's measurement, relayed in views-models#838).
- One draw of 701,202 out of 1,024 adds about 685 to a mean. Austria's served one-sided mean for one month was 1,371; it would be 1.7 without the large draws.
- The four country-level mixture members forecast up to 11.7 times the actual mean (MCR, views-models#838).

The pool answered "how large is any month of any war". The question it exists for is narrower: *if violence starts in a quiet place, how large is it?*

Simon decided on 2026-12-25 that the model changes. The design was settled in views-models#838.

## Decision

The global pool holds only **outbreak values**. These are the positive values whose own unit had no positive value in the previous `window_months` rows.

- The window is the model's own `window_months`, counted in rows as the local window is. There is no new setting, and the config genome does not change.
- A unit's first `window_months` rows are never outbreak values, because there is too little history to know the place was quiet.
- The causal bound is unchanged: only rows with `time <= train_end` are read.
- The order stays (unit, time), so draws remain reproducible for a given seed (ADR-011).
- The NaN guard on the whole panel is unchanged (C-33).
- If a target has no outbreak values, for example on a panel shorter than the window, the fit logs a warning. The unit's draws then come from its window only, as an empty pool did before.

## Evidence

Measured on `eager_condor`'s calibration input (country-months 121–504) by the views-baseline session on 2026-12-25:

| Target | Pool | Values (window 18 / 36) | Largest value (18 / 36) |
|---|---|---|---|
| os | every positive value | 7,646 | 733,542 (Rwanda, month 172) |
| os | outbreak | 269 / 151 | 2,753 / 2,753 |
| sb | every positive value | 9,851 | 34,898 |
| sb | outbreak | 184 / 114 | 6,513 / 405 |
| ns | every positive value | 3,777 | 3,963 |
| ns | outbreak | 182 / 112 | 1,772 / 1,772 |

These are from the file as re-fetched on 2026-12-25. An earlier fetch gave 701,202 for Rwanda and slightly different counts. Rwanda's April 1994 is not an outbreak value in either fetch, because Rwanda had one-sided deaths in the months before.

On calibration (train 121–456, test 457–504), views-models scored the four country-level members (`eager`, `faint`, `gentle` and `humble_condor`) with a scratch copy of this change (views-models#838, 2026-12-25):
- CRPS was better in 11 of 12 member-targets and unchanged in the twelfth. Members with `lambda_mix` 0.3 gained 6–13%.
- MCR moved closer to 1 in all 12. One-sided violence for the 0.3 members went from 11.7 to 1.4–2.0.
- The quantile score was better in 10 of 12, and about 3% worse for `eager` and `faint` sb.
- Brier was identical, because the change alters how large a pool draw is, not whether a draw is zero.

The same pattern holds at grid level in the Matryoshka check (`reports/matryoshka/LOG.md`, months 457–492). Cells that were quiet before and then had deaths had a median of 2–3 deaths. A pool from the whole map gave quiet cells a conditional mean about three times larger.

## Consequences

- MixtureBaseline's forecasts change from 1.10.0. To reproduce a run made with the old pool, pin views-baseline ≤ 1.9.0.
- For a quiet unit, the expected deaths the pool adds per month fall by roughly a factor of 4 to 7 (one-sided at `lambda_mix` 0.3: from about 45 to about 7–10, estimated as `lambda_mix` times the pool means, 150.3 against 22.2 and 32.3).
- For an active unit the pool's values are also outbreak sizes, which are smaller than the largest war months. The local window still provides most of its draws.
- The outbreak pool is much smaller: 112–269 values at country level instead of thousands. Each value is a real first month of violence, so this is less data but the right data.
- Not measured: chrome_crate as a whole, the validation partition, seeds other than 42, and grid-level members.
- Separate and not decided here: the four members share seed 42, which makes their draws partly identical (POSTMORTEM.md). That change belongs to the views-models configs.

## Alternatives rejected

- **Cap the pool at a percentile.** It adds a setting with no principled value, and every quiet unit still draws war-sized months up to the cap.
- **Scale draws to the unit**, for example by population or area. It needs new input data and is a larger model change.
- **Restrict the pool to similar units.** It needs a similarity definition, which makes it a new model.
- **Drop the global component** (`lambda_mix: 0`). It is possible today by config, but the members then become `ConflictologyModel` and lose the small chance of violence for quiet units.
