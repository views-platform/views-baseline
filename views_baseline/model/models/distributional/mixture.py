from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from views_baseline.model.defaults import DEFAULT_SEED
from views_baseline.model.frames.input import panel, to_feature_frame, to_level
from views_baseline.model.frames.output import sample_prediction_grid
from views_baseline.model.frames.pooling import sort_train_panel, tail_pools
from views_baseline.model.grid import train_test_boundary

if TYPE_CHECKING:
    import pandas as pd
    from views_frames import FeatureFrame

logger = logging.getLogger(__name__)


def _rows_after_full_window(s_unit: np.ndarray, window_months: int) -> np.ndarray:
    """Indices of the rows whose unit has at least ``window_months`` earlier rows.

    ``s_unit`` is sorted by (unit, time), as ``sort_train_panel`` returns it. The same for
    every target, so ``fit`` computes it once.
    """
    rows = np.arange(s_unit.size)
    is_first = np.ones(s_unit.size, dtype=bool)
    is_first[1:] = s_unit[1:] != s_unit[:-1]
    unit_start = np.maximum.accumulate(np.where(is_first, rows, 0))
    return np.flatnonzero(rows - unit_start >= window_months)


def _outbreak_values(
    v: np.ndarray, rows_after_window: np.ndarray, window_months: int
) -> np.ndarray:
    """The positive values of ``v`` that follow ``window_months`` all-zero rows of the same unit.

    ``v`` is one target of the training panel sorted by (unit, time); ``rows_after_window``
    comes from ``_rows_after_full_window``. A row qualifies when its value is positive, its unit
    has at least ``window_months`` earlier rows, and none of those ``window_months`` rows is
    positive. The window is counted in rows, as the local window is (``tail_pools``). Rows
    keep their (unit, time) order. Returns float64.
    """
    positive = v > 0
    # positives_before[i] = number of positive rows before row i. A qualifying row's window
    # starts inside its own unit, so the difference never counts another unit's rows.
    positives_before = np.zeros(v.size + 1, dtype=np.int64)
    np.cumsum(positive, out=positives_before[1:])
    r = rows_after_window
    quiet = positives_before[r] == positives_before[r - window_months]
    return v[r[positive[r] & quiet]].astype(np.float64)


class MixtureBaseline:
    # The config keys the catalog passes to this constructor, beyond targets, partition_dict
    # and loa (ADR-025). The gate requires each of them (ADR-021).
    CONFIG_KEYS: tuple[str, ...] = ("window_months", "lambda_mix", "n_samples", "seed")

    distributional = True

    def __init__(
        self,
        targets: list[str],
        window_months: int,
        lambda_mix: float,
        n_samples: int,
        partition_dict: dict,
        loa: str,
        seed: int = DEFAULT_SEED,
    ):
        """
        Mixture empirical baseline that combines local history with a global pool of
        outbreak values, to avoid the zero-probability trap.

        Each draw comes, with probability ``lambda_mix``, from the global pool; otherwise from
        the unit's last ``window_months`` values. The global pool holds the outbreak values of
        the training panel: positive values whose own unit had no positive value in the
        previous ``window_months`` rows (ADR-026). It answers "how large is violence when it
        starts in a quiet place", so a quiet unit cannot draw the largest month of a long war.
        """
        self.targets = targets
        self.window_months = window_months
        self.lambda_mix = lambda_mix
        self.n_samples = n_samples
        self.partition_dict = partition_dict
        self.loa = loa
        self.seed = seed
        self.local_pool = None
        self.global_pool = None
        self.entity_ids = None

    def fit(self, df: pd.DataFrame | FeatureFrame) -> MixtureBaseline:
        test_start, train_end = train_test_boundary(self.partition_dict)

        ff = to_feature_frame(df, loa=self.loa, targets=self.targets)
        time, unit, values = panel(ff, self.targets)

        # One (entity, time) sort of the training panel feeds BOTH pools (no re-sort):
        self.entity_ids, s_unit, s_vals = sort_train_panel(
            time, unit, values, self.targets, train_end
        )
        # Local pool: last window_months values per entity (the shared windowing; NaN-guarded).
        self.local_pool = tail_pools(
            self.entity_ids, s_unit, s_vals, self.targets, self.window_months
        )
        # Global pool: the outbreak values (ADR-026) — see `_outbreak_values`. It reads the whole
        # train panel, not only the tail, so it fails loud on any NaN here too (C-33; tail_pools
        # only guards the tail).
        self.global_pool = {}
        rows_after_window = _rows_after_full_window(s_unit, self.window_months)
        for t in self.targets:
            v = s_vals[t]
            if np.isnan(v).any():
                raise ValueError(
                    f"MixtureBaseline: NaN target value in the training panel for target "
                    f"{t!r}; the global pool requires complete target data."
                )
            self.global_pool[t] = _outbreak_values(v, rows_after_window, self.window_months)
            if self.global_pool[t].size == 0:
                logger.warning(
                    "MixtureBaseline: no outbreak values for target %r (no positive value "
                    "follows %d all-zero rows of the same unit in the training panel); its "
                    "draws come from the local window only.", t, self.window_months,
                )

        return self

    def _sample(self, cid: int, target: str, rng: np.random.Generator) -> np.ndarray:
        """Generate n_samples by mixing local and global pools."""
        local = self.local_pool[cid][target]
        gpool = self.global_pool[target]

        if len(gpool) == 0:
            # No outbreak values (fit() has warned) — local only
            return rng.choice(local, size=self.n_samples)

        use_global = rng.random(self.n_samples) < self.lambda_mix
        n_global = int(np.sum(use_global))
        n_local = self.n_samples - n_global

        samples = np.empty(self.n_samples, dtype=np.float64)
        samples[use_global] = rng.choice(gpool, size=n_global)
        samples[~use_global] = rng.choice(local, size=n_local)
        return samples

    def predict(
        self, df: pd.DataFrame | FeatureFrame, sequence_number: int, output_length: int
    ) -> dict:
        level = to_level(df, loa=self.loa)
        test_start, _ = train_test_boundary(self.partition_dict)
        return sample_prediction_grid(
            entity_ids=self.entity_ids, fitted_state=self.local_pool, model_name="MixtureBaseline",
            targets=self.targets, n_samples=self.n_samples, level=level,
            test_start=test_start,
            sequence_number=sequence_number, output_length=output_length, seed=self.seed,
            draw_cell=self._sample,
        )
