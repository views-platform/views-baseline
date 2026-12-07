"""Dual-input tests (PR-2 S10, ADR-019): every model accepts a pandas DataFrame OR a
views_frames FeatureFrame, and both routes produce identical output.

Equivalence is **exact** (not merely close): a DataFrame and the FeatureFrame built from it
via ``to_feature_frame`` converge to the *same* float32 FeatureFrame inside every model's
entry boundary, so the downstream windowing, fitting, and seeded sampling are byte-identical.
"""

import numpy as np
import pytest
from conftest import make_dummy_df, make_dummy_ff

from views_baseline.model.catalog import BaselineModelCatalog
from views_baseline.model.models.distributional import (
    ConflictologyModel,
    EmpiricalKDEMixtureConflictology,
    InterpolatedQuantileConflictology,
    KDEConflictology,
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

pytest.importorskip("views_frames")

_P = {"test": (493, 540)}
_BASE = dict(targets=["y1", "y2"], partition_dict=_P, loa="pgm")

# (name, zero-arg factory) — factories so each fit() gets a fresh instance.
_MODELS = [
    ("ZeroModel", lambda: ZeroModel(**_BASE)),
    ("LocfModel", lambda: LocfModel(**_BASE)),
    ("AverageModel", lambda: AverageModel(**_BASE, window_months=3)),
    ("ConflictologyModel",
     lambda: ConflictologyModel(**_BASE, window_months=3, n_samples=8, seed=42)),
    ("MixtureBaseline",
     lambda: MixtureBaseline(**_BASE, window_months=3, lambda_mix=0.1, n_samples=8, seed=42)),
    ("ParametricConflictology",
     lambda: ParametricConflictology(**_BASE, window_months=3, n_samples=8,
                                     family="nb", transform="none", seed=42)),
    ("ParametricHurdleConflictology",
     lambda: ParametricHurdleConflictology(**_BASE, window_months=3, n_samples=8,
                                           family="gamma", transform="none", seed=42)),
    ("InterpolatedQuantileConflictology",
     lambda: InterpolatedQuantileConflictology(**_BASE, window_months=3, n_samples=8, seed=42)),
    ("RollingConflictology",
     lambda: RollingConflictology(**_BASE, window_months=3, n_samples=8, seed=42)),
    ("PooledConflictology",
     lambda: PooledConflictology(**_BASE, window_months=3, n_samples=8, pool_by="map", seed=42)),
    ("RollingPooledConflictology",
     lambda: RollingPooledConflictology(**_BASE, window_months=3, n_samples=8, pool_by="map",
                                        seed=42)),
    ("NeighbourhoodConflictology",
     lambda: NeighbourhoodConflictology(**_BASE, window_months=3, n_samples=8, radius=1,
                                        seed=42)),
    ("RollingNeighbourhoodConflictology",
     lambda: RollingNeighbourhoodConflictology(**_BASE, window_months=3, n_samples=8, radius=1,
                                               seed=42)),
    ("KDEConflictology",
     lambda: KDEConflictology(**_BASE, window_months=3, n_samples=8, bandwidth=1.0, seed=42)),
    ("EmpiricalKDEMixtureConflictology",
     lambda: EmpiricalKDEMixtureConflictology(**_BASE, window_months=3, n_samples=8,
                                              alpha=0.5, bandwidth=1.0, seed=42)),
]
_IDS = [n for n, _ in _MODELS]
# MatryoshkaConflictology is left out on purpose: it needs ten years of history and a grid with
# countries, which the tiny frames here lack. It has its own DataFrame-vs-FeatureFrame test
# (test_matryoshka.py), and it is the one exception to C-34: predict reads the target values,
# because a forecast from origin train_end + k draws from the history up to that month (ADR-024).
# test_matryoshka_predict_needs_its_target_columns pins the exception.
_LEFT_OUT = {"MatryoshkaConflictology"}


def test_the_list_above_covers_every_catalogued_model():
    """A new model added to the catalog but not to _MODELS would have no DataFrame-vs-
    FeatureFrame check (#207). Leaving one out must be explicit, in _LEFT_OUT, with a reason."""
    catalogued = set(BaselineModelCatalog(config={}, partition_dict={}, loa="pgm").list_models())
    assert _LEFT_OUT <= catalogued, f"_LEFT_OUT has non-catalogued: {_LEFT_OUT - catalogued}"
    assert set(_IDS) == catalogued - _LEFT_OUT, (
        f"only in catalog: {sorted(catalogued - _LEFT_OUT - set(_IDS))}; "
        f"only here: {sorted(set(_IDS) - catalogued)}"
    )


@pytest.mark.parametrize("factory", [f for _, f in _MODELS], ids=_IDS)
def test_df_and_featureframe_inputs_are_equivalent(factory):
    df = make_dummy_df()
    ff = make_dummy_ff()  # == to_feature_frame(df, loa="pgm", targets=["y1", "y2"])

    out_df = factory().fit(df).predict(df=df, sequence_number=0, output_length=2)
    out_ff = factory().fit(ff).predict(df=ff, sequence_number=0, output_length=2)

    assert set(out_df) == set(out_ff)
    for t in out_df:
        np.testing.assert_array_equal(out_df[t].values, out_ff[t].values)
        np.testing.assert_array_equal(
            np.asarray(out_df[t].index.unit), np.asarray(out_ff[t].index.unit)
        )
        np.testing.assert_array_equal(
            np.asarray(out_df[t].index.time), np.asarray(out_ff[t].index.time)
        )


@pytest.mark.parametrize("factory", [f for _, f in _MODELS], ids=_IDS)
def test_predict_does_not_require_target_columns(factory):
    """predict() reads only the index (level + entities), never the target values (C-34).

    A frame that carries the (time, entity) index but no target columns — e.g. a true
    forecast frame — still yields a full prediction grid, restoring the pre-PR-2
    column-agnostic predict contract.
    """
    df = make_dummy_df()
    index_only = df.drop(columns=["y1", "y2"])
    out = factory().fit(df).predict(df=index_only, sequence_number=0, output_length=2)
    assert set(out) == {"y1", "y2"}
    for t in out:  # a full grid (2 entities x output_length=2), not a collapsed/empty frame
        assert out[t].values.shape[0] == 2 * 2


def test_dataframe_input_is_float32_lifted_not_a_float64_fastpath():
    """A DataFrame input genuinely goes through the float32 FeatureFrame lift, not a hidden
    float64 path: a non-float32-exact target magnitude is float32-rounded in the forecast.

    This is the meaningful counterpart to the (necessarily self-identical) df==FF test: if a
    future change reintroduced a float64 DataFrame fast-path, the output would carry the
    unrounded float64 value and this assertion would fail (C-36).
    """
    val = 0.1  # not exactly representable in float32 or float64, and float32(0.1) != float64(0.1)
    df = make_dummy_df()
    df["y1"] = val  # constant, non-float32-exact
    model = LocfModel(targets=["y1", "y2"], partition_dict=_P, loa="pgm").fit(df)
    # Assert on the FITTED STATE, not the output: the output PredictionFrame is always float32
    # so it cannot distinguish the internal path. last_observations carries the pooled value
    # (float32-rounded by the FF lift, upcast to float64), which WOULD be float64(val) if a
    # float64 DataFrame fast-path were reintroduced.
    stored = model.last_observations[1]["y1"]
    assert stored == np.float32(val)  # float32-rounded, as the FF lift dictates
    assert stored != np.float64(val)  # a float64 fast-path would store the unrounded value
    assert np.float32(val) != np.float64(val)  # the rounding is observable (guard is real)


def test_zero_model_is_data_independent():
    """ZeroModel fits AND predicts from a target-column-free index (C-34)."""
    index_only = make_dummy_df().drop(columns=["y1", "y2"])
    model = ZeroModel(targets=["y1", "y2"], partition_dict=_P, loa="pgm")
    out = model.fit(index_only).predict(df=index_only, sequence_number=0, output_length=2)
    assert set(out) == {"y1", "y2"}
    for t in out:
        assert out[t].values.shape[0] == 2 * 2  # non-empty grid (2 entities x output_length)
        assert (out[t].values == 0.0).all()


@pytest.mark.parametrize("factory", [f for _, f in _MODELS], ids=_IDS)
def test_featureframe_input_produces_valid_output(factory):
    """A FeatureFrame alone (no DataFrame anywhere) drives a full fit/predict."""
    ff = make_dummy_ff()
    out = factory().fit(ff).predict(df=ff, sequence_number=0, output_length=3)

    assert set(out) == {"y1", "y2"}
    for t in out:
        assert out[t].values.shape[0] > 0
        assert not np.isnan(out[t].values).any()


def test_matryoshka_predict_needs_its_target_columns():
    """The C-34 exception (ADR-024): an index-only frame fails loudly at predict, by name."""
    from views_baseline.model.models.distributional.matryoshka import MatryoshkaConflictology

    df = make_dummy_df()
    m = MatryoshkaConflictology(**_BASE, n_samples=8, country_column="c_id",
                                backtest_cutoffs=1, backtest_horizon=1,
                                stability_refits=False,
                                dolls=["cell", "near", "country", "map"], seed=42)
    m.knobs = {"y1": {}, "y2": {}}            # predict must fail before it uses the knobs
    with pytest.raises(ValueError, match=r"missing required target column\(s\) \['y1'"):
        m.predict(df=df.drop(columns=["y1", "y2"]), sequence_number=0, output_length=2)
