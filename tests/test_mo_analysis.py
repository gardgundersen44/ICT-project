"""Tests for src.mo_analysis: normalization, fronts, hypervolume, HVI traces."""

import numpy as np
import pandas as pd
import pytest

from src.mo_analysis import (
    hv_trace,
    hvi_traces,
    hypervolume_2d,
    nondominated,
    normalize_objectives,
)

# --- nondominated ---


def test_nondominated_removes_dominated_and_duplicates() -> None:
    pts = [[0, 1], [1, 0], [1, 1], [0, 1], [0.5, 1]]
    assert nondominated(pts).tolist() == [[0, 1], [1, 0]]


def test_nondominated_weakly_dominated_removed() -> None:
    """(0, 2) is weakly dominated by (0, 1): equal f1, worse f2."""
    assert nondominated([[0, 2], [0, 1]]).tolist() == [[0, 1]]


def test_nondominated_sorted_by_f1() -> None:
    front = nondominated([[0.9, 0.1], [0.1, 0.9], [0.5, 0.5]])
    assert front[:, 0].tolist() == [0.1, 0.5, 0.9]
    assert np.all(np.diff(front[:, 1]) < 0)


# --- hypervolume_2d ---


def test_hv_single_point() -> None:
    assert hypervolume_2d([[0.5, 0.5]], (2, 2)) == pytest.approx(2.25)


def test_hv_two_points_inclusion_exclusion() -> None:
    """[0,2]x[1,2] (2) + [1,2]x[0,2] (2) - overlap [1,2]x[1,2] (1) = 3."""
    assert hypervolume_2d([[0, 1], [1, 0]], (2, 2)) == pytest.approx(3.0)


def test_hv_ignores_dominated_and_duplicate_points() -> None:
    assert hypervolume_2d([[0, 1], [1, 0], [1, 1], [0, 1]], (2, 2)) == pytest.approx(3.0)


def test_hv_point_outside_reference_contributes_nothing() -> None:
    assert hypervolume_2d([[2.5, 0.0]], (2, 2)) == 0.0
    assert hypervolume_2d([], (2, 2)) == 0.0


def test_hv_matches_monte_carlo() -> None:
    rng = np.random.default_rng(0)
    pts = rng.random((30, 2))
    grid = np.random.default_rng(1).random((200_000, 2)) * 2
    dominated = np.zeros(len(grid), dtype=bool)
    for p in pts:
        dominated |= np.all(grid >= p, axis=1)
    assert hypervolume_2d(pts, (2, 2)) == pytest.approx(4 * dominated.mean(), abs=0.02)


# --- hv_trace ---


def test_hv_trace_non_decreasing_and_ends_at_full_hv() -> None:
    pts = np.random.default_rng(2).random((60, 2))
    trace = hv_trace(pts)
    assert np.all(np.diff(trace) >= 0)
    assert trace[-1] == pytest.approx(hypervolume_2d(pts))


def test_hv_trace_flat_on_dominated_point() -> None:
    trace = hv_trace([[0.2, 0.2], [0.5, 0.5], [0.1, 0.9]])
    assert trace[1] == trace[0]  # (0.5, 0.5) is dominated by (0.2, 0.2)
    assert trace[2] > trace[1]  # (0.1, 0.9) extends the front


# --- normalization and HVI ---


def _mo_frame() -> pd.DataFrame:
    """Two runs on one instance; run b contains the whole reference front."""
    base = {
        "scenario": "lcbench",
        "instance": "1",
        "budget": 3,
        "z_max": 52,
        "fidelity": 52,
        "cost": 1.0,
    }
    rows = []
    for opt, pts in (("a", [(10, 5), (8, 6), (9, 4)]), ("b", [(6, 8), (7, 3), (12, 2)])):
        for t, (f1, f2) in enumerate(pts, start=1):
            rows.append(
                {
                    **base,
                    "optimizer": opt,
                    "seed": 0,
                    "t": t,
                    "spent": float(t),
                    "f1": float(f1),
                    "f2": float(f2),
                }
            )
    return pd.DataFrame(rows)


def test_normalize_maps_instance_range_to_unit_interval() -> None:
    df = normalize_objectives(_mo_frame())
    assert df["g1"].min() == 0.0 and df["g1"].max() == 1.0
    assert df["g2"].min() == 0.0 and df["g2"].max() == 1.0


def test_normalize_rejects_flat_objective() -> None:
    df = _mo_frame().assign(f2=1.0)
    with pytest.raises(ValueError, match="No spread"):
        normalize_objectives(df)


def test_hvi_non_negative_non_increasing_and_zero_on_reference_front() -> None:
    out = hvi_traces(_mo_frame())
    assert (out["hvi"] >= 0).all()
    for _, run in out.groupby("optimizer"):
        assert np.all(np.diff(run["hvi"].to_numpy()) <= 0)
    # Global front: (6,8), (7,3), (12,2) -- all from run b, so b ends at HVI 0.
    final = out.groupby("optimizer")["hvi"].last()
    assert final["b"] == pytest.approx(0.0, abs=1e-12)
    assert final["a"] > 0
