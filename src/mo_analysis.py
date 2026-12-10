"""Multi-objective analysis: normalization, Pareto fronts and the hypervolume indicator.

This module turns two-objective runs into one performance value per run and
budget point. It does the following:

1. Load the results with both objectives oriented for minimization.
   Maximized metrics such as accuracy are negated.
2. Normalize each objective per instance to [0, 1] over all evaluations of
   all methods.
3. Build the reference front P*, the non-dominated set of all evaluations on
   the instance.
4. Compute each run's hypervolume indicator after every evaluation:
   HVI_t = HV(P*; r) - HV(P_t; r) >= 0. Lower is better.

The result plays the role of normalized regret in the single-objective
study. The grid, ranks and tests of ``analysis`` are reused with
``value="hvi"``.

Definitions follow YAHPO Gym's ``analyze_mo.R`` (emoa 0.5-0.1). The
reference point r = (2, 2) is the normalized maximum plus 1. Every
normalized point lies strictly below it, so the extreme points of a front
still contribute. Two objectives only, with an exact sweep hypervolume.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis import KEYS, check_unique_runs, iter_results

OBJECTIVES = ("f1", "f2")
"""Columns of the two minimization-oriented objectives, in metric order."""

REF_POINT = (2.0, 2.0)
"""Reference point in normalized coordinates: normalized maximum (1) plus 1, as YAHPO."""

HV_TOL = 1e-12
"""Tolerance below zero for HVI before it is treated as an error (rounding only)."""


def load_mo_runs(run_dir: Path) -> tuple[pd.DataFrame, list[str]]:
    """Two-objective runs as one row per evaluation, both objectives minimized.

    Parameters
    ----------
    run_dir : Path
        Experiment folder.

    Returns
    -------
    df : pd.DataFrame
        One row per evaluation: run keys, budget, z_max, t, fidelity, cost,
        spent, ``f1``/``f2`` (raw values, negated where maximized), and
        ``metric``/``minimize`` as joined strings (for ``check_complete``).
    names : list of str
        Metric names in the order of ``f1``, ``f2``.

    Raises
    ------
    ValueError
        If a file does not have exactly two objectives, or files disagree
        on the objectives.
    """
    rows: list[dict] = []
    names: list[str] | None = None
    for file, meta, archive in iter_results(run_dir):
        metrics = meta["metrics"]
        if len(metrics) != 2:
            raise ValueError(f"{file}: expected two objectives, got {len(metrics)}.")
        these = [m["name"] for m in metrics]
        if names is None:
            names = these
        elif these != names:
            raise ValueError(f"{file}: objectives {these} differ from {names}.")
        signs = [1.0 if m["minimize"] else -1.0 for m in metrics]
        for entry in archive:
            rows.append(
                {
                    "scenario": meta["scenario"],
                    "instance": str(meta["instance"]),
                    "optimizer": meta["optimizer"],
                    "seed": int(meta["seed"]),
                    "budget": meta["budget"],
                    "z_max": meta.get("z_max"),
                    "t": entry["index"] + 1,
                    "fidelity": entry.get("fidelity"),
                    "cost": float(entry["cost"]),
                    "spent": float(entry["spent"]),
                    "f1": signs[0] * float(entry["values"][0]),
                    "f2": signs[1] * float(entry["values"][1]),
                    "metric": ",".join(these),
                    "minimize": ",".join(str(bool(m["minimize"])) for m in metrics),
                }
            )
    df = pd.DataFrame(rows)
    check_unique_runs(df)
    return df.sort_values([*KEYS, "t"]).reset_index(drop=True), names


def normalize_objectives(df: pd.DataFrame) -> pd.DataFrame:
    """Min-max normalize ``f1``, ``f2`` per instance over all evaluations of all methods.

    Parameters
    ----------
    df : pd.DataFrame
        Output of ``load_mo_runs``.

    Returns
    -------
    pd.DataFrame
        Copy with ``g1``, ``g2`` in [0, 1].

    Raises
    ------
    ValueError
        If an objective has no spread on some instance.
    """
    df = df.copy()
    by = df.groupby(["scenario", "instance"])
    for f, g in zip(OBJECTIVES, ("g1", "g2")):
        lo, hi = by[f].transform("min"), by[f].transform("max")
        span = hi - lo
        if (span <= 0).any():
            flat = df.loc[span <= 0, ["scenario", "instance"]].drop_duplicates()
            raise ValueError(f"No spread in {f} on: {flat.to_dict('records')}")
        df[g] = (df[f] - lo) / span
    return df


def nondominated(points: np.ndarray) -> np.ndarray:
    """Non-dominated subset of 2-D points (minimization), duplicates removed.

    Sort by f1 (ties by f2), then keep a point only if its f2 is strictly
    below every f2 seen so far.

    Parameters
    ----------
    points : array_like, shape (n, 2)

    Returns
    -------
    np.ndarray, shape (m, 2)
        The front, sorted by f1 ascending (f2 strictly descending).
    """
    pts = np.unique(np.asarray(points, dtype=float).reshape(-1, 2), axis=0)
    front, best = [], np.inf
    for p in pts[np.lexsort((pts[:, 1], pts[:, 0]))]:
        if p[1] < best:
            front.append(p)
            best = p[1]
    return np.array(front).reshape(-1, 2)


def hypervolume_2d(points: np.ndarray, ref: tuple[float, float] = REF_POINT) -> float:
    """Exact hypervolume of a 2-D point set w.r.t. ``ref`` (minimization).

    With the non-dominated points sorted by f1 ascending (f2 then strictly
    descending), the dominated region splits into vertical strips::

        HV = sum_i (f1_{i+1} - f1_i) * (r2 - f2_i),   with f1_{m+1} = r1.

    Parameters
    ----------
    points : array_like, shape (n, 2)
        Any points. Dominated ones and points not strictly below ``ref``
        contribute nothing.
    ref : tuple of float, default (2, 2)
        Reference point.

    Returns
    -------
    float
        Area dominated by the points and bounded by ``ref``.
    """
    r = np.asarray(ref, dtype=float)
    front = nondominated(points)
    front = front[np.all(front < r, axis=1)]
    if len(front) == 0:
        return 0.0
    widths = np.diff(np.append(front[:, 0], r[0]))
    return float(np.sum(widths * (r[1] - front[:, 1])))


def hv_trace(points: np.ndarray, ref: tuple[float, float] = REF_POINT) -> np.ndarray:
    """Hypervolume of the first t points, for t = 1, ..., n.

    The front is updated only when a new point is not weakly dominated by
    it, so the trace is non-decreasing.

    Parameters
    ----------
    points : array_like, shape (n, 2)
        Evaluations in the order they were made.
    ref : tuple of float, default (2, 2)
        Reference point.

    Returns
    -------
    np.ndarray, shape (n,)
        Hypervolume of the run's front after each evaluation.
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    out = np.empty(len(pts))
    front, hv = np.empty((0, 2)), 0.0
    for t, p in enumerate(pts):
        if not np.any(np.all(front <= p, axis=1)):
            front = nondominated(np.vstack([front, p]))
            hv = hypervolume_2d(front, ref)
        out[t] = hv
    return out


def hvi_traces(df: pd.DataFrame, ref: tuple[float, float] = REF_POINT) -> pd.DataFrame:
    """Normalized hypervolume indicator after every evaluation of every run.

    A run's evaluations are a subset of all evaluations on the instance, so
    its hypervolume can never exceed HV(P*). HVI is therefore non-negative
    and non-increasing along a run. It is 0 once the run has found the whole
    reference front.

    Parameters
    ----------
    df : pd.DataFrame
        Output of ``load_mo_runs``.
    ref : tuple of float, default (2, 2)
        Reference point in normalized coordinates.

    Returns
    -------
    pd.DataFrame
        ``df`` normalized (``g1``, ``g2``) with ``hv`` (the run's front so
        far), ``hv_ref`` (the instance's reference front P*),
        ``hvi = hv_ref - hv`` and ``frac = spent / budget``.

    Raises
    ------
    ValueError
        If some HVI is negative beyond rounding (would mean P* is wrong).
    """
    df = normalize_objectives(df).sort_values([*KEYS, "t"]).reset_index(drop=True)
    df["hv"] = np.nan
    df["hv_ref"] = np.nan
    for _, inst in df.groupby(["scenario", "instance"]):
        hv_ref = hypervolume_2d(inst[["g1", "g2"]].to_numpy(), ref)
        df.loc[inst.index, "hv_ref"] = hv_ref
        for _, run in inst.groupby(KEYS[2:]):  # optimizer, seed
            df.loc[run.index, "hv"] = hv_trace(run[["g1", "g2"]].to_numpy(), ref)
    df["hvi"] = df["hv_ref"] - df["hv"]
    if (df["hvi"] < -HV_TOL).any():
        raise ValueError("Negative hypervolume indicator: a run beats the reference front.")
    df["hvi"] = df["hvi"].clip(lower=0.0)
    df["frac"] = df["spent"] / df["budget"]
    return df
