"""Analysis of the results in ``results/final_so`` and ``results/final_mo``.

This module contains the functions needed to analyze the experiments. It
does the following:

1. Load the results and check that the experiment is complete and that
   each run is unique.
2. Compute the incumbent of each run and derive normalized regret and
   mean rank from it.
3. Map every run onto a common budget grid, so multi-fidelity and
   full-fidelity optimizers can be compared directly.
4. Report performance at chosen budget levels (10 %, 25 %, 50 % and 100 %).
5. Run the statistical tests: the Friedman test with Nemenyi critical
   differences, and pairwise Wilcoxon signed-rank tests with Holm correction.

Pipeline (single-objective)::

    load_runs -> check_complete -> incumbent_traces -> normalized_regret
    -> to_grid -> aggregate / instance_ranks / budget_table -> tests

The multi-objective analysis in ``mo_analysis`` replaces the incumbent and
regret with the hypervolume indicator. It reuses the grid, ranks and tests
of this module with ``value="hvi"``.

Definitions follow YAHPO Gym's experiment code (``yahpo_exps``,
``analyze_mf.R``) unless stated otherwise:

- The incumbent is the best loss found so far over all fidelities.
- Normalized regret uses the best and worst loss of any evaluation by any
  method on the instance.
- Curves are compared on a common grid b = k/B of the nominal budget B.
  YAHPO instead scaled each run by its own final spend.
- Ranks are computed on seed means per instance. Ties get the average rank.
- The Friedman test and Nemenyi critical difference follow scmamp 0.3.2.
"""

import json
from collections.abc import Iterator
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, studentized_range, wilcoxon

KEYS = ["scenario", "instance", "optimizer", "seed"]
"""Columns identifying one run."""

GROUP_INSTANCE = ["optimizer", "frac"]
"""Grouping for statistics over instances (after collapsing seeds)."""

GROUP_SEED = ["scenario", "instance", "optimizer", "frac"]
"""Grouping for statistics over seeds within one instance."""

GRID_COLUMNS = ["incumbent", "incumbent_raw", "regret", "hv", "hvi"]
"""Per-evaluation columns carried onto the budget grid by ``to_grid`` (if present)."""

SPENT_TOL = 1e-9
"""Tolerance for comparisons of spent budget; absorbs float error from summed costs."""


def iter_results(run_dir: Path) -> Iterator[tuple[Path, dict, list[dict]]]:
    """Yield ``(file, meta, archive)`` for every result file, after basic checks.

    Shared by the single- and multi-objective loaders, so both apply the
    same checks.

    Parameters
    ----------
    run_dir : Path
        Experiment folder (searched recursively for ``seed_*.json``).

    Yields
    ------
    tuple of (Path, dict, list of dict)
        File path, its ``meta`` and its ``archive``.

    Raises
    ------
    FileNotFoundError
        If there are no result files.
    ValueError
        On an empty archive, a budget overrun, at least one full evaluation
        left unused, or archive indices that are not 0..n-1.
    """
    files = sorted(run_dir.rglob("seed_*.json"))
    if not files:
        raise FileNotFoundError(f"No result files under {run_dir!r}")
    for file in files:
        with file.open(encoding="utf-8") as f:
            data = json.load(f)
        meta, archive = data["meta"], data["archive"]
        if not archive:
            raise ValueError(f"{file}: empty archive.")
        left = meta["budget"] - archive[-1]["spent"]
        if left < -SPENT_TOL:
            raise ValueError(
                f"{file}: spent {archive[-1]['spent']:.6f} exceeds budget {meta['budget']}."
            )
        if left >= 1 - SPENT_TOL:
            raise ValueError(f"{file}: {left:.4f} of budget {meta['budget']} left unused.")
        if [e["index"] for e in archive] != list(range(len(archive))):
            raise ValueError(f"{file}: archive indices are not 0..{len(archive) - 1}.")
        yield file, meta, archive


def load_runs(run_dir: Path) -> pd.DataFrame:
    """Load single-objective runs as one row per evaluation.

    Parameters
    ----------
    run_dir : Path
        Experiment folder.

    Returns
    -------
    pd.DataFrame
        Columns: scenario, instance, optimizer, seed, budget, z_max, t
        (1-based evaluation number), fidelity, cost, spent, value (raw
        metric value), metric, minimize. Sorted by run and t.

    Raises
    ------
    FileNotFoundError
        If there are no result files.
    ValueError
        If a file has more than one objective, fails a check in
        ``iter_results``, or a run appears twice (``check_unique_runs``).
    """
    rows: list[dict] = []
    for file, meta, archive in iter_results(run_dir):
        if len(meta["metrics"]) != 1:
            raise ValueError(f"{file}: expected a single objective, got {len(meta['metrics'])}.")
        metric = meta["metrics"][0]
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
                    "value": float(entry["values"][0]),
                    "metric": metric["name"],
                    "minimize": bool(metric["minimize"]),
                }
            )
    df = pd.DataFrame(rows)
    check_unique_runs(df)
    return df.sort_values([*KEYS, "t"]).reset_index(drop=True)


def check_unique_runs(df: pd.DataFrame) -> None:
    """Check that no run (scenario, instance, optimizer, seed) appears twice.

    Parameters
    ----------
    df : pd.DataFrame
        One row per evaluation, with ``KEYS`` and ``t``.

    Raises
    ------
    ValueError
        If an evaluation (run keys and t) occurs more than once, e.g. when
        two result files describe the same run.
    """
    dup = df.duplicated(subset=[*KEYS, "t"], keep=False)
    if dup.any():
        runs = df.loc[dup, KEYS].drop_duplicates().to_dict("records")
        raise ValueError(f"Duplicate runs: {runs}")


def check_complete(df: pd.DataFrame) -> None:
    """Check that the experiment is a complete, consistent design.

    Every instance must have every optimizer, every (instance, optimizer)
    every seed, every instance one budget, and every scenario one target
    (metric and direction). Comparisons are only fair on a complete design,
    so the analysis refuses to run otherwise.

    Parameters
    ----------
    df : pd.DataFrame
        One row per evaluation, with ``KEYS``, budget, metric and minimize.

    Raises
    ------
    ValueError
        Listing every problem found.
    """
    runs = df[KEYS + ["budget", "metric", "minimize"]].drop_duplicates()
    problems: list[str] = []

    # Each (scenario, instance) has every optimizer.
    expected_opts = frozenset(runs["optimizer"])
    per_instance = runs.groupby(["scenario", "instance"])["optimizer"].apply(frozenset)
    for (scenario, instance), found in per_instance.items():
        missing = expected_opts - found
        if missing:
            problems.append(f"{scenario}/{instance}: missing optimizers {sorted(missing)}")

    # Each (scenario, instance, optimizer) has every seed.
    expected_seeds = frozenset(runs["seed"])
    per_cell = runs.groupby(["scenario", "instance", "optimizer"])["seed"].apply(frozenset)
    for (scenario, instance, optimizer), found in per_cell.items():
        missing = expected_seeds - found
        if missing:
            problems.append(f"{scenario}/{instance}/{optimizer}: missing seeds {sorted(missing)}")

    # Each (scenario, instance) has exactly one budget.
    budgets = runs.groupby(["scenario", "instance"])["budget"].unique()
    for (scenario, instance), values in budgets.items():
        if len(values) > 1:
            problems.append(f"{scenario}/{instance}: multiple budgets {sorted(values)}")

    # Each scenario has exactly one (metric, minimize) combination.
    targets = runs.groupby("scenario")[["metric", "minimize"]].apply(
        lambda g: sorted(set(zip(g["metric"], g["minimize"])))
    )
    for scenario, combos in targets.items():
        if len(combos) > 1:
            problems.append(f"{scenario}: multiple targets (metric, minimize) {combos}")

    if problems:
        raise ValueError("Incomplete experiment:\n  " + "\n  ".join(problems))


def to_grid(traces: pd.DataFrame) -> pd.DataFrame:
    """Map each run's trace onto the common budget grid b = k/B, k = 1, ..., B.

    At grid point k the value is that of the last evaluation with
    ``spent <= k`` (a step function): the state a run had reached after
    spending k full-evaluation units. Using the nominal budget B for every
    run makes 25 % the same budget for all methods, whatever their
    fidelities and number of calls.

    Parameters
    ----------
    traces : pd.DataFrame
        One row per evaluation with ``KEYS``, budget, t, spent and any of
        ``GRID_COLUMNS``.

    Returns
    -------
    pd.DataFrame
        One row per run and grid point: ``KEYS``, budget, frac = k/B and the
        ``GRID_COLUMNS`` present. Grid points before a run's first
        evaluation are NaN (missing).

    Raises
    ------
    ValueError
        If a run's budget is not an integer.
    """
    cols = [c for c in GRID_COLUMNS if c in traces.columns]
    blocks = []
    for key, run in traces.sort_values([*KEYS, "t"]).groupby(KEYS, sort=True):
        budget = run["budget"].iloc[0]
        if float(budget) != int(budget):
            raise ValueError(f"{dict(zip(KEYS, key))}: grid needs an integer budget, got {budget}.")
        points = np.arange(1, int(budget) + 1)
        last = np.searchsorted(run["spent"].to_numpy(), points + SPENT_TOL, side="right") - 1
        block = pd.DataFrame({k: [v] * len(points) for k, v in zip(KEYS, key)})
        block["budget"] = budget
        block["frac"] = points / budget
        for col in cols:
            values = run[col].to_numpy()
            block[col] = np.where(last >= 0, values[np.maximum(last, 0)], np.nan)
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def best_below_top(df: pd.DataFrame) -> pd.DataFrame:
    """Per run: is the best value over all fidelities better than the best at z_max?

    Reports how often the incumbent definition matters: with YAHPO's rule
    (all fidelities count), a run whose best loss came from a lower
    fidelity gets a better incumbent than with top-fidelity evaluations only.

    Parameters
    ----------
    df : pd.DataFrame
        Output of ``load_runs``.

    Returns
    -------
    pd.DataFrame
        One row per run: ``KEYS``, best_all, best_top (losses, lower is
        better), gap = best_top - best_all, and below_top (True if the best
        came from a lower fidelity, or the run never reached z_max).
    """
    df = df.copy()
    df["loss"] = np.where(df["minimize"], df["value"], -df["value"])
    top = df["fidelity"].isna() | (df["fidelity"] == df["z_max"])
    out = pd.DataFrame(
        {
            "best_all": df.groupby(KEYS)["loss"].min(),
            "best_top": df[top].groupby(KEYS)["loss"].min(),
        }
    )
    out["gap"] = out["best_top"] - out["best_all"]
    out["below_top"] = out["best_top"].isna() | (out["gap"] > 0)
    return out.reset_index()


def incumbent_traces(df: pd.DataFrame, fidelity: str = "all") -> pd.DataFrame:
    """Running best loss per run.

    Parameters
    ----------
    df : pd.DataFrame
        Output of ``load_runs``.
    fidelity : {"all", "top"}, default "all"
        "all": every evaluation counts (YAHPO's rule). "top": only
        evaluations at the top fidelity count (sensitivity check); before a
        run's first top-fidelity evaluation the incumbent is NaN (missing).

    Returns
    -------
    pd.DataFrame
        ``df`` sorted by run and t, with ``loss`` (minimization-oriented
        value), ``incumbent``, ``incumbent_raw`` (incumbent in the metric's
        own direction) and ``frac`` (spent / budget) added.

    Raises
    ------
    ValueError
        If ``fidelity`` is not "all" or "top".
    """
    if fidelity not in ("all", "top"):
        raise ValueError(f"fidelity must be 'all' or 'top', got {fidelity!r}.")
    df = df.sort_values([*KEYS, "t"]).copy()
    df["loss"] = np.where(df["minimize"], df["value"], -df["value"])
    counted = df["loss"]
    if fidelity == "top":
        top = df["fidelity"].isna() | (df["fidelity"] == df["z_max"])
        counted = counted.where(top, np.inf)  # lower fidelities never improve the incumbent
    df["incumbent"] = counted.groupby([df[k] for k in KEYS]).cummin().replace(np.inf, np.nan)
    df["incumbent_raw"] = np.where(df["minimize"], df["incumbent"], -df["incumbent"])
    df["frac"] = df["spent"] / df["budget"]
    return df


def normalized_regret(traces: pd.DataFrame) -> pd.DataFrame:
    """Normalized regret of each incumbent, per instance (as YAHPO).

    regret = (incumbent - best) / (worst - best), where best and worst are
    the lowest and highest loss of *any* evaluation by *any* method on the
    instance (all fidelities). Regret is 0 at the best value anyone found
    and at most 1; it makes instances with different loss scales comparable.

    Parameters
    ----------
    traces : pd.DataFrame
        Output of ``incumbent_traces`` (needs ``loss`` and ``incumbent``).

    Returns
    -------
    pd.DataFrame
        Copy of ``traces`` with ``regret`` added.

    Raises
    ------
    ValueError
        If the loss has no spread on some instance (regret undefined).
    """
    traces = traces.copy()
    by_instance = traces.groupby(["scenario", "instance"])["loss"]
    best = by_instance.transform("min")
    worst = by_instance.transform("max")

    span = worst - best
    if (span <= 0).any():
        flat = traces.loc[span <= 0, ["scenario", "instance"]].drop_duplicates()
        raise ValueError(f"No spread in loss on: {flat.to_dict('records')}")

    traces["regret"] = (traces["incumbent"] - best) / span
    return traces


def instance_ranks(traces: pd.DataFrame, value: str = "incumbent") -> pd.DataFrame:
    """Rank optimizers per instance and budget point on the seed mean of ``value``.

    Parameters
    ----------
    traces : pd.DataFrame
        Gridded traces (output of ``to_grid``).
    value : str, default "incumbent"
        Column to rank (lower is better): "incumbent" (single-objective loss;
        gives the same ranks as "regret") or "hvi" (multi-objective).

    Returns
    -------
    pd.DataFrame
        Columns scenario, instance, frac, optimizer, rank (1 = best, ties averaged).
    """
    seed_mean = traces.groupby(["scenario", "instance", "optimizer", "frac"])[value].mean()
    ranks = seed_mean.groupby(level=["scenario", "instance", "frac"]).rank(method="average")
    return ranks.rename("rank").reset_index()


def aggregate(df: pd.DataFrame, value: str, over: str = "instance") -> pd.DataFrame:
    """Mean, standard deviation, SE and n of ``value`` per optimizer and budget point.

    Parameters
    ----------
    df : pd.DataFrame
        A gridded table: either per run (with a seed column, e.g. regret or
        hvi from ``to_grid``) or per instance (rank table from
        ``instance_ranks``).
    value : str
        Column to summarize.
    over : {"instance", "seed"}, default "instance"
        "instance": statistics over instances; per-run tables are first
        averaged over seeds, so each instance counts once and the SE
        reflects variation between instances. "seed": statistics over the
        seeds of each instance (per-instance plots and single-instance runs).

    Returns
    -------
    pd.DataFrame
        Grouping columns, mean, std, n and se = std / sqrt(n).

    Raises
    ------
    ValueError
        If ``value`` is missing, ``over`` is unknown, or ``over="seed"`` is
        used on a table without seeds.
    """
    if value not in df.columns:
        raise ValueError(f"Column {value!r} not in table; available: {list(df.columns)}.")

    if over == "instance":
        if "seed" in df.columns:
            # Per-run table: collapse seeds first, one value per instance.
            df = df.groupby(GROUP_SEED)[value].mean().reset_index()
        group = GROUP_INSTANCE
    elif over == "seed":
        if "seed" not in df.columns:
            raise ValueError("over='seed' needs a seed column (rank tables have none).")
        group = GROUP_SEED
    else:
        raise ValueError(f"over must be 'instance' or 'seed', got {over!r}.")

    stats = df.groupby(group)[value].agg(["mean", "std", "count"])
    stats["se"] = stats["std"] / np.sqrt(stats["count"])
    return stats.rename(columns={"count": "n"}).reset_index()


def at_budget(table: pd.DataFrame, frac: float) -> pd.DataFrame:
    """Rows at the last budget grid point at or below ``frac``.

    Single-scenario tables only: the grid point is chosen for the whole
    table, so scenarios with different budgets (different grids) would need
    to be handled one at a time.

    Parameters
    ----------
    table : pd.DataFrame
        Any table with a ``frac`` column on the budget grid.
    frac : float
        Target fraction of the budget, e.g. 0.25 (gives 31/126 for B = 126).

    Returns
    -------
    pd.DataFrame
        The rows at that grid point.

    Raises
    ------
    ValueError
        If no grid point lies at or below ``frac``.
    """
    eligible = table.loc[table["frac"] <= frac + SPENT_TOL, "frac"]
    if eligible.empty:
        raise ValueError(f"No budget point at or below frac={frac}.")
    return table[table["frac"] == eligible.max()]


def budget_table(grid: pd.DataFrame, frac: float, value: str = "regret") -> pd.DataFrame:
    """Instance x optimizer table of the seed mean of ``value`` at a budget point.

    The input to the Friedman, Nemenyi and Wilcoxon tests (as YAHPO: seed
    means per instance).

    Parameters
    ----------
    grid : pd.DataFrame
        Output of ``to_grid``.
    frac : float
        Target fraction of the budget; the last grid point at or below it is used.
    value : str, default "regret"
        Column holding the per-run performance measure on the budget grid
        (lower is better): "regret" (normalized regret, single-objective) or
        "hvi" (normalized hypervolume indicator, multi-objective).

    Returns
    -------
    pd.DataFrame
        Index (scenario, instance), one column per optimizer.
    """
    at = at_budget(grid, frac)
    return at.groupby(["scenario", "instance", "optimizer"])[value].mean().unstack("optimizer")


def rank_matrix(values: pd.DataFrame, minimize: bool = True) -> pd.DataFrame:
    """Rank methods within each instance (1 = best, ties get the average rank).

    Parameters
    ----------
    values : pd.DataFrame
        Index = instance, columns = optimizer, cells = seed-mean value.
    minimize : bool, default True
        Whether lower values are better.

    Returns
    -------
    pd.DataFrame
        Same shape as ``values``, holding ranks.

    Raises
    ------
    ValueError
        If the table has missing values (ranks need every method on every instance).
    """
    if values.isna().any().any():
        raise ValueError("rank_matrix needs a complete instance x optimizer table.")
    return values.rank(axis=1, method="average", ascending=minimize)


def friedman_test(values: pd.DataFrame, minimize: bool = True) -> tuple[float, int, float]:
    """Friedman rank-sum test as in scmamp 0.3.2 ``friedmanTest`` (no tie correction).

    H0: all methods perform equally, so every method's expected mean rank is
    (k + 1) / 2. The statistic
    ``12 N / (k (k + 1)) * (sum_j R_j^2 - k (k + 1)^2 / 4)`` with mean ranks
    R_j is approximately chi-squared with k - 1 degrees of freedom under H0.
    ``scipy.stats.friedmanchisquare`` applies a tie correction and would
    differ from scmamp when ties occur.

    Parameters
    ----------
    values : pd.DataFrame
        Index = instance, columns = optimizer, cells = seed-mean value.
    minimize : bool, default True
        Whether lower values are better.

    Returns
    -------
    statistic : float
        Friedman chi-squared statistic.
    df : int
        Degrees of freedom, k - 1.
    p_value : float
        Upper-tail chi-squared p-value.
    """
    n, k = values.shape
    mean_ranks = rank_matrix(values, minimize).mean(axis=0).to_numpy()
    stat = 12 * n / (k * (k + 1)) * (np.sum(mean_ranks**2) - k * (k + 1) ** 2 / 4)
    return float(stat), k - 1, float(chi2.sf(stat, k - 1))


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values.

    With sorted p-values p_(1) <= ... <= p_(m), the adjusted values are
    ``min(1, max_{j <= i} (m - j + 1) p_(j))``. Controls the family-wise
    error rate like Bonferroni, but is uniformly more powerful.

    Parameters
    ----------
    p_values : np.ndarray
        Unadjusted p-values, one per hypothesis.

    Returns
    -------
    np.ndarray
        Adjusted p-values in the input order.
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    scaled = (m - np.arange(m)) * p[order]  # (m - j + 1) p_(j), j = 1..m
    adjusted = np.minimum(1.0, np.maximum.accumulate(scaled))
    out = np.empty(m)
    out[order] = adjusted
    return out


def wilcoxon_holm(values: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Pairwise Wilcoxon signed-rank tests over instances, Holm-corrected.

    A more powerful check of individual pairs than the Nemenyi critical
    difference (Benavoli et al., 2016): each pair is tested on its own
    per-instance differences, so the result does not depend on which other
    methods are in the comparison.

    Parameters
    ----------
    values : pd.DataFrame
        Index = instance, columns = optimizer, cells = seed-mean value
        (regret or hvi; lower is better).
    alpha : float, default 0.05
        Family-wise significance level.

    Returns
    -------
    pd.DataFrame
        One row per pair: ``a``, ``b``, ``median_diff`` (a - b; negative means
        a is better), ``wins_a`` and ``wins_b`` (instances where a or b is
        better; ties count for neither), statistic, p, p_holm, significant.
    """
    rows = []
    for a, b in combinations(values.columns, 2):
        diff = values[a] - values[b]
        res = wilcoxon(values[a], values[b])  # two-sided
        rows.append(
            {
                "a": a,
                "b": b,
                "median_diff": float(diff.median()),
                "wins_a": int((diff < 0).sum()),
                "wins_b": int((diff > 0).sum()),
                "statistic": float(res.statistic),
                "p": float(res.pvalue),
            }
        )
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"].to_numpy())
    out["significant"] = out["p_holm"] < alpha
    return out


def nemenyi_cd(k: int, n: int, alpha: float = 0.05) -> float:
    """Nemenyi critical difference as in scmamp 0.3.2 ``getNemenyiCD``.

    ``CD = q_{1-alpha}(k, k (n - 1)) / sqrt(2) * sqrt(k (k + 1) / (6 n))``,
    with q the studentized range quantile. Two methods differ significantly
    if their mean ranks differ by more than CD. scmamp uses the finite
    degrees of freedom k (n - 1), not infinity.

    Parameters
    ----------
    k : int
        Number of methods.
    n : int
        Number of instances.
    alpha : float, default 0.05
        Significance level.

    Returns
    -------
    float
        Critical difference in mean-rank units.
    """
    q = studentized_range.ppf(1 - alpha, k, k * (n - 1)) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6 * n)))


def cd_groups(mean_ranks: pd.Series, cd: float) -> list[tuple[str, ...]]:
    """Groups of methods whose mean ranks lie within the critical difference.

    Mirrors scmamp's ``plotCD``: from each method, extend to the furthest
    method with 0 < rank difference < cd; drop intervals that are contained
    in the previous one.

    Parameters
    ----------
    mean_ranks : pd.Series
        Mean rank per optimizer.
    cd : float
        Critical difference.

    Returns
    -------
    list of tuple of str
        Each tuple lists the methods joined by one bar, best first.
    """
    order = mean_ranks.sort_values()
    names, r = list(order.index), order.to_numpy()
    groups: list[tuple[int, int]] = []
    for i in range(len(r)):
        within = [j for j in range(len(r)) if 0 < r[j] - r[i] < cd]
        if within:
            j = max(within)
            if not groups or groups[-1][1] < j:
                groups.append((i, j))
    return [tuple(names[i : j + 1]) for i, j in groups]