import json
from pathlib import Path
from itertools import combinations
from collections.abc import Iterator

import pandas as pd
import numpy as np
from scipy.stats import chi2, studentized_range, wilcoxon

KEYS = ["scenario", "instance", "optimizer", "seed"]
GROUP_INSTANCE = ["optimizer", "frac"]
GROUP_SEED = ["scenario", "instance", "optimizer", "frac"]
GRID_COLUMNS = ["incumbent", "incumbent_raw", "regret", "hv", "hvi"]
SPENT_TOL = 1e-9


def iter_results(run_dir: Path) -> Iterator[tuple[Path, dict, list[dict]]]:
    """Yield ``(file, meta, archive)`` for every result file, after basic checks.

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
            raise ValueError(f"{file}: spent {archive[-1]['spent']:.6f} exceeds budget {meta['budget']}.")
        if left >= 1 - SPENT_TOL:
            raise ValueError(f"{file}: {left:.4f} of budget {meta['budget']} left unused.")
        if [e["index"] for e in archive] != list(range(len(archive))):
            raise ValueError(f"{file}: archive indices are not 0..{len(archive) - 1}.")
        yield file, meta, archive


def load_runs(run_dir: Path) -> pd.DataFrame:
    """Single-objective runs as one row per evaluation (see ``iter_results`` for checks)."""
    rows: list[dict] = []
    for file, meta, archive in iter_results(run_dir):
        if len(meta["metrics"]) != 1:
            raise ValueError(f"{file}: expected a single objective, got {len(meta['metrics'])}.")
        metric = meta["metrics"][0]
        for entry in archive:
            rows.append({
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
            })
    df = pd.DataFrame(rows)
    check_unique_runs(df)
    return df.sort_values([*KEYS, "t"]).reset_index(drop=True)


def check_unique_runs(df: pd.DataFrame) -> None:    
    dup = df.duplicated(subset=[*KEYS, "t"], keep=False)
    if dup.any():
        runs = df.loc[dup, KEYS].drop_duplicates().to_dict("records")
        raise ValueError(f"Duplicate runs: {runs}")


def check_complete(df: pd.DataFrame) -> None:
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
    """Map each run's incumbent to a common budget grid b = k/B for k = 1, 2, ..., B"""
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
    """Per run: is the best value over all fidelities better than the best at z_max?"""
    df = df.copy()
    df["loss"] = np.where(df["minimize"], df["value"], -df["value"])
    top = df["fidelity"].isna() | (df["fidelity"] == df["z_max"])
    out = pd.DataFrame({
        "best_all": df.groupby(KEYS)["loss"].min(),
        "best_top": df[top].groupby(KEYS)["loss"].min(),
    })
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
        ``df`` sorted by run and t, with ``loss``, ``incumbent``,
        ``incumbent_raw`` and ``frac`` added.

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
        counted = counted.where(top, np.inf)    # lower fidelities never improve the incumbent
    df["incumbent"] = counted.groupby([df[k] for k in KEYS]).cummin().replace(np.inf, np.nan)
    df["incumbent_raw"] = np.where(df["minimize"], df["incumbent"], -df["incumbent"])
    df["frac"] = df["spent"] / df["budget"]
    return df


def normalized_regret(traces: pd.DataFrame) -> pd.DataFrame:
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
        Column to rank, lower is better: "incumbent" (single-objective loss)
        or "hvi" (multi-objective).

    Returns
    -------
    pd.DataFrame
        Columns scenario, instance, frac, optimizer, rank (1 = best, ties averaged).
    """
    seed_mean = traces.groupby(["scenario", "instance", "optimizer", "frac"])[value].mean()
    ranks = seed_mean.groupby(level=["scenario", "instance", "frac"]).rank(method="average")
    return ranks.rename("rank").reset_index()


def aggregate(df: pd.DataFrame, value: str, over: str = "instance") -> pd.DataFrame:
    if value not in df.columns:
        raise ValueError(f"Column {value!r} not in table; available: {list(df.columns)}.")

    if over == "instance":
        if "seed" in df.columns:
            # Regret table: collapse seeds first, one value per instance.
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
    eligible = table.loc[table["frac"] <= frac + 1e-9, "frac"]
    if eligible.empty:
        raise ValueError(f"No budget point at or below frac={frac}.")
    return table[table["frac"] == eligible.max()]


def budget_table(grid: pd.DataFrame, frac: float, value: str = "regret") -> pd.DataFrame:
    """Instance x optimizer table of the seed mean of ``value`` at the last grid point <= ``frac``."""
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
    """
    if values.isna().any().any():
        raise ValueError("rank_matrix needs a complete instance x optimizer table.")
    return values.rank(axis=1, method="average", ascending=minimize)


def friedman_test(values: pd.DataFrame, minimize: bool = True) -> tuple[float, int, float]:
    """Friedman rank-sum test as in scmamp 0.3.2 ``friedmanTest`` (no tie correction).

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

    Parameters
    ----------
    p_values : np.ndarray
        Unadjusted p-values, one per hypothesis.

    Returns
    -------
    np.ndarray
        Adjusted p-values in the input order (family-wise error control).
    """
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    scaled = (m - np.arange(m)) * p[order]          # (m - j + 1) p_(j), j = 1..m
    adjusted = np.minimum(1.0, np.maximum.accumulate(scaled))
    out = np.empty(m)
    out[order] = adjusted
    return out


def wilcoxon_holm(values: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Pairwise Wilcoxon signed-rank tests over instances, Holm-corrected.

    Parameters
    ----------
    values : pd.DataFrame
        Index = instance, columns = optimizer, cells = seed-mean regret.
    alpha : float, default 0.05
        Family-wise significance level.

    Returns
    -------
    pd.DataFrame
        One row per pair: ``a``, ``b``, ``median_diff`` (a - b; negative means
        a is better), ``wins_a`` (instances where a is better), statistic, p,
        p_holm, significant.
    """
    rows = []
    for a, b in combinations(values.columns, 2):
        diff = values[a] - values[b]
        res = wilcoxon(values[a], values[b])          # two-sided
        rows.append({"a": a, "b": b, "median_diff": float(diff.median()),
                     "wins_a": int((diff < 0).sum()), "statistic": float(res.statistic),
                     "p": float(res.pvalue)})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out["p"].to_numpy())
    out["significant"] = out["p_holm"] < alpha
    return out


def nemenyi_cd(k: int, n: int, alpha: float = 0.05) -> float:
    """Nemenyi critical difference as in scmamp 0.3.2 ``getNemenyiCD``.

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

