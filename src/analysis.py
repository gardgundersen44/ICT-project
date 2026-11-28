import json
from pathlib import Path

import pandas as pd
import numpy as np

KEYS = ["scenario", "instance", "optimizer", "seed"]
GROUP_INSTANCE = ["optimizer", "frac"]
GROUP_SEED = ["scenario", "instance", "optimizer", "frac"]
GRID_COLUMNS = ["incumbent", "incumbent_raw", "regret"]
SPENT_TOL = 1e-9

def load_runs(run_dir: Path) -> pd.DataFrame:
    files = sorted(run_dir.rglob("seed_*.json"))
    if not files:
        raise FileNotFoundError(f"No result files under {run_dir!r}")
    
    rows: list[dict] = []
    for file in files:
        with file.open(encoding="utf-8") as f:
            data = json.load(f)
            
        meta, archive = data["meta"], data["archive"]
        
        if len(meta["metrics"]) != 1:
            raise ValueError(f"{file}: expected a single objective, got {len(meta['metrics'])}.")
       
        if not archive:
            raise ValueError(f"{file}: empty archive.")
        spent = archive[-1]["spent"]
        left = meta["budget"] - spent
        if left < -1e-9:
            raise ValueError(f"{file}: spent {spent:.6f} exceeds budget {meta['budget']}.")
        if left >= 1 - 1e-9:
            raise ValueError(f"{file}: {left:.4f} of budget {meta['budget']} left unused.")
            
        if [entry["index"] for entry in archive] != list(range(len(archive))):
            raise ValueError(f"{file}: archive indices are not 0..{len(archive) - 1}.")
        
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

def incumbent_traces(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values([*KEYS, "t"]).copy()
    df["loss"] = np.where(df["minimize"], df["value"], -df["value"])
    df["incumbent"] = df.groupby(KEYS)["loss"].cummin()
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

def instance_ranks(traces: pd.DataFrame) -> pd.DataFrame:
    seed_mean = traces.groupby(["scenario", "instance", "optimizer", "frac"])["incumbent"].mean()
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
    # Multi-scenario tables have different budget grids: apply per scenario.
    eligible = table.loc[table["frac"] <= frac + 1e-9, "frac"]
    if eligible.empty:
        raise ValueError(f"No budget point at or below frac={frac}.")
    return table[table["frac"] == eligible.max()]
