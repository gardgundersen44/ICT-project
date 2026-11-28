"""Turn finished STRATA experiments into figures and summary tables.

Usage
-----
    uv run python analyze.py results/lcbench_ff [results/other ...]

For each run directory: load → check completeness → incumbents → regret →
common budget grid (k / B) → ranks → aggregate → write ``<run_dir>/figures/``:

- ``regret.pdf``               mean normalized regret, panels full / multi-fidelity
- ``rank.pdf``                 mean rank, panels full / multi-fidelity (from 10 %)
- ``rank_all.pdf``             all methods in one panel, no bands (overview)
- ``regret_per_instance.pdf``  one panel per instance, ±1 SE over seeds
- ``summary.csv``              mean, SE, n of regret and rank at 10 / 25 / 50 / 100 %
- ``per_seed.csv``             each run's incumbent value at 25 % and 100 %
- ``incumbent_fidelity.csv``   per run: is the best value below the top fidelity?

Bands are ±1 SE over instances; with a single instance (pilot runs) they
fall back to ±1 SE over seeds, and the figure says so in its y-label.
PNG copies are written next to each PDF for quick viewing.
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed on the Coder server

import matplotlib.pyplot as plt
import pandas as pd

from src.analysis import (
    KEYS,
    aggregate,
    at_budget,
    best_below_top,
    check_complete,
    incumbent_traces,
    instance_ranks,
    load_runs,
    normalized_regret,
    to_grid,
)
from src.plotting import STYLES, plot_curve, plot_panels, plot_per_instance

SUMMARY_FRACS = (0.10, 0.25, 0.50, 1.00)
PER_SEED_FRACS = (0.25, 1.00)
RANK_START = 0.10   # mirroring YAHPO Fig. 3a: early ranks are dominated by random init


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="strata-analyze", description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", type=Path, help="experiment folder(s) under results/")
    return parser.parse_args(argv)


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def summarize(regret: pd.DataFrame, ranks: pd.DataFrame) -> pd.DataFrame:
    """Mean, SE and n of regret and rank at the summary budget points."""
    parts = []
    for metric, table in (("regret", regret), ("rank", ranks)):
        for frac in SUMMARY_FRACS:
            part = at_budget(table, frac).assign(metric=metric, target=frac)
            parts.append(part[["metric", "target", "frac", "optimizer", "mean", "se", "n"]])
    return pd.concat(parts, ignore_index=True)


def per_seed(grid: pd.DataFrame) -> pd.DataFrame:
    """Each run's incumbent (raw metric value) at the per-seed budget points."""
    parts = [at_budget(grid, frac).assign(target=frac) for frac in PER_SEED_FRACS]
    return pd.concat(parts, ignore_index=True)[[*KEYS, "target", "frac", "incumbent_raw", "regret"]]


def analyze(run_dir: Path) -> Path:
    df = load_runs(run_dir)
    check_complete(df)
    grid = to_grid(normalized_regret(incumbent_traces(df)))

    n_inst = grid[["scenario", "instance"]].drop_duplicates().shape[0]
    regret_seed = aggregate(grid, "regret", over="seed")
    if n_inst > 1:
        regret, band = aggregate(grid, "regret"), "±1 SE over instances"
    else:
        regret, band = regret_seed, "±1 SE over seeds"
    ranks = aggregate(instance_ranks(grid), "rank")
    n_opt = ranks["optimizer"].nunique()

    out = run_dir / "figures"
    out.mkdir(exist_ok=True)
    save(plot_panels(regret, f"Mean normalized regret\n(lower is better;\n{band})"), out / "regret")
    save(plot_panels(ranks, "Mean rank (lower is better)", start=RANK_START, ylim=(1, n_opt)),
         out / "rank")
    save(plot_curve(ranks, "Mean rank (lower is better)", start=RANK_START, ylim=(1, n_opt),
                    bands=False, figsize=(5.0, 3.2)), out / "rank_all")
    save(plot_per_instance(regret_seed, "Normalized regret"), out / "regret_per_instance")

    summarize(regret, ranks).to_csv(out / "summary.csv", index=False, float_format="%.4f")
    per_seed(grid).to_csv(out / "per_seed.csv", index=False, float_format="%.4f")
    report = best_below_top(df)
    report.to_csv(out / "incumbent_fidelity.csv", index=False, float_format="%.4f")

    flagged = report.groupby("optimizer")["below_top"].sum()
    flagged = flagged[flagged > 0]
    print(f"{run_dir}: {len(report)} runs; best below top fidelity in "
          f"{int(flagged.sum())} ({ {k: int(v) for k, v in flagged.items()} or 'none'}).")
    unknown = sorted(set(grid["optimizer"]) - set(STYLES))
    if unknown:
        print(f"{run_dir}: no fixed style for {unknown}; fallback colours used.")
    return out


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    for run_dir in args.run_dirs:
        try:
            out = analyze(run_dir)
        except (FileNotFoundError, ValueError) as err:
            print(f"strata-analyze: {run_dir}: {err}", file=sys.stderr)
            sys.exit(1)
        print(f"{run_dir}: figures written to {out}")


if __name__ == "__main__":
    main()