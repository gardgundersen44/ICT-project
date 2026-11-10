"""Turn finished STRATA experiments into figures and a summary table.

Usage
-----
    uv run python analyze.py results/lcbench_ff [results/other ...]

For each run directory: load → check completeness → incumbents → regret
and ranks → aggregate → write ``<run_dir>/figures/``:

- ``regret.pdf``               mean normalized regret, ±1 SE over instances
- ``rank.pdf``                 mean rank, ±1 SE over instances (from 10 %)
- ``regret_per_instance.pdf``  one panel per instance, ±1 SE over seeds
- ``summary.csv``              mean, SE, n at 10 / 25 / 50 / 100 % of budget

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
    aggregate,
    at_budget,
    check_complete,
    incumbent_traces,
    instance_ranks,
    load_runs,
    normalized_regret,
)
from src.plotting import plot_curve, plot_per_instance  

SUMMARY_FRACS = (0.10, 0.25, 0.50, 1.00)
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


def analyze(run_dir: Path) -> Path:
    df = load_runs(run_dir)
    check_complete(df)
    traces = incumbent_traces(df)
    regret_runs = normalized_regret(traces)

    regret = aggregate(regret_runs, "regret")
    regret_seed = aggregate(regret_runs, "regret", over="seed")
    ranks = aggregate(instance_ranks(traces), "rank")
    n_opt = ranks["optimizer"].nunique()

    out = run_dir / "figures"
    out.mkdir(exist_ok=True)
    save(plot_curve(regret, "Mean normalized regret\n(lower is better)"), out / "regret")
    save(plot_curve(ranks, "Mean rank (lower is better)", start=RANK_START,
                    ylim=(1, n_opt)), out / "rank")
    save(plot_per_instance(regret_seed, "Normalized regret"), out / "regret_per_instance")
    summarize(regret, ranks).to_csv(out / "summary.csv", index=False, float_format="%.4f")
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