"""Turn finished STRATA experiments into figures and summary tables.

Usage
-----
    uv run python analyze.py results/lcbench_ff [results/other ...] --incumbent [OPTIONAL]
With --incumbent top, only top-fidelity evaluations count for the incumbent (sensitivity check); output goes to <run_dir>/figures_top/

For each run directory: load → check completeness → incumbents → regret →
common budget grid (k / B) → ranks → aggregate → write ``<run_dir>/figures/``:

- ``regret.pdf``               mean normalized regret, panels full / multi-fidelity
- ``rank.pdf``                 mean rank, panels full / multi-fidelity (from 10 %)
- ``rank_all.pdf``             all methods in one panel, no bands (overview)
- ``regret_per_instance.pdf``  one panel per instance, ±1 SE over seeds
- ``summary.csv``              mean, SE, n of regret and rank at 10 / 25 / 50 / 100 %
- ``per_seed.csv``             each run's incumbent value at 25 % and 100 %
- ``incumbent_fidelity.csv``   per run: is the best value below the top fidelity?
- ``cd_025.pdf``, ``cd_100.pdf``  critical difference diagrams (Friedman + Nemenyi, as YAHPO), written when number of instances > 1
- ``friedman.csv``             Friedman chi2, p, Nemenyi CD, mean ranks and groups per budget point, written when number of instances > 1

Bands are ±1 SE over instances; with a single instance (pilot runs) they
fall back to ±1 SE over seeds, and the figure says so in its y-label.
PNG copies are written next to each PDF for quick viewing.
"""

import argparse
import sys
from pathlib import Path
import json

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
    cd_groups,
    budget_table,
    friedman_test,
    nemenyi_cd,
    rank_matrix,
    wilcoxon_holm
)
from src.mo_analysis import hvi_traces, load_mo_runs
from src.plotting import STYLES, plot_curve, plot_panels, plot_per_instance, plot_cd, plot_rank_heatmap, plot_fronts

SUMMARY_FRACS = (0.10, 0.25, 0.50, 1.00)
PER_SEED_FRACS = (0.25, 1.00)
RANK_START = 0.10   # mirroring YAHPO Fig. 3a: early ranks are dominated by random init
CD_TARGETS: tuple[float, ...] = (0.25, 1.0)
FRONT_INSTANCE = "126029"   # median difficulty (Random's final HVI ≈ median); SO pilot instance
FRONT_SEED = 0

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="strata-analyze", description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", type=Path, help="experiment folder(s) under results/")
    parser.add_argument("--incumbent", choices=("all", "top"), default="all",
                        help="evaluations that count for the incumbent: all fidelities "
                             "(YAHPO, default) or only the top fidelity (sensitivity check)")
    return parser.parse_args(argv)


def save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def summarize(values: pd.DataFrame, ranks: pd.DataFrame, value: str = "regret") -> pd.DataFrame:
    """Mean, SE and n of ``value`` and rank at the summary budget points."""
    parts = []
    for metric, table in ((value, values), ("rank", ranks)):
        for frac in SUMMARY_FRACS:
            part = at_budget(table, frac).assign(metric=metric, target=frac)
            parts.append(part[["metric", "target", "frac", "optimizer", "mean", "se", "n"]])
    return pd.concat(parts, ignore_index=True)


def per_seed(grid: pd.DataFrame, cols: tuple[str, ...] = ("incumbent_raw", "regret")) -> pd.DataFrame:
    """Each run's ``cols`` at the per-seed budget points."""
    parts = [at_budget(grid, frac).assign(target=frac) for frac in PER_SEED_FRACS]
    return pd.concat(parts, ignore_index=True)[[*KEYS, "target", "frac", *cols]]


def critical_differences(
    regret_grid: pd.DataFrame,
    out: Path,
    value: str = "regret",
    targets: tuple[float, ...] = CD_TARGETS,
    alpha: float = 0.05,
    titles: bool = False,
) -> pd.DataFrame:
    """Friedman test, Nemenyi CD diagram and Wilcoxon-Holm tests per budget point.

    Follows YAHPO's analysis (scmamp 0.3.2): seed-mean regret per instance
    and optimizer, average ranks, Friedman chi-squared without tie correction,
    Nemenyi critical difference. Pairwise Wilcoxon signed-rank tests with
    Holm correction on the same table are added as a more powerful check.

    Writes per target ``cd_<pct>.pdf``/``.png`` and ``wilcoxon_<pct>.csv``
    (e.g. ``cd_025``, ``wilcoxon_100``) to ``out``.

    Parameters
    ----------
    regret_grid : pd.DataFrame
        Output of ``to_grid`` with a ``regret`` column.
    out : Path
        Output folder.
    value: str
        The name of the column that holds the performance measured being compared.
    targets : tuple of float, default (0.25, 1.0)
        Budget fractions; each uses the last grid point at or below it.
    alpha : float, default 0.05
        Significance level for the critical difference and Holm correction.
    titles : bool, default False
        Put "<pct> budget" above each diagram. Off by default: the caption
        states the budget, as in YAHPO's figures.

    Returns
    -------
    pd.DataFrame
        One row per target: grid fraction used, chi2, df, p, cd, n, k,
        mean ranks and the groups joined by bars.
    """
    rows = []
    for target in targets:
        table = budget_table(regret_grid, target, value=value)
        n, k = table.shape
        stat, dof, p = friedman_test(table)
        cd = nemenyi_cd(k=k, n=n, alpha=alpha)
        mean_ranks = rank_matrix(table).mean(axis=0).sort_values()
        frac = at_budget(regret_grid, target)["frac"].iloc[0]
        tag = f"{round(target * 100):03d}"

        title = f"{target:.0%} budget" if titles else None
        save(plot_cd(mean_ranks, cd, title=title), out / f"cd_{tag}")
        wilcoxon_holm(table, alpha=alpha).assign(target=target, frac=frac).to_csv(
            out / f"wilcoxon_{tag}.csv", index=False, float_format="%.4g"
        )

        rows.append({
            "target": target,
            "frac": frac,
            "chi2": stat,
            "df": dof,
            "p": p,
            "cd": cd,
            "n": n,
            "k": k,
            "mean_ranks": "; ".join(f"{m} {r:.2f}" for m, r in mean_ranks.items()),
            "groups": " | ".join(", ".join(g) for g in cd_groups(mean_ranks, cd)),
        })
    return pd.DataFrame(rows)


def rank_heatmaps(
    regret_grid: pd.DataFrame,
    out: Path,
    targets: tuple[float, ...] = CD_TARGETS,
    value: str = "regret",
    value_label: str = "regret",
) -> None:
    final = budget_table(regret_grid, 1.0, value=value)
    difficulty = final["rnd"] if "rnd" in final.columns else final.mean(axis=1)
    columns = list(rank_matrix(final).mean(axis=0).sort_values().index)
    for target in targets:
        tag = f"{round(target * 100):03d}"
        ranks = rank_matrix(budget_table(regret_grid, target, value=value))
        ranks.to_csv(out / f"ranks_{tag}.csv", float_format="%.4g")
        save(plot_rank_heatmap(ranks, difficulty, columns=columns,
                               difficulty_label=f"Random's final {value_label}"),
             out / f"heatmap_{tag}")


def analyze(run_dir: Path, incumbent: str = "all") -> Path:
    df = load_runs(run_dir)
    check_complete(df)
    grid = to_grid(normalized_regret(incumbent_traces(df, fidelity=incumbent)))

    n_inst = grid[["scenario", "instance"]].drop_duplicates().shape[0]
    regret_seed = aggregate(grid, "regret", over="seed")
    if n_inst > 1:
        regret, band = aggregate(grid, "regret"), "±1 SE over instances"
    else:
        regret, band = regret_seed, "±1 SE over seeds"
    ranks = aggregate(instance_ranks(grid), "rank")
    n_opt = ranks["optimizer"].nunique()

    out = run_dir / ("figures" if incumbent == "all" else f"figures_{incumbent}")
    out.mkdir(exist_ok=True)
    save(plot_panels(regret, f"Mean normalized regret\n(lower is better;\n{band})"), out / "regret")
    save(plot_panels(ranks, "Mean rank (lower is better)", start=RANK_START, ylim=(1, n_opt)),
         out / "rank")
    save(plot_curve(ranks, "Mean rank (lower is better)", start=RANK_START, ylim=(1, n_opt),
                    bands=False, figsize=(5.0, 3.2)), out / "rank_all")
    save(plot_per_instance(regret_seed, "Normalized regret"), out / "regret_per_instance")

    summarize(regret, ranks).to_csv(out / "summary.csv", index=False, float_format="%.4f")
    per_seed(grid).to_csv(out / "per_seed.csv", index=False, float_format="%.4f")
    if n_inst > 1:
        critical_differences(grid, out).to_csv(out / "friedman.csv", index=False,
                                               float_format="%.4g")
        rank_heatmaps(grid, out)
    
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


def analyze_mo(run_dir: Path) -> Path:
    """Two-objective experiment: HVI curves, ranks, tests and heatmaps (YAHPO's analyze_mo.R).

    Parameters
    ----------
    run_dir : Path
        Experiment folder with two-objective result files.

    Returns
    -------
    Path
        The figures folder.
    """
    df, names = load_mo_runs(run_dir)
    check_complete(df)
    grid = to_grid(hvi_traces(df))

    n_inst = grid[["scenario", "instance"]].drop_duplicates().shape[0]
    hvi_seed = aggregate(grid, "hvi", over="seed")
    if n_inst > 1:
        hvi, band = aggregate(grid, "hvi"), "±1 SE over instances"
    else:
        hvi, band = hvi_seed, "±1 SE over seeds"
    ranks = aggregate(instance_ranks(grid, value="hvi"), "rank")
    n_opt = ranks["optimizer"].nunique()

    out = run_dir / "figures"
    out.mkdir(exist_ok=True)
    save(plot_curve(hvi, f"Mean normalized HVI\n(lower is better;\n{band})", yscale="log"),
         out / "hvi")
    save(plot_curve(ranks, "Mean rank (lower is better)", start=RANK_START, ylim=(1, n_opt)),
         out / "rank")
    save(plot_per_instance(hvi_seed, "Normalized HVI", yscale="log"), out / "hvi_per_instance")
    if FRONT_INSTANCE in set(df["instance"]):
        save(plot_fronts(df, names, FRONT_INSTANCE, FRONT_SEED),
            out / f"fronts_{FRONT_INSTANCE}_seed{FRONT_SEED}")

    summarize(hvi, ranks, value="hvi").to_csv(out / "summary.csv", index=False, float_format="%.4g")
    per_seed(grid, cols=("hv", "hvi")).to_csv(out / "per_seed.csv", index=False, float_format="%.4g")
    if n_inst > 1:
        critical_differences(grid, out, value="hvi").to_csv(out / "friedman.csv", index=False,
                                                            float_format="%.4g")
        rank_heatmaps(grid, out, value="hvi", value_label="HVI")

    n_runs = df[KEYS].drop_duplicates().shape[0]
    print(f"{run_dir}: {n_runs} runs on {n_inst} instance(s); objectives {names} "
          f"(minimized as f1, f2; maximized ones negated).")
    return out


def count_objectives(run_dir: Path) -> int:
    """Number of objectives in the experiment (from the first result file's meta)."""
    first = next(iter(sorted(run_dir.rglob("seed_*.json"))), None)
    if first is None:
        raise FileNotFoundError(f"No result files under {run_dir!r}")
    return len(json.loads(first.read_text(encoding="utf-8"))["meta"]["metrics"])


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    for run_dir in args.run_dirs:
        try:
            n_obj = count_objectives(run_dir)
            if n_obj == 1:
                out = analyze(run_dir, incumbent=args.incumbent)
            elif n_obj == 2:
                if args.incumbent != "all":
                    raise ValueError("--incumbent applies to single-objective runs only.")
                out = analyze_mo(run_dir)
            else:
                raise ValueError(f"{n_obj} objectives: only 1 or 2 are supported.")
        except (FileNotFoundError, ValueError) as err:
            print(f"strata-analyze: {run_dir}: {err}", file=sys.stderr)
            sys.exit(1)
        print(f"{run_dir}: figures written to {out}")


if __name__ == "__main__":
    main()