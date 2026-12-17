"""Turn finished STRATA experiments into figures, tables and statistical tests.

Usage
-----
    uv run python analyze.py results/final_so results/final_mo
    uv run python analyze.py results/final_so --incumbent top

Each folder is analyzed on its own. The number of objectives is read from
the first result file and decides the analysis. Output goes to
``<run_dir>/figures/``, or to ``figures_top/`` with ``--incumbent top``
(only top-fidelity evaluations count for the incumbent, a sensitivity check
for single-objective runs). PNG copies are written next to each PDF.

Single-objective outputs:

- ``regret.pdf``: mean normalized regret, panels full / multi-fidelity.
- ``rank.pdf``: mean rank, same panels, from 10 % of the budget.
- ``rank_all.pdf``: all methods in one panel, no bands (overview).
- ``regret_per_instance.pdf``: one panel per instance, ±1 SE over seeds.
- ``regret_per_instance_p1.pdf``, ``_p2``, ...: the same panels in a 4-column
  grid over pages that fit the report (12 instances or fewer per page).
- ``summary.csv``: mean, SE and n of regret and rank at 10, 25, 50 and 100 %.
- ``per_seed.csv``: each run's incumbent and regret at 25 % and 100 %.
- ``incumbent_fidelity.csv``: per run, whether its best value came from a
  lower fidelity.

Two-objective outputs:

- ``hvi.pdf``: mean normalized hypervolume indicator (log axis).
- ``rank.pdf``: mean rank on HVI, from 10 % of the budget.
- ``hvi_per_instance.pdf``: one panel per instance, ±1 SE over seeds.
- ``hvi_per_instance_p1.pdf``, ``_p2``, ...: report pages, as above.
- ``fronts_<instance>_seed<seed>.pdf``: final fronts of each method on one
  instance (if that instance is present).
- ``summary.csv`` and ``per_seed.csv``: as above, for HVI.

Both, written when there is more than one instance:

- ``friedman.csv``: Friedman chi2, p, Nemenyi CD, mean ranks and groups at
  25 % and 100 %.
- ``cd_025.pdf``, ``cd_100.pdf``: critical difference diagrams (as YAHPO).
- ``wilcoxon_025.csv``, ``wilcoxon_100.csv``: pairwise Wilcoxon-Holm tests.
- ``ranks_025.csv``, ``ranks_100.csv`` and ``heatmap_025.pdf``,
  ``heatmap_100.pdf``: per-instance ranks.

Bands are ±1 SE over instances. With a single instance (pilot runs) they
fall back to ±1 SE over seeds, and the y-label says so.
"""

import argparse
import json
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
    budget_table,
    cd_groups,
    check_complete,
    friedman_test,
    incumbent_traces,
    instance_ranks,
    load_runs,
    nemenyi_cd,
    normalized_regret,
    rank_matrix,
    to_grid,
    wilcoxon_holm,
)
from src.mo_analysis import hvi_traces, load_mo_runs
from src.plotting import (
    STYLES,
    plot_cd,
    plot_curve,
    plot_fronts,
    plot_panels,
    plot_per_instance,
    plot_per_instance_pages,
    plot_rank_heatmap,
)

SUMMARY_FRACS = (0.10, 0.25, 0.50, 1.00)
"""Budget fractions reported in ``summary.csv``."""

PER_SEED_FRACS = (0.25, 1.00)
"""Budget fractions reported per run in ``per_seed.csv``."""

RANK_START = 0.10
"""Rank curves start at 10 % of the budget, as YAHPO's Fig. 3a. Earlier ranks
mostly reflect random initial designs."""

CD_TARGETS: tuple[float, ...] = (0.25, 1.0)
"""Budget fractions for the Friedman, Nemenyi and Wilcoxon tests (as YAHPO)."""

FRONT_INSTANCE = "126029"
"""Instance of the front figure: the single-objective pilot instance, on which the methods differ clearly."""

FRONT_SEED = 0
"""Seed of the front figure."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line of ``analyze.py``.

    Parameters
    ----------
    argv : list of str, optional
        Arguments to parse. None reads ``sys.argv`` (tests pass a list).

    Returns
    -------
    argparse.Namespace
        ``run_dirs`` (list of Path), the experiment folders to analyze, and
        ``incumbent`` ("all" or "top"), which evaluations count for the
        incumbent in single-objective runs.
    """
    parser = argparse.ArgumentParser(prog="strata-analyze", description=__doc__.splitlines()[0])
    parser.add_argument(
        "run_dirs", nargs="+", type=Path, help="experiment folder(s) under results/"
    )
    parser.add_argument(
        "--incumbent",
        choices=("all", "top"),
        default="all",
        help="evaluations that count for the incumbent: all fidelities "
        "(YAHPO, default) or only the top fidelity (sensitivity check)",
    )
    return parser.parse_args(argv)


def save(fig: plt.Figure, path: Path) -> None:
    """Save a figure as PDF and PNG, then close it.

    The PDF is for the report (vector graphics). The PNG at 200 dpi is for
    quick viewing on the server. Closing the figure frees its memory, which
    matters when many figures are made in one run.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure to save.
    path : Path
        Target without suffix. Writes ``<path>.pdf`` and ``<path>.png``.
    """
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


def save_pages(figs: list[plt.Figure], path: Path) -> None:
    """Save the pages of a multi-page figure as ``<path>_p1``, ``<path>_p2``, ...

    Parameters
    ----------
    figs : list of matplotlib.figure.Figure
        The pages, in order. Each is saved with ``save`` and closed.
    path : Path
        Target without suffix and page number.
    """
    for page, fig in enumerate(figs, start=1):
        save(fig, path.with_name(f"{path.name}_p{page}"))


def summarize(values: pd.DataFrame, ranks: pd.DataFrame, value: str = "regret") -> pd.DataFrame:
    """Mean, SE and n of the performance measure and the rank at the summary budget points.

    Each budget point in ``SUMMARY_FRACS`` uses the last grid point at or
    below it (e.g. 31/126 = 0.246 for 25 %). The result is ``summary.csv``.

    Parameters
    ----------
    values : pd.DataFrame
        Output of ``aggregate`` for the performance measure (regret or HVI).
    ranks : pd.DataFrame
        Output of ``aggregate`` for the mean rank.
    value : str, default "regret"
        Name of the performance measure, written to the ``metric`` column
        ("regret" or "hvi").

    Returns
    -------
    pd.DataFrame
        Columns metric, target (requested fraction), frac (grid point used),
        optimizer, mean, se and n. One row per metric, budget point and
        optimizer.
    """
    parts = []
    for metric, table in ((value, values), ("rank", ranks)):
        for frac in SUMMARY_FRACS:
            part = at_budget(table, frac).assign(metric=metric, target=frac)
            parts.append(part[["metric", "target", "frac", "optimizer", "mean", "se", "n"]])
    return pd.concat(parts, ignore_index=True)


def per_seed(
    grid: pd.DataFrame, cols: tuple[str, ...] = ("incumbent_raw", "regret")
) -> pd.DataFrame:
    """Each run's values at the per-seed budget points.

    Lets single runs be inspected, e.g. a seed that gets stuck. The result
    is ``per_seed.csv``.

    Parameters
    ----------
    grid : pd.DataFrame
        Output of ``to_grid``.
    cols : tuple of str, default ("incumbent_raw", "regret")
        Columns to report. Single-objective runs use the incumbent in the
        metric's own units and the regret. Multi-objective runs use
        ("hv", "hvi").

    Returns
    -------
    pd.DataFrame
        Run keys, target (requested fraction), frac (grid point used) and
        ``cols``. One row per run and budget point in ``PER_SEED_FRACS``.
    """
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

    Follows YAHPO's analysis (scmamp 0.3.2). The input is the seed mean per
    instance and optimizer, ranked with average ranks for ties. The Friedman
    test has no tie correction. Pairwise Wilcoxon signed-rank tests with Holm
    correction on the same table are added as a more powerful check.

    Writes per target ``cd_<pct>.pdf``/``.png`` and ``wilcoxon_<pct>.csv``
    (e.g. ``cd_025``, ``wilcoxon_100``) to ``out``.

    Parameters
    ----------
    regret_grid : pd.DataFrame
        Output of ``to_grid`` with the ``value`` column.
    out : Path
        Output folder.
    value : str, default "regret"
        Column holding the per-run performance measure on the budget grid
        (lower is better): "regret" (single-objective) or "hvi"
        (multi-objective).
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

        rows.append(
            {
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
            }
        )
    return pd.DataFrame(rows)


def rank_heatmaps(
    regret_grid: pd.DataFrame,
    out: Path,
    targets: tuple[float, ...] = CD_TARGETS,
    value: str = "regret",
    value_label: str = "regret",
) -> None:
    """Per-instance rank tables and heatmaps at each budget point.

    Rows are sorted by Random's final value of ``value`` (the hardest
    instances first). Columns follow the final mean ranks. Both orders are
    the same at every budget point, so the heatmaps can be compared cell by
    cell.

    Parameters
    ----------
    regret_grid : pd.DataFrame
        Output of ``to_grid`` with the ``value`` column.
    out : Path
        Output folder. Writes ``ranks_<pct>.csv`` and ``heatmap_<pct>``.
    targets : tuple of float, default (0.25, 1.0)
        Budget fractions.
    value : str, default "regret"
        Column to rank: "regret" or "hvi".
    value_label : str, default "regret"
        Name of ``value`` in the row label, e.g. "HVI".
    """
    final = budget_table(regret_grid, 1.0, value=value)
    difficulty = final["rnd"] if "rnd" in final.columns else final.mean(axis=1)
    columns = list(rank_matrix(final).mean(axis=0).sort_values().index)
    for target in targets:
        tag = f"{round(target * 100):03d}"
        ranks = rank_matrix(budget_table(regret_grid, target, value=value))
        ranks.to_csv(out / f"ranks_{tag}.csv", float_format="%.4g")
        save(
            plot_rank_heatmap(
                ranks, difficulty, columns=columns, difficulty_label=f"Random's final {value_label}"
            ),
            out / f"heatmap_{tag}",
        )


def analyze(run_dir: Path, incumbent: str = "all") -> Path:
    """Single-objective experiment: regret and rank curves, tables, tests and heatmaps.

    Parameters
    ----------
    run_dir : Path
        Experiment folder with single-objective result files.
    incumbent : {"all", "top"}, default "all"
        Which evaluations count for the incumbent (see ``incumbent_traces``).
        "top" writes to ``figures_top/``.

    Returns
    -------
    Path
        The figures folder.

    Raises
    ------
    FileNotFoundError, ValueError
        From loading and the completeness checks.
    """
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
    save(
        plot_panels(ranks, "Mean rank (lower is better)", start=RANK_START, ylim=(1, n_opt)),
        out / "rank",
    )
    save(
        plot_curve(
            ranks,
            "Mean rank (lower is better)",
            start=RANK_START,
            ylim=(1, n_opt),
            bands=False,
            figsize=(5.0, 3.2),
        ),
        out / "rank_all",
    )
    save(plot_per_instance(regret_seed, "Normalized regret"), out / "regret_per_instance")
    save_pages(
        plot_per_instance_pages(regret_seed, "Normalized regret"), out / "regret_per_instance"
    )

    summarize(regret, ranks).to_csv(out / "summary.csv", index=False, float_format="%.4f")
    per_seed(grid).to_csv(out / "per_seed.csv", index=False, float_format="%.4f")
    if n_inst > 1:
        critical_differences(grid, out).to_csv(
            out / "friedman.csv", index=False, float_format="%.4g"
        )
        rank_heatmaps(grid, out)

    report = best_below_top(df)
    report.to_csv(out / "incumbent_fidelity.csv", index=False, float_format="%.4f")

    flagged = report.groupby("optimizer")["below_top"].sum()
    flagged = flagged[flagged > 0]
    print(
        f"{run_dir}: {len(report)} runs; best below top fidelity in "
        f"{int(flagged.sum())} ({ {k: int(v) for k, v in flagged.items()} or 'none' })."
    )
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
    save(
        plot_curve(hvi, f"Mean normalized HVI\n(lower is better;\n{band})", yscale="log"),
        out / "hvi",
    )
    save(
        plot_curve(ranks, "Mean rank (lower is better)", start=RANK_START, ylim=(1, n_opt)),
        out / "rank",
    )
    save(plot_per_instance(hvi_seed, "Normalized HVI", yscale="log"), out / "hvi_per_instance")
    save_pages(
        plot_per_instance_pages(hvi_seed, "Normalized HVI", yscale="log"),
        out / "hvi_per_instance",
    )
    if FRONT_INSTANCE in set(df["instance"]):
        save(
            plot_fronts(df, names, FRONT_INSTANCE, FRONT_SEED),
            out / f"fronts_{FRONT_INSTANCE}_seed{FRONT_SEED}",
        )

    summarize(hvi, ranks, value="hvi").to_csv(out / "summary.csv", index=False, float_format="%.4g")
    per_seed(grid, cols=("hv", "hvi")).to_csv(
        out / "per_seed.csv", index=False, float_format="%.4g"
    )
    if n_inst > 1:
        critical_differences(grid, out, value="hvi").to_csv(
            out / "friedman.csv", index=False, float_format="%.4g"
        )
        rank_heatmaps(grid, out, value="hvi", value_label="HVI")

    n_runs = df[KEYS].drop_duplicates().shape[0]
    print(
        f"{run_dir}: {n_runs} runs on {n_inst} instance(s); objectives {names} "
        f"(minimized as f1, f2; maximized ones negated)."
    )
    return out


def count_objectives(run_dir: Path) -> int:
    """Number of objectives in an experiment, read from the first result file's meta.

    Mixed folders are not checked here. The loaders raise if a file has
    another number of objectives.

    Parameters
    ----------
    run_dir : Path
        Experiment folder.

    Returns
    -------
    int
        Length of ``meta["metrics"]``.

    Raises
    ------
    FileNotFoundError
        If the folder has no result files.
    """
    first = next(iter(sorted(run_dir.rglob("seed_*.json"))), None)
    if first is None:
        raise FileNotFoundError(f"No result files under {run_dir!r}")
    return len(json.loads(first.read_text(encoding="utf-8"))["meta"]["metrics"])


def main(argv: list[str] | None = None) -> None:
    """Analyze each experiment folder given on the command line.

    The number of objectives in a folder decides the analysis: one runs
    ``analyze``, two run ``analyze_mo``. ``--incumbent top`` is accepted for
    single-objective folders only. Folders are analyzed in the given order.

    Parameters
    ----------
    argv : list of str, optional
        Arguments to parse. None reads ``sys.argv`` (tests pass a list).

    Raises
    ------
    SystemExit
        With code 1 on the first folder that fails (missing result files,
        an incomplete experiment, an unsupported number of objectives, or
        ``--incumbent top`` on a two-objective folder). The error is printed
        to stderr. Folders before it are already written.
    """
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