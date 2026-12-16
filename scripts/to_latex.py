"""Turn the analysis CSVs into LaTeX tables for the report.

The script reads the CSV files written by ``analyze.py`` and
``scripts/appendix_tables.py``. It writes one ``.tex`` file per table. Each
file holds only a booktabs ``tabular``, so the ``table`` environment with
its caption and label stays in the report. The tables need the
``booktabs`` package and nothing else.

Tables written to ``--out``:

* ``friedman.tex``: Friedman statistic, p-value and Nemenyi critical
  difference at 25 % and 100 % of the budget, for both studies.
* ``summary_so_regret.tex``, ``summary_so_rank.tex``,
  ``summary_mo_hvi.tex``, ``summary_mo_rank.tex``: mean ± SE over
  instances at 10, 25, 50 and 100 % of the budget. The best mean in each
  column is bold.
* ``wilcoxon_so.tex``, ``wilcoxon_mo.tex``: pairwise Wilcoxon signed-rank
  tests with Holm correction at 25 % and 100 % side by side.
* ``wilcoxon_so_key.tex``, ``wilcoxon_mo_key.tex``: the same tests for the
  pairs in ``SO_KEY_PAIRS`` and ``MO_KEY_PAIRS`` only, each pair oriented
  as listed there. The Holm-adjusted p-values come from the full family of
  pairs, so they equal those in the full tables.
* ``incumbent_sensitivity.tex``: mean rank and mean regret with the
  incumbent taken over all fidelities and over the top fidelity only.
* ``settings_so.tex``, ``settings_mo.tex``: optimizer settings.
* ``wall_times_so.tex``, ``wall_times_mo.tex``: wall time per run and
  summed wall-clock hours per optimizer.
* ``compute_totals.tex``: runs, summed wall-clock hours and estimated
  elapsed hours per study, with a total row. Read from the result files.

Usage::

    uv run python -m scripts.to_latex
    uv run python -m scripts.to_latex --out results/tables
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from scripts.compute_totals import study_totals
from src.plotting import STYLES

SO_ORDER: list[str] = [
    "rnd",
    "optuna-FF",
    "smac-FF",
    "hyperband",
    "smac-HB",
    "bohb",
    "dehb",
    "optuna-TPE",
]
"""Single-objective optimizers in table order (full fidelity first)."""

MO_ORDER: list[str] = [
    "rnd",
    "rnd-x4",
    "smac-ParEGO",
    "optuna-NSGA2",
    "optuna-MOTPE",
]
"""Multi-objective optimizers in table order."""

SO_KEY_PAIRS: list[list[tuple[str, str]]] = [
    [
        ("hyperband", "rnd"),
        ("smac-HB", "smac-FF"),
        ("bohb", "optuna-FF"),
        ("optuna-TPE", "optuna-FF"),
        ("dehb", "rnd"),
    ],
    [
        ("optuna-FF", "rnd"),
        ("smac-FF", "rnd"),
    ],
]
"""Single-objective pairs for the main text, in groups separated by a rule.

First, each multi-fidelity optimizer against the full-fidelity optimizer
with the same proposal mechanism (DEHB has none, so random search). Then
the model-based full-fidelity optimizers against random search.
"""

MO_KEY_PAIRS: list[list[tuple[str, str]]] = [
    [
        ("smac-ParEGO", "rnd"),
        ("optuna-NSGA2", "rnd"),
        ("optuna-MOTPE", "rnd"),
    ],
    [
        ("smac-ParEGO", "rnd-x4"),
        ("optuna-NSGA2", "rnd-x4"),
        ("optuna-MOTPE", "rnd-x4"),
    ],
    [
        ("smac-ParEGO", "optuna-NSGA2"),
        ("smac-ParEGO", "optuna-MOTPE"),
        ("optuna-NSGA2", "optuna-MOTPE"),
    ],
    [
        ("rnd-x4", "rnd"),
    ],
]
"""All ten multi-objective pairs, oriented and grouped for the main text."""

SUMMARY_TARGETS: list[float] = [0.1, 0.25, 0.5, 1.0]
"""Budget fractions shown in the mean ± SE tables."""

TEST_TARGETS: list[float] = [0.25, 1.0]
"""Budget fractions at which the statistical tests were run."""

_LATEX_SPECIAL: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    "×": r"$\times$",
}


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def latex_escape(text: str) -> str:
    """Escape characters that have a special meaning in LaTeX.

    Parameters
    ----------
    text : str
        Plain text.

    Returns
    -------
    str
        Text that compiles as literal text in LaTeX.
    """
    return "".join(_LATEX_SPECIAL.get(c, c) for c in text)


def label(optimizer: str) -> str:
    """Return the display name of an optimizer, escaped for LaTeX.

    Parameters
    ----------
    optimizer : str
        Registry name, such as ``"smac-HB"``.

    Returns
    -------
    str
        The label used in the figure legends. Unknown names are returned
        as they are.
    """
    style = STYLES.get(optimizer)
    return latex_escape(style.label if style is not None else optimizer)


def fmt_num(x: float, sig: int = 3) -> str:
    """Format a number in math mode with a given number of significant digits.

    Numbers below 1e-3 in absolute value are written as
    :math:`m \\times 10^{e}`. Math mode gives a proper minus sign.

    Parameters
    ----------
    x : float
        The number.
    sig : int, default 3
        Significant digits.

    Returns
    -------
    str
        LaTeX math, including the dollar signs.
    """
    if x == 0:
        return "$0$"
    if abs(x) < 1e-3:
        mantissa, exponent = f"{x:.{sig - 1}e}".split("e")
        return rf"${mantissa} \times 10^{{{int(exponent)}}}$"
    return f"${x:.{sig}g}$"


def fmt_p(p: float) -> str:
    """Format a p-value.

    Parameters
    ----------
    p : float
        The p-value.

    Returns
    -------
    str
        Two significant digits below 1e-3 and three otherwise, in math mode.
    """
    return fmt_num(p, sig=2) if p < 1e-3 else fmt_num(p, sig=3)


def se_decimals(se: float, max_decimals: int = 6) -> int:
    """Return the number of decimals that shows two significant digits of the SE.

    Parameters
    ----------
    se : float
        Standard error.
    max_decimals : int, default 6
        Upper limit on the number of decimals.

    Returns
    -------
    int
        Number of decimals. A zero or non-finite SE gives 2.
    """
    if se <= 0 or not math.isfinite(se):
        return 2
    return min(max_decimals, max(0, 1 - math.floor(math.log10(se))))


def fmt_mean_se(mean: float, se: float, decimals: int, bold: bool) -> str:
    """Format a mean ± SE cell.

    Parameters
    ----------
    mean, se : float
        Mean and standard error.
    decimals : int
        Decimals for both numbers.
    bold : bool
        Whether to print the cell in bold.

    Returns
    -------
    str
        LaTeX math, including the dollar signs.
    """
    body = rf"{mean:.{decimals}f} \pm {se:.{decimals}f}"
    return rf"$\mathbf{{{body}}}$" if bold else f"${body}$"


def pct(target: float) -> str:
    """Return a budget fraction as a LaTeX percentage, for example ``25\\,\\%``."""
    return rf"{round(100 * target)}\,\%"


def ordered(optimizers: list[str], order: list[str]) -> list[str]:
    """Sort optimizers by a reference order. Unknown names go last.

    Parameters
    ----------
    optimizers : list of str
        Names present in the data.
    order : list of str
        Reference order.

    Returns
    -------
    list of str
        The names in ``optimizers``, sorted.
    """
    rank = {name: i for i, name in enumerate(order)}
    return sorted(optimizers, key=lambda n: (rank.get(n, len(order)), n))


def tabular(colspec: str, header: list[str], body: list[str]) -> str:
    """Wrap header and body lines in a booktabs ``tabular``.

    Parameters
    ----------
    colspec : str
        Column specification, such as ``"lrr"``.
    header : list of str
        Header lines, each ending in ``\\\\`` or a rule.
    body : list of str
        Body lines. A line ``"\\midrule"`` is passed through.

    Returns
    -------
    str
        The complete ``tabular``, ending in a newline.
    """
    lines = [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", *header, r"\midrule"]
    lines += [*body, r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def row(cells: list[str]) -> str:
    """Join table cells into one LaTeX row."""
    return " & ".join(cells) + r" \\"


def at_target(df: pd.DataFrame, target: float) -> pd.DataFrame:
    """Select the rows of a CSV whose ``target`` column equals a budget fraction.

    The CSVs write the target with different precision (``0.1`` or
    ``0.1000``), so the comparison is numerical.
    """
    return df[(df["target"].astype(float) - target).abs() < 1e-9]


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def friedman_table(so_dir: Path, mo_dir: Path) -> str:
    """Friedman test and Nemenyi critical difference for both studies.

    Parameters
    ----------
    so_dir, mo_dir : Path
        Analysis output folders holding ``friedman.csv``.

    Returns
    -------
    str
        The ``tabular``. One row per study and budget level.
    """
    header = [
        row(
            [
                "Study",
                "Budget",
                r"$\chi^2_F$",
                "df",
                "$p$",
                "$N$",
                "$k$",
                "CD",
            ]
        )
    ]
    body: list[str] = []
    for study, folder in [("Single-objective", so_dir), ("Multi-objective", mo_dir)]:
        if body:
            body.append(r"\midrule")
        df = pd.read_csv(folder / "friedman.csv")
        for i, target in enumerate(TEST_TARGETS):
            r = at_target(df, target).iloc[0]
            body.append(
                row(
                    [
                        study if i == 0 else "",
                        pct(target),
                        f"${r['chi2']:.1f}$",
                        f"${int(r['df'])}$",
                        fmt_p(r["p"]),
                        f"${int(r['n'])}$",
                        f"${int(r['k'])}$",
                        f"${r['cd']:.3f}$",
                    ]
                )
            )
    return tabular("llrrrrrr", header, body)


def summary_table(folder: Path, metric: str, order: list[str]) -> str:
    """Mean ± SE over instances at the budget levels in ``SUMMARY_TARGETS``.

    Parameters
    ----------
    folder : Path
        Analysis output folder holding ``summary.csv``.
    metric : str
        Value of the ``metric`` column, such as ``"regret"`` or ``"rank"``.
    order : list of str
        Row order of the optimizers.

    Returns
    -------
    str
        The ``tabular``. The lowest mean in each column is bold, since all
        metrics are minimized. Ranks get two decimals. Other metrics get
        as many decimals as show two significant digits of the SE.
    """
    df = pd.read_csv(folder / "summary.csv")
    df = df[df["metric"] == metric]
    optimizers = ordered(df["optimizer"].unique().tolist(), order)

    columns: list[dict[str, str]] = []
    for target in SUMMARY_TARGETS:
        sub = at_target(df, target).set_index("optimizer")
        best = sub["mean"].min()
        cells: dict[str, str] = {}
        for opt in optimizers:
            mean, se = float(sub.at[opt, "mean"]), float(sub.at[opt, "se"])
            decimals = 2 if metric == "rank" else se_decimals(se)
            is_best = math.isclose(mean, best, rel_tol=0, abs_tol=1e-12)
            cells[opt] = fmt_mean_se(mean, se, decimals, is_best)
        columns.append(cells)

    header = [row(["Optimizer", *[pct(t) for t in SUMMARY_TARGETS]])]
    body = [row([label(opt), *[col[opt] for col in columns]]) for opt in optimizers]
    return tabular("l" + "c" * len(SUMMARY_TARGETS), header, body)


def wilcoxon_table(folder: Path) -> str:
    """Pairwise Wilcoxon signed-rank tests at 25 % and 100 % side by side.

    Parameters
    ----------
    folder : Path
        Analysis output folder holding ``wilcoxon_025.csv`` and
        ``wilcoxon_100.csv``.

    Returns
    -------
    str
        The ``tabular``. For each pair (A, B) and budget level it shows
        the median difference A − B over instances, the number of
        instances where A is better, and the Holm-adjusted p-value. A
        dagger marks pairs that are not significant at the 5 % level.
    """
    frames = {
        target: pd.read_csv(folder / f"wilcoxon_{round(100 * target):03d}.csv")
        for target in TEST_TARGETS
    }
    pairs = frames[TEST_TARGETS[0]][["a", "b"]].itertuples(index=False)

    group = " & ".join(rf"\multicolumn{{3}}{{c}}{{{pct(t)}}}" for t in TEST_TARGETS)
    rules = " ".join(rf"\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(TEST_TARGETS)))
    sub = " & ".join([r"$\tilde{\Delta}$", "Wins", r"$p_{\mathrm{Holm}}$"] * len(TEST_TARGETS))
    header = [rf" & & {group} \\", rules, rf"A & B & {sub} \\"]

    body: list[str] = []
    for a, b in pairs:
        cells = [label(a), label(b)]
        for target in TEST_TARGETS:
            df = frames[target]
            r = df[(df["a"] == a) & (df["b"] == b)].iloc[0]
            p = fmt_p(r["p_holm"])
            if not bool(r["significant"]):
                p = p[:-1] + r"^{\dagger}$"
            cells += [fmt_num(r["median_diff"]), f"${int(r['wins_a'])}$", p]
        body.append(row(cells))
    return tabular("ll" + "rrr" * len(TEST_TARGETS), header, body)


def oriented_pair(df: pd.DataFrame, a: str, b: str) -> tuple[float, int, pd.Series]:
    """Look up one Wilcoxon pair and orient it as (a, b).

    The analysis writes each pair once, in the column order of its table.
    If the CSV holds the pair as (b, a), the median difference changes sign
    and the wins of b are used. The p-values do not depend on the order.

    Parameters
    ----------
    df : pd.DataFrame
        One Wilcoxon CSV.
    a, b : str
        Optimizers in the desired order.

    Returns
    -------
    median_diff : float
        Median over instances of a - b (negative: a is better).
    wins : int
        Number of instances where a is better.
    row : pd.Series
        The CSV row, for the p-values.

    Raises
    ------
    KeyError
        If the pair is not in the CSV.
    ValueError
        If the pair is stored reversed and the CSV has no ``wins_b`` column
        (written by older versions of ``analyze.py``; rerun it).
    """
    same = df[(df["a"] == a) & (df["b"] == b)]
    if not same.empty:
        r = same.iloc[0]
        return float(r["median_diff"]), int(r["wins_a"]), r
    swapped = df[(df["a"] == b) & (df["b"] == a)]
    if swapped.empty:
        raise KeyError(f"Pair ({a}, {b}) not found in the Wilcoxon CSV.")
    r = swapped.iloc[0]
    if "wins_b" not in r.index:
        raise ValueError(
            f"Pair ({a}, {b}) is stored as ({b}, {a}) and the CSV has no wins_b "
            "column. Rerun analyze.py to regenerate the Wilcoxon CSVs."
        )
    return -float(r["median_diff"]), int(r["wins_b"]), r


def wilcoxon_key_table(folder: Path, groups: list[list[tuple[str, str]]]) -> str:
    """Wilcoxon tests for selected pairs, oriented as given, at 25 % and 100 %.

    Parameters
    ----------
    folder : Path
        Analysis output folder holding ``wilcoxon_025.csv`` and
        ``wilcoxon_100.csv``.
    groups : list of list of (str, str)
        Pairs (A, B) in display order. Groups are separated by a rule.

    Returns
    -------
    str
        The ``tabular``, in the same format as ``wilcoxon_table``. The
        median difference is A − B and "Wins" counts the instances where A
        is better. The Holm-adjusted p-values are those of the full family
        of pairs. A dagger marks pairs that are not significant.
    """
    frames = {
        target: pd.read_csv(folder / f"wilcoxon_{round(100 * target):03d}.csv")
        for target in TEST_TARGETS
    }
    group = " & ".join(rf"\multicolumn{{3}}{{c}}{{{pct(t)}}}" for t in TEST_TARGETS)
    rules = " ".join(rf"\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(TEST_TARGETS)))
    sub = " & ".join([r"$\tilde{\Delta}$", "Wins", r"$p_{\mathrm{Holm}}$"] * len(TEST_TARGETS))
    header = [rf" & & {group} \\", rules, rf"A & B & {sub} \\"]

    body: list[str] = []
    for pairs in groups:
        if body:
            body.append(r"\midrule")
        for a, b in pairs:
            cells = [label(a), label(b)]
            for target in TEST_TARGETS:
                median_diff, wins, r = oriented_pair(frames[target], a, b)
                p = fmt_p(r["p_holm"])
                if not bool(r["significant"]):
                    p = p[:-1] + r"^{\dagger}$"
                cells += [fmt_num(median_diff), f"${wins}$", p]
            body.append(row(cells))
    return tabular("ll" + "rrr" * len(TEST_TARGETS), header, body)


def incumbent_table(all_dir: Path, top_dir: Path, order: list[str]) -> str:
    """Compare the incumbent over all fidelities with the top-fidelity incumbent.

    Parameters
    ----------
    all_dir : Path
        Analysis output folder for the default incumbent (all fidelities).
    top_dir : Path
        Analysis output folder for ``--incumbent top``.
    order : list of str
        Row order of the optimizers.

    Returns
    -------
    str
        The ``tabular``. Mean rank at 25 % and 100 % and mean normalized
        regret at 100 %, each for both incumbent definitions.
    """
    dfs = {
        "all": pd.read_csv(all_dir / "summary.csv"),
        "top": pd.read_csv(top_dir / "summary.csv"),
    }

    def mean_of(kind: str, metric: str, target: float) -> pd.Series:
        df = dfs[kind]
        return at_target(df[df["metric"] == metric], target).set_index("optimizer")["mean"]

    blocks = [("rank", 0.25), ("rank", 1.0), ("regret", 1.0)]
    values = {(m, t, kind): mean_of(kind, m, t) for m, t in blocks for kind in ("all", "top")}
    optimizers = ordered(values[blocks[0] + ("all",)].index.tolist(), order)

    names = {"rank": "Mean rank", "regret": "Mean regret"}
    group = " & ".join(rf"\multicolumn{{2}}{{c}}{{{names[m]}, {pct(t)}}}" for m, t in blocks)
    rules = " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(blocks)))
    header = [rf" & {group} \\", rules, row(["Optimizer", *["All", "Top"] * len(blocks)])]

    body: list[str] = []
    for opt in optimizers:
        cells = [label(opt)]
        for m, t in blocks:
            for kind in ("all", "top"):
                x = float(values[(m, t, kind)][opt])
                cells.append(f"${x:.2f}$" if m == "rank" else fmt_num(x))
        body.append(row(cells))
    return tabular("l" + "rr" * len(blocks), header, body)


def format_setting(raw: str) -> str:
    """Turn a JSON-encoded setting value into readable LaTeX text.

    Parameters
    ----------
    raw : str
        The ``value`` field of a settings CSV, as written by ``json.dumps``.

    Returns
    -------
    str
        The decoded value. ``null`` and an empty list become "none".
        Floats keep four significant digits.
    """
    value = json.loads(raw)
    if value is None or value == []:
        return "none"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.4g}"
    return latex_escape(str(value))


def settings_table(csv_path: Path, order: list[str]) -> str:
    """Optimizer settings, one block per optimizer.

    Parameters
    ----------
    csv_path : Path
        CSV with the columns ``optimizer``, ``setting`` and ``value``.
    order : list of str
        Block order of the optimizers.

    Returns
    -------
    str
        The ``tabular``. The optimizer name is printed on the first row of
        its block only.
    """
    # keep_default_na=False: pandas would otherwise read "null" as NaN.
    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    body: list[str] = []
    for opt in ordered(df["optimizer"].unique().tolist(), order):
        if body:
            body.append(r"\midrule")
        block = df[df["optimizer"] == opt]
        for i, (setting, raw) in enumerate(zip(block["setting"], block["value"])):
            body.append(
                row(
                    [
                        label(opt) if i == 0 else "",
                        rf"\texttt{{{latex_escape(setting)}}}",
                        format_setting(raw),
                    ]
                )
            )
    return tabular("lll", [row(["Optimizer", "Setting", "Value"])], body)


def wall_time_table(csv_path: Path) -> str:
    """Wall time per run and share of the total compute.

    Parameters
    ----------
    csv_path : Path
        CSV with the columns ``optimizer``, ``n``, ``mean``, ``median``,
        ``max``, ``wall_hours`` (``cpu_hours`` in older CSVs) and ``share``.

    Returns
    -------
    str
        The ``tabular``. Rows keep the CSV order (most expensive first),
        followed by a total row. "Total (h)" is the summed wall-clock time
        of all runs, which equals CPU time only for single-threaded runs.
    """
    df = pd.read_csv(csv_path)
    if "wall_hours" not in df.columns:
        df = df.rename(columns={"cpu_hours": "wall_hours"})
    header = [
        row(
            [
                "Optimizer",
                "Runs",
                r"Mean (s)",
                r"Median (s)",
                r"Max (s)",
                "Total (h)",
                r"Share (\%)",
            ]
        )
    ]
    body = [
        row(
            [
                label(r["optimizer"]),
                f"${int(r['n'])}$",
                fmt_num(r["mean"]),
                fmt_num(r["median"]),
                fmt_num(r["max"]),
                f"${r['wall_hours']:.2f}$",
                f"${100 * r['share']:.1f}$",
            ]
        )
        for _, r in df.iterrows()
    ]
    total = row(
        [
            "Total",
            f"${int(df['n'].sum())}$",
            "",
            "",
            "",
            f"${df['wall_hours'].sum():.2f}$",
            "$100.0$",
        ]
    )
    return tabular("lrrrrrr", header, [*body, r"\midrule", total])


def compute_table(run_dirs: dict[str, Path]) -> str:
    """Runs, summed wall-clock hours and estimated elapsed hours per study.

    Parameters
    ----------
    run_dirs : dict of str to Path
        Display name of each study mapped to its experiment folder (the
        folder holding the ``seed_*.json`` result files).

    Returns
    -------
    str
        The ``tabular``. One row per study and a total row. The elapsed
        time is estimated from the modification times of the result files
        (see ``scripts/compute_totals.py``) and is only correct for a study
        that ran in one go.
    """
    totals = {name: study_totals(path) for name, path in run_dirs.items()}
    header = [row(["Study", "Runs", "Summed (h)", "Elapsed (h)"])]
    body = [
        row(
            [
                name,
                f"${t.runs}$",
                f"${t.summed_hours:.2f}$",
                f"${t.elapsed_hours:.2f}$",
            ]
        )
        for name, t in totals.items()
    ]
    total = row(
        [
            "Total",
            f"${sum(t.runs for t in totals.values())}$",
            f"${sum(t.summed_hours for t in totals.values()):.2f}$",
            f"${sum(t.elapsed_hours for t in totals.values()):.2f}$",
        ]
    )
    return tabular("lrrr", header, [*body, r"\midrule", total])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments.

    Parameters
    ----------
    argv : list of str, optional
        Arguments to parse. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    argparse.Namespace
        The folders to read from and the output folder.
    """
    parser = argparse.ArgumentParser(description="Write the report tables as LaTeX.")
    parser.add_argument(
        "--so",
        type=Path,
        default=Path("results/final_so/figures"),
        help="single-objective analysis output (default: %(default)s)",
    )
    parser.add_argument(
        "--so-top",
        type=Path,
        default=Path("results/final_so/figures_top"),
        help="output of analyze.py --incumbent top (default: %(default)s)",
    )
    parser.add_argument(
        "--mo",
        type=Path,
        default=Path("results/final_mo/figures"),
        help="multi-objective analysis output (default: %(default)s)",
    )
    parser.add_argument(
        "--appendix",
        type=Path,
        default=Path("results/appendix"),
        help="output of scripts/appendix_tables.py (default: %(default)s)",
    )
    parser.add_argument(
        "--so-runs",
        type=Path,
        default=Path("results/final_so"),
        help="single-objective result files, for compute_totals (default: %(default)s)",
    )
    parser.add_argument(
        "--mo-runs",
        type=Path,
        default=Path("results/final_mo"),
        help="multi-objective result files, for compute_totals (default: %(default)s)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/tables"),
        help="folder for the .tex files (default: %(default)s)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Write every report table to ``--out``.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments. Defaults to ``sys.argv[1:]``.
    """
    args = parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    tables: dict[str, str] = {
        "friedman": friedman_table(args.so, args.mo),
        "summary_so_regret": summary_table(args.so, "regret", SO_ORDER),
        "summary_so_rank": summary_table(args.so, "rank", SO_ORDER),
        "summary_mo_hvi": summary_table(args.mo, "hvi", MO_ORDER),
        "summary_mo_rank": summary_table(args.mo, "rank", MO_ORDER),
        "wilcoxon_so": wilcoxon_table(args.so),
        "wilcoxon_mo": wilcoxon_table(args.mo),
        "wilcoxon_so_key": wilcoxon_key_table(args.so, SO_KEY_PAIRS),
        "wilcoxon_mo_key": wilcoxon_key_table(args.mo, MO_KEY_PAIRS),
        "incumbent_sensitivity": incumbent_table(args.so, args.so_top, SO_ORDER),
        "settings_so": settings_table(args.appendix / "final_so_settings.csv", SO_ORDER),
        "settings_mo": settings_table(args.appendix / "final_mo_settings.csv", MO_ORDER),
        "wall_times_so": wall_time_table(args.appendix / "final_so_wall_times.csv"),
        "wall_times_mo": wall_time_table(args.appendix / "final_mo_wall_times.csv"),
        "compute_totals": compute_table(
            {"Single-objective": args.so_runs, "Multi-objective": args.mo_runs}
        ),
    }
    for name, tex in tables.items():
        path = args.out / f"{name}.tex"
        path.write_text(tex)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()