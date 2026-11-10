"""Figures for STRATA results, drawn from the tables in ``src.analysis``.

Functions take aggregated DataFrames and return matplotlib figures; they do
no file I/O, so they work the same from ``analyze.py`` and from a notebook.
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure


@dataclass(frozen=True)
class Style:
    """How one optimizer is drawn."""

    label: str
    color: str
    linestyle: str = "-"


# Fixed per optimizer, never assigned by position: an optimizer keeps its
# colour whichever subset of methods a figure shows. Random search is the
# neutral grey dashed baseline; methods take categorical slots in order
# (blue, orange, then aqua, yellow, magenta, ... for later additions).
STYLES: dict[str, Style] = {
    "rnd": Style("Random", "#6f6e69", "--"),
    "optuna-FF": Style("optuna (FF)", "#2a78d6"),
    "smac-FF": Style("SMAC", "#eb6834"),
}
_FALLBACK = ["#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

INK = "#3d3d3a"     # axis labels, tick labels, direct labels
GRID = "#e6e5e0"    # recessive grid


def style_for(optimizer: str, known: list[str]) -> Style:
    """Return the fixed style for ``optimizer``, or the next unused fallback."""
    if optimizer in STYLES:
        return STYLES[optimizer]
    unknown = sorted(o for o in known if o not in STYLES)
    color = _FALLBACK[unknown.index(optimizer) % len(_FALLBACK)]
    return Style(optimizer, color)


def _setup_axes(ax: plt.Axes) -> None:
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK)
    ax.tick_params(colors=INK, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def _draw_curves(
    ax: plt.Axes,
    agg: pd.DataFrame,
    start: float,
    direct_labels: bool,
) -> None:
    """Mean line ± 1 SE band per optimizer on ``ax``."""
    optimizers = sorted(agg["optimizer"].unique(), key=lambda o: (o != "rnd", o))
    ends: list[tuple[float, Style]] = []
    for opt in optimizers:
        st = style_for(opt, list(optimizers))
        cur = agg[(agg["optimizer"] == opt) & (agg["frac"] >= start - 1e-9)].sort_values("frac")
        x, m, se = cur["frac"], cur["mean"], cur["se"].fillna(0.0)
        # Step plot: the incumbent only changes when an evaluation finishes.
        ax.fill_between(x, m - se, m + se, step="post", color=st.color, alpha=0.15, linewidth=0)
        ax.step(x, m, where="post", color=st.color, linestyle=st.linestyle,
                linewidth=1.6, label=st.label)
        ends.append((float(m.iloc[-1]), st))

    if direct_labels:
        # Labels right of the plot at each line's final value, nudged apart.
        ends.sort(key=lambda e: e[0])
        lo, hi = ax.get_ylim()
        gap = 0.06 * (hi - lo)
        placed: list[float] = []
        for y, st in ends:
            y_lab = max([y] + [p + gap for p in placed])
            placed.append(y_lab)
            ax.annotate(st.label, xy=(1.0, y), xytext=(1.02, y_lab),
                        textcoords=("axes fraction", "data"), xycoords="data",
                        va="center", fontsize=8, color=INK,
                        annotation_clip=False)


def plot_curve(
    agg: pd.DataFrame,
    ylabel: str,
    *,
    start: float = 0.0,
    ylim: tuple[float, float] | None = None,
    figsize: tuple[float, float] = (4.2, 2.8),
) -> Figure:
    """Anytime curve: mean ± 1 SE per optimizer against fraction of budget.

    Parameters
    ----------
    agg : pandas.DataFrame
        Output of ``aggregate`` with columns optimizer, frac, mean, se.
    ylabel : str
        Y-axis label (state the direction, e.g. "lower is better").
    start : float, default 0.0
        First budget fraction shown (YAHPO's rank plot starts at 0.1).
    ylim : tuple of float, optional
        Data range to show, e.g. (1, K) for mean rank; padded by 5 % so
        lines on the boundary are not clipped.
    figsize : tuple of float, default (4.2, 2.8)
        Figure size in inches.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    _setup_axes(ax)
    if ylim is not None:
        pad = 0.05 * (ylim[1] - ylim[0])
        ax.set_ylim(ylim[0] - pad, ylim[1] + pad)
    ax.set_xlim(start, 1.0)
    ax.set_xlabel("Fraction of budget used", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    _draw_curves(ax, agg, start, direct_labels=True)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels),
               frameon=False, fontsize=8, labelcolor=INK)
    return fig


def plot_per_instance(
    agg_seed: pd.DataFrame,
    ylabel: str,
    *,
    ncols: int = 2,
    panel_size: tuple[float, float] = (3.0, 2.1),
) -> Figure:
    """Small multiples: one panel per instance, band = ±1 SE over seeds.

    Parameters
    ----------
    agg_seed : pandas.DataFrame
        Output of ``aggregate(..., over="seed")``.
    ylabel : str
        Y-axis label.
    ncols : int, default 2
        Panels per row.
    panel_size : tuple of float, default (3.0, 2.1)
        Size of one panel in inches.

    Returns
    -------
    matplotlib.figure.Figure
    """
    panels = agg_seed[["scenario", "instance"]].drop_duplicates().values.tolist()
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(
        nrows, ncols, squeeze=False, sharex=True, layout="constrained",
        figsize=(panel_size[0] * ncols, panel_size[1] * nrows),
    )
    for ax, (scenario, instance) in zip(axes.flat, panels):
        _setup_axes(ax)
        cur = agg_seed[(agg_seed["scenario"] == scenario) & (agg_seed["instance"] == instance)]
        _draw_curves(ax, cur, start=0.0, direct_labels=False)
        ax.set_xlim(0.0, 1.0)
        ax.set_title(f"{scenario} / {instance}", fontsize=9, color=INK, loc="left")
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("Fraction of budget used", fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, fontsize=9)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels),
               frameon=False, fontsize=8, labelcolor=INK)
    return fig