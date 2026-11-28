"""Figures for STRATA results, drawn from the tables in ``src.analysis``.

Functions take aggregated DataFrames and return matplotlib figures; they do
no file I/O, so they work the same from ``analyze.py`` and from a notebook.

Colour and layout
-----------------
Every optimizer has one fixed hue (``STYLES``), never assigned by position,
so it keeps its colour in every figure. Hues are the Okabe–Ito palette
(designed for colour-vision deficiency) plus black; random search is the
grey dotted baseline. No eight hues are pairwise distinguishable when curves
cross, so the main anytime figure is split into panels (``PANELS``):
full-fidelity and multi-fidelity methods, with random search in both. The
five multi-fidelity hues pass an all-pairs check without secondary encoding
(worst CVD ΔE 11.0, normal-vision ΔE 15.6); in the full-fidelity panel,
grey dotted / black / reddish purple are trivially distinct. Ranks must be
computed over all methods together; panels only choose which lines are
drawn.
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


@dataclass(frozen=True)
class Style:
    """How one optimizer is drawn."""

    label: str
    color: str
    linestyle: str = "-"


# Order = legend order. Okabe–Ito hues; random search is grey dotted.
STYLES: dict[str, Style] = {
    "rnd":        Style("Random",        "#6f6e69", ":"),
    "optuna-FF":  Style("TPE",           "#CC79A7"),   # reddish purple
    "smac-FF":    Style("SMAC",          "#000000"),   # black
    "hyperband":  Style("Hyperband",     "#56B4E9"),   # sky blue
    "smac-HB":    Style("SMAC-HB",       "#D55E00"),   # vermillion
    "bohb":       Style("BOHB",          "#009E73"),   # bluish green
    "dehb":       Style("DEHB",          "#0072B2"),   # blue
    "optuna-TPE": Style("TPE + pruning", "#E69F00"),   # orange
}

PANELS: dict[str, list[str]] = {
    "Full fidelity": ["rnd", "optuna-FF", "smac-FF"],
    "Multi-fidelity": ["rnd", "hyperband", "smac-HB", "bohb", "dehb", "optuna-TPE"],
}

_FALLBACK = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]

INK = "#3d3d3a"      # axis labels, tick labels, direct labels
GRID = "#e6e5e0"     # recessive grid
BAND_ALPHA = 0.15    # ±1 SE band
LINE_WIDTH = 1.6
LOG_FLOOR = 1e-4     # lower clip for bands on a log axis (regret can reach 0)


def style_for(optimizer: str, known: list[str]) -> Style:
    """Return the fixed style for ``optimizer``, or the next unused fallback."""
    if optimizer in STYLES:
        return STYLES[optimizer]
    unknown = sorted(o for o in known if o not in STYLES)
    color = _FALLBACK[unknown.index(optimizer) % len(_FALLBACK)]
    return Style(optimizer, color)


def _ordered(optimizers) -> list[str]:
    """Optimizers in ``STYLES`` order; unknown ones after, alphabetically."""
    order = list(STYLES)
    return sorted(set(optimizers), key=lambda o: (order.index(o) if o in order else len(order), o))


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


def _set_yscale(ax: plt.Axes, yscale: str) -> None:
    if yscale not in ("linear", "log"):
        raise ValueError(f"yscale must be 'linear' or 'log', got {yscale!r}.")
    ax.set_yscale(yscale)


def _set_ylim(ax: plt.Axes, ylim: tuple[float, float] | None) -> None:
    """Show ``ylim`` padded by 5 %, so lines on the boundary are not clipped."""
    if ylim is not None:
        pad = 0.05 * (ylim[1] - ylim[0])
        ax.set_ylim(ylim[0] - pad, ylim[1] + pad)


def _draw_curves(
    ax: plt.Axes,
    agg: pd.DataFrame,
    start: float,
    direct_labels: bool = False,
    bands: bool = True,
) -> None:
    """Mean line (± 1 SE band) per optimizer on ``ax``."""
    optimizers = _ordered(agg["optimizer"])
    ends: list[tuple[float, Style]] = []
    for opt in optimizers:
        st = style_for(opt, optimizers)
        cur = agg[(agg["optimizer"] == opt) & (agg["frac"] >= start - 1e-9)].sort_values("frac")
        if cur.empty:
            continue
        x, m, se = cur["frac"], cur["mean"], cur["se"].fillna(0.0)
        lower = m - se
        if ax.get_yscale() == "log":
            lower = lower.clip(lower=LOG_FLOOR)
        # Step plot: the incumbent only changes when an evaluation finishes.
        if bands:
            ax.fill_between(x, lower, m + se, step="post", color=st.color,
                            alpha=BAND_ALPHA, linewidth=0)
        ax.step(x, m, where="post", color=st.color, linestyle=st.linestyle,
                linewidth=LINE_WIDTH, label=st.label)
        ends.append((float(m.iloc[-1]), st))

    if direct_labels and ends:
        # Labels right of the plot at each line's final value, nudged apart.
        ends.sort(key=lambda e: e[0])
        lo, hi = ax.get_ylim()
        # Minimum spacing ≈ one label height (8 pt text; margin for constrained layout shrinking the axes).
        label_px = 8 * 1.6 * ax.figure.dpi / 72
        gap = max(0.06 * (hi - lo), label_px * (hi - lo) / ax.bbox.height)
        placed: list[float] = []
        for y, st in ends:
            y_lab = max([y] + [p + gap for p in placed])
            placed.append(y_lab)
            ax.annotate(st.label, xy=(1.0, y), xytext=(1.02, y_lab),
                        textcoords=("axes fraction", "data"), xycoords="data",
                        va="center", fontsize=8, color=INK, annotation_clip=False)


def _add_legend(fig: Figure, optimizers: list[str], bands: bool = True) -> None:
    """ggplot-style legend below the figure: each line drawn over its band swatch."""
    handles, labels = [], []
    for opt in optimizers:
        st = style_for(opt, optimizers)
        line = Line2D([], [], color=st.color, linestyle=st.linestyle, linewidth=LINE_WIDTH)
        if bands:
            band = Patch(facecolor=st.color, alpha=BAND_ALPHA, linewidth=0)
            handles.append((band, line))
        else:
            handles.append(line)
        labels.append(st.label)
    fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=None)},
               loc="outside lower center", ncols=min(len(labels), 4), frameon=False,
               fontsize=8, labelcolor=INK, title="Optimizer", title_fontsize=8)


def plot_curve(
    agg: pd.DataFrame,
    ylabel: str,
    *,
    start: float = 0.0,
    ylim: tuple[float, float] | None = None,
    yscale: str = "linear",
    bands: bool = True,
    direct_labels: bool = False,
    figsize: tuple[float, float] = (5.0, 3.4),
) -> Figure:
    """Anytime curve in one panel: mean (± 1 SE) per optimizer vs. fraction of budget.

    Use for at most 5–6 methods with bands; for all eight methods in one
    panel, pass ``bands=False`` (overview without uncertainty).

    Parameters
    ----------
    agg : pandas.DataFrame
        Output of ``aggregate`` with columns optimizer, frac, mean, se.
    ylabel : str
        Y-axis label (state the direction, e.g. "lower is better").
    start : float, default 0.0
        First budget fraction shown (YAHPO's plots start at 0.1).
    ylim : tuple of float, optional
        Data range to show, e.g. (1, K) for mean rank; padded by 5 %.
    yscale : {"linear", "log"}, default "linear"
        Y-axis scale; "log" spreads small regret values apart.
    bands : bool, default True
        Draw ±1 SE bands.
    direct_labels : bool, default False
        Write optimizer names at the right end of each line.
    figsize : tuple of float, default (5.0, 3.4)
        Figure size in inches.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    _setup_axes(ax)
    _set_yscale(ax, yscale)
    _set_ylim(ax, ylim)
    ax.set_xlim(start, 1.0)
    ax.set_xlabel("Fraction of budget used", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    _draw_curves(ax, agg, start, direct_labels=direct_labels, bands=bands)
    _add_legend(fig, _ordered(agg["optimizer"]), bands=bands)
    return fig


def plot_panels(
    agg: pd.DataFrame,
    ylabel: str,
    panels: dict[str, list[str]] = PANELS,
    *,
    start: float = 0.0,
    ylim: tuple[float, float] | None = None,
    yscale: str = "linear",
    direct_labels: bool = False,
    panel_size: tuple[float, float] = (3.6, 3.2),
) -> Figure:
    """Anytime curves split into panels that share the y-axis.

    Parameters
    ----------
    agg : pandas.DataFrame
        Output of ``aggregate`` over **all** methods together (ranks are
        relative to the full method set); panels only choose which lines
        are drawn.
    ylabel : str
        Y-axis label.
    panels : dict of str to list of str, default ``PANELS``
        Panel title → optimizers drawn in it.
    start : float, default 0.0
        First budget fraction shown.
    ylim : tuple of float, optional
        Data range to show, e.g. (1, K) for mean rank; padded by 5 %.
    yscale : {"linear", "log"}, default "linear"
        Y-axis scale; "log" spreads small regret values apart.
    direct_labels : bool, default False
        Write optimizer names at the right end of each line.
    panel_size : tuple of float, default (3.6, 3.2)
        Size of one panel in inches.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(1, len(panels), sharey=True, squeeze=False, layout="constrained",
                             figsize=(panel_size[0] * len(panels), panel_size[1]))
    for ax, (title, opts) in zip(axes[0], panels.items()):
        _setup_axes(ax)
        _set_yscale(ax, yscale)
        _set_ylim(ax, ylim)
        ax.set_xlim(start, 1.0)
        ax.set_title(title, fontsize=9, color=INK, loc="center")
        ax.set_xlabel("Fraction of budget used", fontsize=9)
        _draw_curves(ax, agg[agg["optimizer"].isin(opts)], start, direct_labels=direct_labels)
    axes[0, 0].set_ylabel(ylabel, fontsize=9)
    shown = [o for o in _ordered(agg["optimizer"]) if any(o in v for v in panels.values())]
    _add_legend(fig, shown)
    return fig


def plot_per_instance(
    agg_seed: pd.DataFrame,
    ylabel: str,
    *,
    optimizers: list[str] | None = None,
    start: float = 0.0,
    yscale: str = "linear",
    ncols: int = 2,
    panel_size: tuple[float, float] = (3.2, 2.4),
    min_width: float = 6.0,
) -> Figure:
    """Small multiples: one panel per instance, band = ±1 SE over seeds.

    Parameters
    ----------
    agg_seed : pandas.DataFrame
        Output of ``aggregate(..., over="seed")``.
    ylabel : str
        Y-axis label.
    optimizers : list of str, optional
        Subset to draw (e.g. one entry of ``PANELS``); default all.
    start : float, default 0.0
        First budget fraction shown.
    yscale : {"linear", "log"}, default "linear"
        Y-axis scale.
    ncols : int, default 2
        Panels per row (reduced to the number of instances if fewer).
    panel_size : tuple of float, default (3.2, 2.4)
        Size of one panel in inches.
    min_width : float, default 6.0
        Minimum figure width in inches, so the legend fits and a single
        panel is centred under it.

    Returns
    -------
    matplotlib.figure.Figure
    """
    if optimizers is not None:
        agg_seed = agg_seed[agg_seed["optimizer"].isin(optimizers)]
    panels = agg_seed[["scenario", "instance"]].drop_duplicates().values.tolist()
    ncols = max(1, min(ncols, len(panels)))
    nrows = -(-len(panels) // ncols)
    width = max(panel_size[0] * ncols, min_width)
    fig = plt.figure(figsize=(width, panel_size[1] * nrows), layout="constrained")
    if ncols == 1:
        # Centre a single column: empty margins left and right of the panel.
        side = (width - panel_size[0]) / 2
        grid = fig.add_gridspec(nrows, 3, width_ratios=[side, panel_size[0], side])
        axes = [fig.add_subplot(grid[r, 1]) for r in range(nrows)]
    else:
        grid = fig.add_gridspec(nrows, ncols)
        axes = [fig.add_subplot(grid[r, c]) for r in range(nrows) for c in range(ncols)]
    for i, (ax, (scenario, instance)) in enumerate(zip(axes, panels)):
        _setup_axes(ax)
        _set_yscale(ax, yscale)
        cur = agg_seed[(agg_seed["scenario"] == scenario) & (agg_seed["instance"] == instance)]
        _draw_curves(ax, cur, start=start)
        ax.set_xlim(start, 1.0)
        ax.set_title(f"{scenario} / {instance}", fontsize=9, color=INK, loc="center")
        if i // ncols == nrows - 1 or i + ncols >= len(panels):
            ax.set_xlabel("Fraction of budget used", fontsize=9)
        if i % ncols == 0:
            ax.set_ylabel(ylabel, fontsize=9)
    for ax in axes[len(panels):]:
        ax.set_visible(False)
    _add_legend(fig, _ordered(agg_seed["optimizer"]))
    return fig