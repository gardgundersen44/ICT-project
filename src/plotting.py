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
import math

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np

from src.analysis import cd_groups


@dataclass(frozen=True)
class Style:
    """How one optimizer is drawn."""

    label: str
    color: str
    linestyle: str = "-"


# Order = legend order. Okabe–Ito hues; random search is grey dotted.
STYLES: dict[str, Style] = {
    "rnd":        Style("Random",        "#6f6e69", ":"),
    "rnd-x4":     Style("Random ×4",     "#6f6e69", "--"),
    "optuna-FF":  Style("TPE",           "#CC79A7"),   # reddish purple
    "smac-FF":    Style("SMAC",          "#000000"),   # black
    "hyperband":  Style("Hyperband",     "#56B4E9"),   # sky blue
    "smac-HB":    Style("SMAC-HB",       "#D55E00"),   # vermillion
    "bohb":       Style("BOHB",          "#009E73"),   # bluish green
    "dehb":       Style("DEHB",          "#0072B2"),   # blue
    "optuna-TPE": Style("TPE + pruning", "#E69F00"),   # orange
    "optuna-NSGA2": Style("NSGA-II",       "#D55E00"),   # vermillion
    "optuna-MOTPE": Style("MOTPE",         "#CC79A7"),   # reddish purple (TPE family)
    "smac-ParEGO": Style("ParEGO",       "#000000"),   # black (SMAC family)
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

def plot_cd(
    mean_ranks: pd.Series,
    cd: float,
    title: str | None = None,
    width: float = 6.0,
) -> plt.Figure:
    """Critical difference diagram in the layout of scmamp's ``plotCD``.

    Rank axis on top with the CD bar above it; the better half of the
    methods is labelled on the left, the worse half on the right; thick bars
    join methods whose mean ranks differ by less than the CD (``cd_groups``).

    Parameters
    ----------
    mean_ranks : pd.Series
        Mean rank per optimizer key (1 = best).
    cd : float
        Nemenyi critical difference.
    title : str, optional
        Figure title. None (default) for no title.
    width : float, default 6.0
        Figure width in inches.

    Returns
    -------
    matplotlib.figure.Figure
        The diagram.
    """
    order = mean_ranks.sort_values()
    keys, r = list(order.index), order.to_numpy()
    names = [STYLES[key].label if key in STYLES else key for key in keys]
    k = len(r)
    lo, hi = math.floor(r.min()), math.ceil(r.max())
    n_left = round(k / 2)
    sp, tick = 0.25, 0.0625  # line spacing and tick height (scmamp's units)

    # One bar per group; a bar starts a new level unless it begins after the previous one ends.
    index = {key: i for i, key in enumerate(keys)}
    spans = [(index[g[0]], index[g[-1]]) for g in cd_groups(mean_ranks, cd)]
    levels: list[int] = []
    for n, (i, _) in enumerate(spans):
        levels.append(1 if n == 0 or r[i] > r[spans[n - 1][1]] else levels[-1] + 1)
    step = max(levels) / 2 if levels else 1.0

    h_up, h_down = 2.5 * sp, (math.ceil(k / 2) + 2.25) * sp
    fig, ax = plt.subplots(figsize=(width, 1.0 + 1.1 * (h_up + h_down)))
    ax.set_axis_off()
    pad = 0.18 * (hi - lo) + 0.6  # room for the method labels
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(-h_down, h_up)
    line = dict(color="black", lw=0.8)

    # Rank axis with integer ticks.
    ax.plot([lo, hi], [0, 0], **line)
    for x in range(lo, hi + 1):
        ax.plot([x, x], [0, tick], **line)
        ax.text(x, 3 * tick, str(x), ha="center", va="bottom", fontsize=9)

    # Critical difference bar.
    y_cd = 1.75 * sp
    ax.plot([lo, lo + cd], [y_cd, y_cd], **line)
    for x in (lo, lo + cd):
        ax.plot([x, x], [y_cd - tick / 2, y_cd + tick / 2], **line)
    ax.text(lo + cd / 2, y_cd + tick, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=9)

    # Methods: better half labelled on the left, worse half on the right.
    for i in range(k):
        left = i < n_left
        y = -sp * ((i + 1 if left else k - i) + 2)
        ax.plot([r[i], r[i]], [0, y], **line)
        ax.plot([r[i], lo - 0.1875 if left else hi + 0.1875], [y, y], **line)
        ax.text(lo - 0.25 if left else hi + 0.25, y, f"{names[i]} ({r[i]:.2f})",
                ha="right" if left else "left", va="center", fontsize=9)

    # Groups whose mean ranks are not significantly different.
    for (i, j), level in zip(spans, levels):
        y = -sp * (0.5 + level / step)
        ax.plot([r[i] - 0.025, r[j] + 0.025], [y, y], color="black", lw=3,
                solid_capstyle="butt")

    if title:
        ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def plot_rank_heatmap(
    ranks: pd.DataFrame,
    difficulty: pd.Series | None = None,
    columns: list[str] | None = None,
    difficulty_label: str = "Random's final regret",
    cell: tuple[float, float] = (0.62, 0.24),
) -> plt.Figure:
    """Per-instance ranks as a heatmap (rows = instances, columns = optimizers).

    Parameters
    ----------
    ranks : pd.DataFrame
        Output of ``rank_matrix``: index = (scenario, instance) or instance,
        columns = optimizer keys, cells = rank (1 = best).
    difficulty : pd.Series, optional
        Value per instance (same index) used to sort rows, highest first, and
        shown next to each instance ID, e.g. Random's final regret.
    columns : list of str, optional
        Column order; default sorts by this table's mean rank (best left).
    cell : tuple of float, default (0.62, 0.24)
        Cell width and height in inches.

    Returns
    -------
    matplotlib.figure.Figure
        The heatmap.
    """
    cols = columns if columns is not None else list(ranks.mean(axis=0).sort_values().index)
    ranks = ranks[cols]
    if difficulty is not None:
        ranks = ranks.loc[difficulty.sort_values(ascending=False).index]
    n, k = ranks.shape
    values = ranks.to_numpy()

    blues = matplotlib.colormaps["Blues"](np.linspace(0.12, 0.95, k))[::-1]   # rank 1 darkest
    cmap = ListedColormap(blues)
    norm = BoundaryNorm(np.arange(0.5, k + 1.5), cmap.N)

    fig, ax = plt.subplots(figsize=(1.9 + cell[0] * k, 1.4 + cell[1] * n))
    im = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    for (i, j), v in np.ndenumerate(values):
        ax.text(j, i, f"{v:g}" if v == int(v) else f"{v:.1f}", ha="center", va="center",
                fontsize=7, color="white" if v <= k / 2 else "black")

    names = [STYLES[c].label if c in STYLES else c for c in cols]
    ax.set_xticks(range(k), names, rotation=45, ha="right", fontsize=8)
    rows = []
    for idx in ranks.index:
        inst = idx[-1] if isinstance(idx, tuple) else idx
        rows.append(f"{inst} ({difficulty.loc[idx]:.2f})" if difficulty is not None else str(inst))
    ax.set_yticks(range(n), rows, fontsize=7)
    ax.set_ylabel(f"Instance ({difficulty_label})" if difficulty is not None else "Instance",
                  fontsize=8)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, ticks=range(1, k + 1), fraction=0.04, pad=0.02)
    cbar.set_label("Rank (1 = best)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)
    cbar.ax.invert_yaxis()                                  # rank 1 at the top
    fig.tight_layout()
    return fig