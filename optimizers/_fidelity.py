"""Hyperband rungs and brackets shared by the multi-fidelity wrappers.

All Hyperband-based methods use the same rungs, counted down from the
maximum fidelity as in Li et al. (2018). This makes their schedules
identical (Hyperband, SMAC-HB and BOHB) or directly comparable (DEHB and
TPE with pruning). Some libraries count rungs up from the minimum instead,
which gives different fidelities. Those wrappers pass these rungs explicitly.
"""

import math


def compute_rungs(z_min: float, z_max: float, eta: int) -> list[float]:
    """Hyperband rungs r_k = z_max * eta^(-k), from the lowest rung up to z_max.

    The number of rungs is s_max + 1 with s_max = floor(log_eta(z_max / z_min)).
    The small offset guards against float error when z_max / z_min is an exact
    power of eta. For lcbench (z in [1, 52], eta = 3) this gives
    1.93, 5.78, 17.33 and 52, which integer fidelities round to 2, 6, 17 and 52.

    Parameters
    ----------
    z_min, z_max : float
        Bounds of the fidelity.
    eta : int
        Reduction factor (3 for every method in the study, as yahpo_exps).

    Returns
    -------
    list of float
        Rungs in increasing order. Not rounded: integer fidelities are
        rounded by the caller or the ``Evaluator``.
    """
    s_max = math.floor(math.log(z_max / z_min, eta) + 1e-9)
    return [z_max * eta**-k for k in range(s_max, -1, -1)]


def hyperband_brackets(rungs: list[int], eta: int) -> list[list[tuple[int, int]]]:
    """Li et al. (2018) brackets as ``(n_configs, rung)`` pairs, most explorative first.

    Bracket s starts n_s = ceil((s_max + 1) / (s + 1) * eta^s) configurations
    at rung r_{s_max - s} and keeps floor(n_s / eta^t) of them at stage t.
    For lcbench's rungs {2, 6, 17, 52} with eta = 3 this gives::

        [(27, 2), (9, 6), (3, 17), (1, 52)]
        [(12, 6), (4, 17), (1, 52)]
        [(6, 17), (2, 52)]
        [(4, 52)]

    This is the format of Syne Tune's ``bracket_rungs``.

    Parameters
    ----------
    rungs : list of int
        Rungs in increasing order (e.g. ``compute_rungs`` rounded to integers).
    eta : int
        Reduction factor.

    Returns
    -------
    list of list of (int, int)
        One list per bracket, from s = s_max down to s = 0.
    """
    s_max = len(rungs) - 1
    brackets = []
    for s in range(s_max, -1, -1):
        n = math.ceil((s_max + 1) / (s + 1) * eta**s)
        levels = rungs[s_max - s :]
        brackets.append([(n // eta**t, level) for t, level in enumerate(levels)])
    return brackets
