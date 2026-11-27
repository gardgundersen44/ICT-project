import math

def compute_rungs(z_min: float, z_max: float, eta: int) -> list[float]:
    s_max = math.floor(math.log(z_max / z_min, eta) + 1e-9)
    return [z_max * eta ** -k for k in range(s_max, -1, -1)]

def hyperband_brackets(rungs: list[int], eta: int) -> list[list[tuple[int, int]]]:
    """Li et al. (2018) brackets as ``(n_configs, rung)`` pairs, most explorative first.

    Bracket s starts n_s = ceil((s_max+1)/(s+1) * eta^s) configs at rung r_{s_max-s}
    and keeps floor(n_s / eta^t) at stage t. Format of Syne Tune's ``bracket_rungs``.
    """
    
    s_max = len(rungs) - 1
    brackets = []
    for s in range(s_max, -1, -1):
        n = math.ceil((s_max + 1) / (s + 1) * eta**s)
        levels = rungs[s_max - s:]
        brackets.append([(n // eta**t, level) for t, level in enumerate(levels)])
    return brackets