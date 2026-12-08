"""
cost_scale: float
    Multiplier on every call's cost; 1 except for Random ×4, YAHPO's randomx4: 4× the evaluations at ¼ cost each."
"""


import math

from yahpo_gym import BenchmarkSet
from src.suite import Task, ScenarioSpec
from ConfigSpace import ConfigurationSpace, UniformIntegerHyperparameter

COST_RULE = "full" # every call costs cost_scale * z / z_max (no credit for earlier rungs)
FIDELITY_ROUNDING = "round_half_even" # integer fidelities (for lcbench and nb301) follow int(round(z))
BUDGET_TOL = 1e-9
"""Tolerance for budget comparisons; absorbs float error from summing fractional costs."""

class BudgetExhausted(Exception):
    """Raised when an evaluation exceeds the budget."""

class Evaluator:
    def __init__(self, bench: BenchmarkSet, task: Task, spec: ScenarioSpec, cost_scale: float = 1.0) -> None:
        if not (math.isfinite(cost_scale) and 0 < cost_scale <= 1):
            raise ValueError(f"cost_scale must be in (0, 1], got {cost_scale!r}.")
        self.cost_scale = cost_scale
        self.instance_param = bench.config.instance_names
        self.instance = task.instance
        bench.set_instance(self.instance)
        self.bench = bench
        self.metrics = spec.metrics
        self.budget = spec.budget

        fid_space = bench.get_fidelity_space()
        hps = {hp.name: hp for hp in fid_space.get_hyperparameters()}
        self.full_fidelity = {name: hp.upper for name, hp in hps.items()}

        chosen = hps[spec.fidelity_param]
        self.fidelity_name = chosen.name
        self.z_min = chosen.lower
        self.z_max = chosen.upper
        self.fidelity_is_int = isinstance(chosen, UniformIntegerHyperparameter)
        self.fixed_fidelity = {name: v for name, v in self.full_fidelity.items() if name != self.fidelity_name}
        
        self.spent = 0.0
        self.exhausted = False
        self.archive: list[dict] = []

    @property
    def remaining(self) -> float:
        """Budget left, in full-evaluation units (not calls).

        Equals the number of calls left only at full fidelity with
        ``cost_scale == 1``.
        """
        return self.budget - self.spent
    
    @property
    def n_objectives(self) -> int:
        """Number of objectives returned by ``evaluate``."""
        return len(self.metrics)
    

    def _resolve(self, fidelity: float | None) -> tuple[int | float, float]:
        if fidelity is None:
            z = self.z_max
        else:
            if not math.isfinite(fidelity):
                raise ValueError(f"Fidelity must be finite, got {fidelity!r}.")
            z = int(round(fidelity)) if self.fidelity_is_int else float(fidelity)
            if not self.z_min <= z <= self.z_max:
                raise ValueError(
                    f"Fidelity {fidelity!r} (resolved to {z!r}) is outside "
                    f"[{self.z_min}, {self.z_max}] for {self.fidelity_name!r}."
                )
        
        return z, self.cost_scale * (z / self.z_max)

    def can_afford(self, fidelity: float | None = None) -> bool:
        if self.exhausted:
            return False
        _, cost = self._resolve(fidelity)
        return self.spent + cost <= self.budget + BUDGET_TOL

    def evaluate(self, config: dict, fidelity: float | None = None) -> tuple[float, ...]:
        if self.exhausted:
            raise BudgetExhausted("Budget already exhausted.")

        # Ensure the task_id of the bench instance aligns with the task_id of the config.
        if self.instance_param is not None and config.get(self.instance_param) != self.instance:
            raise ValueError(
                f"Configuration is for the instance: {config.get(self.instance_param)!r}, "
                f"but this evaluator is for the instance: {self.instance!r}"
            )

        # Ensure that the proposed hyperparameter configuration does not contain fidelity parameters.
        fidelity_keys = {self.fidelity_name, *self.fixed_fidelity}
        clash = fidelity_keys & config.keys()
        if clash:
            raise ValueError(f"Config contains fidelity parameter(s) {sorted(clash)}")

        z, cost = self._resolve(fidelity)
        if not self.can_afford(fidelity):
            self.exhausted = True
            raise BudgetExhausted(
                f"Budget {self.budget} exhausted after {len(self.archive)} evaluations "
                f"(spent {self.spent:.6f}, next cost {cost:.6f})."
            )

        full = {**config, self.fidelity_name: z, **self.fixed_fidelity}
        result = self.bench.objective_function(full)[0]
        raw = tuple(float(result[c.name]) for c in self.metrics)

        self.spent += cost
        self.archive.append({
            "index": len(self.archive),
            "fidelity": z,
            "cost": cost,
            "spent": self.spent,
            "config": full,
            "values": raw
        })

        return tuple(v if c.minimize else -v for v, c in zip(raw, self.metrics))

    def space(self, seed: int) -> ConfigurationSpace:
        return self.bench.get_opt_space(drop_fidelity_params=True, seed=seed)
