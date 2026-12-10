"""The single route from every optimizer to YAHPO Gym, with budget accounting.

Every optimizer evaluates configurations only through ``Evaluator``. All
methods are therefore controlled by the same code and stopped by the same rule.
The rules mirror YAHPO Gym's experiment code (``yahpo_exps``):

- The budget is counted in full-evaluation units. A call at fidelity z costs
  ``cost_scale * z / z_max`` (``COST_RULE = "full"``).
- Every call is charged in full. Promoting a configuration from epoch 17 to
  epoch 52 costs 52/52, not (52 - 17)/52. This matches yahpo_exps, where
  every ``objective_function`` call is logged and summed.
- The run ends at the first call that would overshoot the budget, and that
  call is not charged. yahpo_exps truncates the archive at the same point
  after the run, so both give the same archive.
- Integer fidelities are rounded half to even (``int(round(z))``), as in
  YAHPO's wrappers.

The archive stores raw metric values. ``evaluate`` returns them negated for
maximized metrics, so every optimizer minimizes.
"""

import math

from ConfigSpace import ConfigurationSpace, UniformIntegerHyperparameter
from yahpo_gym import BenchmarkSet

from src.suite import ScenarioSpec, Task

COST_RULE = "full"
"""Every call costs ``cost_scale * z / z_max`` (no credit for earlier rungs)."""

FIDELITY_ROUNDING = "round_half_even"
"""Integer fidelities (lcbench, nb301) are resolved with ``int(round(z))``."""

BUDGET_TOL = 1e-9
"""Tolerance for budget comparisons. Absorbs float error from summing fractional costs."""


class BudgetExhausted(Exception):
    """Raised when a call would exceed the budget, and on every call after that.

    Multi-fidelity wrappers loop until they catch it, since the cost of a call
    is only known once the library has chosen a fidelity.
    """


class Evaluator:
    """Evaluate configurations on one YAHPO instance under a fixed budget.

    One evaluator is created per run (task, optimizer, seed). It sets the
    instance on the benchmark, resolves the fidelity, charges the cost and
    records every successful call in ``archive``.

    Parameters
    ----------
    bench : BenchmarkSet
        YAHPO benchmark of the task's scenario. It may be shared between runs,
        since the evaluator sets the instance itself.
    task : Task
        Scenario and instance to evaluate on.
    spec : ScenarioSpec
        Metrics, budget and chosen fidelity parameter of the scenario.
    cost_scale : float, default 1.0
        Multiplier on every call's cost. It is 1 except for Random x4
        (YAHPO's ``randomx4``), which makes 4x the evaluations at 1/4 cost.

    Attributes
    ----------
    instance_param : str or None
        Name of the instance hyperparameter in YAHPO configs (e.g.
        ``"OpenML_task_id"``).
    instance : str
        The instance being evaluated.
    metrics : sequence of Column
        Metrics to return, each with its ``minimize`` flag.
    budget : float
        Budget in full-evaluation units.
    fidelity_name : str
        The chosen fidelity parameter (e.g. ``"epoch"``).
    z_min, z_max : int or float
        Bounds of the chosen fidelity.
    fidelity_is_int : bool
        Whether the chosen fidelity is an integer hyperparameter.
    full_fidelity : dict
        Every fidelity parameter at its upper bound.
    fixed_fidelity : dict
        Fidelity parameters other than the chosen one, fixed at their upper
        bound (e.g. ``repl = 10`` on rbv2).
    spent : float
        Budget used so far.
    exhausted : bool
        True once a call has been refused. Exhaustion is final.
    archive : list of dict
        One entry per successful call: index, fidelity, cost, spent, config
        (as sent to YAHPO, fidelities included) and values (raw).

    Raises
    ------
    ValueError
        If ``cost_scale`` is not a finite number in (0, 1]. This is checked
        before the benchmark is touched.
    """

    def __init__(
        self, bench: BenchmarkSet, task: Task, spec: ScenarioSpec, cost_scale: float = 1.0
    ) -> None:
        if not (math.isfinite(cost_scale) and 0 < cost_scale <= 1):
            raise ValueError(f"cost_scale must be in (0, 1], got {cost_scale!r}.")
        self.cost_scale = float(cost_scale)
        self.instance_param = bench.config.instance_names
        self.instance = task.instance
        bench.set_instance(self.instance)
        self.bench = bench
        self.metrics = spec.metrics
        self.budget = spec.budget

        # The fidelity space must be read after set_instance.
        fid_space = bench.get_fidelity_space()
        hps = {hp.name: hp for hp in fid_space.get_hyperparameters()}
        self.full_fidelity = {name: hp.upper for name, hp in hps.items()}

        chosen = hps[spec.fidelity_param]
        self.fidelity_name = chosen.name
        self.z_min = chosen.lower
        self.z_max = chosen.upper
        self.fidelity_is_int = isinstance(chosen, UniformIntegerHyperparameter)
        self.fixed_fidelity = {
            name: v for name, v in self.full_fidelity.items() if name != self.fidelity_name
        }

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
        """Resolve a requested fidelity to the value sent to YAHPO and its cost.

        None means full fidelity. Integer fidelities are rounded half to even
        before the bounds check, so float noise such as 52.0000001 is accepted.
        """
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
        """Whether a call at ``fidelity`` would fit in the remaining budget.

        Uses the same resolution and comparison as ``evaluate`` but has no
        side effects. Full-fidelity optimizers loop ``while can_afford()``.

        Parameters
        ----------
        fidelity : float, optional
            Requested fidelity. None means full fidelity.

        Returns
        -------
        bool
            False once the evaluator is exhausted.

        Raises
        ------
        ValueError
            If the fidelity is not finite or lies outside [z_min, z_max].
        """
        if self.exhausted:
            return False
        _, cost = self._resolve(fidelity)
        return self.spent + cost <= self.budget + BUDGET_TOL

    def evaluate(self, config: dict, fidelity: float | None = None) -> tuple[float, ...]:
        """Evaluate one configuration, charge its cost and archive the result.

        Checks run in this order: exhaustion, instance, fidelity keys in the
        config, fidelity resolution, budget. Only the budget check exhausts
        the evaluator. A ``ValueError`` signals a wrapper bug and charges
        nothing.

        Parameters
        ----------
        config : dict
            Hyperparameter values including the instance parameter, without
            fidelity parameters. It is not modified.
        fidelity : float, optional
            Requested fidelity. None means full fidelity.

        Returns
        -------
        tuple of float
            One value per metric, negated for maximized metrics, so that
            lower is always better.

        Raises
        ------
        BudgetExhausted
            If the call would exceed the budget (the call is not charged), or
            the evaluator is already exhausted.
        ValueError
            If the config is for another instance, contains a fidelity
            parameter, or the fidelity is invalid.
        """
        if self.exhausted:
            raise BudgetExhausted("Budget already exhausted.")

        # The config must be for the instance this evaluator was set to.
        if self.instance_param is not None and config.get(self.instance_param) != self.instance:
            raise ValueError(
                f"Configuration is for the instance: {config.get(self.instance_param)!r}, "
                f"but this evaluator is for the instance: {self.instance!r}"
            )

        # Fidelities are set by the evaluator, never by the optimizer's config.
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
        self.archive.append(
            {
                "index": len(self.archive),
                "fidelity": z,
                "cost": cost,
                "spent": self.spent,
                "config": full,
                "values": raw,
            }
        )

        return tuple(v if c.minimize else -v for v, c in zip(raw, self.metrics))

    def space(self, seed: int) -> ConfigurationSpace:
        """The instance's search space without fidelity parameters, seeded.

        Uses ``get_opt_space`` after ``set_instance``. ``bench.config_space``
        ignores the instance and must not be used.

        Parameters
        ----------
        seed : int
            Seed for the space's own sampler.

        Returns
        -------
        ConfigurationSpace
            Includes the instance parameter as a constant.
        """
        return self.bench.get_opt_space(drop_fidelity_params=True, seed=seed)
