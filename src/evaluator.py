from yahpo_gym import BenchmarkSet
from src.suite import Task, ScenarioSpec
from ConfigSpace import ConfigurationSpace

class BudgetExhausted(Exception):
    """Raised when an evaluation exceeds the budget."""

class Evaluator:
    def __init__(self, bench: BenchmarkSet, task: Task, spec: ScenarioSpec) -> None:
        self.instance_param = bench.config.instance_names
        self.instance = task.instance
        bench.set_instance(self.instance)
        self.bench = bench
        self.metrics = spec.metrics
        self.budget = spec.budget
        self.full_fidelity = {hp.name: hp.upper for hp in bench.get_fidelity_space().get_hyperparameters()}
        self.spent = 0.0
        self.archive: list[dict] = []

    @property
    def remaining(self) -> float:
        return self.budget - self.spent

    def evaluate(self, config: dict) -> tuple[float, ...]:
        # Ensure the task_id of the bench instance aligns with the task_id of the config.
        if self.instance_param is not None and config.get(self.instance_param) != self.instance:
            raise ValueError(
                f"Configuration is for the instance: {config.get(self.instance_param)!r}, "
                f"but this evaluator is for the instance: {self.instance!r}"
            )

        cost = 1.0
        if self.spent + cost > self.budget + 1e-9:
            raise BudgetExhausted(f"Budget {self.budget} exhausted after {len(self.archive)} evaluations.")

        full = {**config, **self.full_fidelity}
        result = self.bench.objective_function(full)[0]
        raw = tuple(float(result[c.name]) for c in self.metrics)

        self.spent += cost
        self.archive.append({
            "index": len(self.archive),
            "cost": cost,
            "spent": self.spent,
            "config": full,
            "values": raw
        })

        return tuple(v if c.minimize else -v for v, c in zip(raw, self.metrics))

    def space(self, seed: int) -> ConfigurationSpace:
        return self.bench.get_opt_space(drop_fidelity_params=True, seed=seed)
