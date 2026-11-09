"""Contract tests for every optimizer in the ``OPTIMIZERS`` registry.

Every registered optimizer is tested automatically: registering a new one
is enough to put it under these tests. Tests are selected per optimizer by
its ``single_objective`` / ``multi_objective`` class attributes.

Sections
--------
1. A fake evaluator (no YAHPO): same interface the optimizers use.
2. Contract tests, parametrized over the registry.
3. Optimizer-specific tests (behaviour unique to one method).
4. One YAHPO smoke test per optimizer (skipped without data).
"""

import math
import os
from pathlib import Path
from typing import Any

import pytest
from ConfigSpace import Configuration, ConfigurationSpace
from ConfigSpace.conditions import AndConjunction, EqualsCondition
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)

from src.evaluator import BudgetExhausted
from src.setup_cli import OPTIMIZERS

SINGLE = [name for name, cls in OPTIMIZERS.items() if cls.single_objective]
MULTI = [name for name, cls in OPTIMIZERS.items() if cls.multi_objective]

INSTANCE = "42"
BUDGET = 30

# Registry keys used by the optimizer-specific tests (section 3).
RANDOM_NAME = "rnd"
OPTUNA_FF_NAME = "optuna-FF"
SMAC_FF_NAME = "smac-FF"


# --------------------------------------------------------------------------
# 1. Fake evaluator
# --------------------------------------------------------------------------

def make_space(seed: int | None = None) -> ConfigurationSpace:
    """Small conditional space covering all YAHPO structures.

    Mirrors ``rbv2_super``: a learner selector, an instance constant,
    depth-1 learner blocks and one depth-2 ``AndConjunction``.
    """
    cs = ConfigurationSpace(seed=seed)
    learner = CategoricalHyperparameter("learner", ["a", "b"])
    task = Constant("task_id", INSTANCE)
    a_x = UniformFloatHyperparameter("a.x", 0.0, 1.0)
    a_k = UniformIntegerHyperparameter("a.k", 1, 10)
    b_y = UniformFloatHyperparameter("b.y", 1e-3, 1.0, log=True)
    b_kind = CategoricalHyperparameter("b.kind", ["p", "q"])
    b_z = UniformFloatHyperparameter("b.z", 0.0, 1.0)
    cs.add_hyperparameters([learner, task, a_x, a_k, b_y, b_kind, b_z])
    cs.add_conditions([
        EqualsCondition(a_x, learner, "a"),
        EqualsCondition(a_k, learner, "a"),
        EqualsCondition(b_y, learner, "b"),
        EqualsCondition(b_kind, learner, "b"),
        AndConjunction(
            EqualsCondition(b_z, b_kind, "p"),
            EqualsCondition(b_z, learner, "b"),
        ),
    ])
    return cs


def objectives(config: dict[str, Any]) -> tuple[float, float]:
    """Two cheap, conflicting objectives to minimize.

    The first has its unique minimum 0 at learner="a", a.x=0.3, a.k=7.
    The second rewards large a.x / small b.y, so it conflicts with the first.
    """
    if config["learner"] == "a":
        f1 = (config["a.x"] - 0.3) ** 2 + (config["a.k"] - 7) ** 2 / 100
        f2 = 1.0 - config["a.x"]
    else:
        f1 = 0.1 + (math.log10(config["b.y"]) + 1.5) ** 2 / 10
        f1 += (config["b.z"] - 0.5) ** 2 if "b.z" in config else 0.05
        f2 = config["b.y"]
    return f1, f2


class FakeEvaluator:
    """Stand-in for ``src.evaluator.Evaluator`` with no YAHPO dependency.

    Exposes the four members optimizers may use (``remaining``,
    ``evaluate``, ``space``, ``archive``) with the same semantics: cost 1
    per call, ``BudgetExhausted`` past the budget, an instance check on the
    constant, and minimization-oriented return values.
    """

    def __init__(self, budget: int = BUDGET, n_objectives: int = 1) -> None:
        self.budget = budget
        self.n_objectives = n_objectives
        self.spent = 0.0
        self.archive: list[dict[str, Any]] = []

    @property
    def remaining(self) -> float:
        return self.budget - self.spent

    def space(self, seed: int) -> ConfigurationSpace:
        return make_space(seed)

    def evaluate(self, config: dict[str, Any]) -> tuple[float, ...]:
        if config.get("task_id") != INSTANCE:
            raise ValueError(f"wrong instance: {config.get('task_id')!r}")
        if self.spent + 1.0 > self.budget + 1e-9:
            raise BudgetExhausted("budget exhausted")
        values = objectives(config)[: self.n_objectives]
        self.spent += 1.0
        self.archive.append({
            "index": len(self.archive),
            "cost": 1.0,
            "spent": self.spent,
            "config": dict(config),
            "values": values,
        })
        return values


def run(name: str, seed: int = 0, budget: int = BUDGET, n_objectives: int = 1) -> FakeEvaluator:
    """Run one fresh optimizer of registry entry ``name`` on a fake evaluator."""
    evaluator = FakeEvaluator(budget=budget, n_objectives=n_objectives)
    OPTIMIZERS[name]().optimize(evaluator, seed)
    return evaluator


# Each (optimizer, number of objectives) combination it claims to support.
CASES = [(name, 1) for name in SINGLE] + [(name, 2) for name in MULTI]
CASE_IDS = [f"{name}-{k}obj" for name, k in CASES]


# --------------------------------------------------------------------------
# 2. Contract tests (all optimizers)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("name", list(OPTIMIZERS))
def test_flags(name: str) -> None:
    """Objective-count flags are booleans and at least one is true."""
    cls = OPTIMIZERS[name]
    assert isinstance(cls.single_objective, bool)
    assert isinstance(cls.multi_objective, bool)
    assert cls.single_objective or cls.multi_objective


@pytest.mark.parametrize(("name", "n_obj"), CASES, ids=CASE_IDS)
def test_spends_exact_budget(name: str, n_obj: int) -> None:
    """Uses the whole budget and never overruns it."""
    evaluator = run(name, n_objectives=n_obj)
    assert len(evaluator.archive) == BUDGET
    assert evaluator.remaining == 0


@pytest.mark.parametrize("name", SINGLE)
@pytest.mark.parametrize("budget", [1, 3, 7])
def test_small_budgets(name: str, budget: int) -> None:
    """Budgets below a model-based optimizer's startup phase still work."""
    assert len(run(name, budget=budget).archive) == budget


@pytest.mark.parametrize(("name", "n_obj"), CASES, ids=CASE_IDS)
def test_returns_nothing(name: str, n_obj: int) -> None:
    """Results live in the evaluator's archive, not in a return value."""
    evaluator = FakeEvaluator(n_objectives=n_obj)
    assert OPTIMIZERS[name]().optimize(evaluator, 0) is None


@pytest.mark.parametrize(("name", "n_obj"), CASES, ids=CASE_IDS)
def test_configs_are_valid(name: str, n_obj: int) -> None:
    """Every proposed config is valid in the conditional space."""
    space = make_space()
    for entry in run(name, n_objectives=n_obj).archive:
        space.check_configuration(Configuration(space, values=entry["config"]))


@pytest.mark.parametrize(("name", "n_obj"), CASES, ids=CASE_IDS)
def test_same_seed_reproducible(name: str, n_obj: int) -> None:
    """Same seed gives an identical archive."""
    a = run(name, seed=3, n_objectives=n_obj).archive
    b = run(name, seed=3, n_objectives=n_obj).archive
    assert a == b


@pytest.mark.parametrize(("name", "n_obj"), CASES, ids=CASE_IDS)
def test_different_seeds_differ(name: str, n_obj: int) -> None:
    """Different seeds give different proposal sequences."""
    a = [e["config"] for e in run(name, seed=0, n_objectives=n_obj).archive]
    b = [e["config"] for e in run(name, seed=1, n_objectives=n_obj).archive]
    assert a != b


@pytest.mark.parametrize(("name", "n_obj"), CASES, ids=CASE_IDS)
def test_fresh_instance_per_run(name: str, n_obj: int) -> None:
    """Reusing one optimizer object does not leak state between runs.

    ``run_suite`` creates a fresh object per cell, but an optimizer that
    keeps state on ``self`` would silently break if that ever changed.
    """
    optimizer = OPTIMIZERS[name]()
    first = FakeEvaluator(n_objectives=n_obj)
    optimizer.optimize(first, 5)
    second = FakeEvaluator(n_objectives=n_obj)
    optimizer.optimize(second, 5)
    assert first.archive == second.archive


@pytest.mark.parametrize(("name", "n_obj"), CASES, ids=CASE_IDS)
def test_explores_both_branches(name: str, n_obj: int) -> None:
    """The top-level categorical is not stuck on one value."""
    learners = {e["config"]["learner"] for e in run(name, n_objectives=n_obj).archive}
    assert learners == {"a", "b"}


# --------------------------------------------------------------------------
# 3. Optimizer-specific tests
# --------------------------------------------------------------------------

def _best(name: str, seed: int, budget: int) -> float:
    return min(e["values"][0] for e in run(name, seed=seed, budget=budget).archive)


@pytest.mark.skipif(OPTUNA_FF_NAME not in OPTIMIZERS or RANDOM_NAME not in OPTIMIZERS,
                    reason="registry names differ")
def test_optuna_ff_beats_random_on_smooth_objective() -> None:
    """TPE should find a better incumbent than random search on average.

    Deterministic given the seeds, so it is not flaky: it either holds for
    this configuration or it does not.
    """
    seeds = range(10)
    tpe = sum(_best(OPTUNA_FF_NAME, s, 60) for s in seeds) / len(seeds)
    rs = sum(_best(RANDOM_NAME, s, 60) for s in seeds) / len(seeds)
    assert tpe < rs


@pytest.mark.skipif(OPTUNA_FF_NAME not in OPTIMIZERS, reason="registry name differs")
def test_optuna_ff_concentrates_after_startup() -> None:
    """After the 5 random startup trials, proposals improve on average."""
    early, late = [], []
    for seed in range(10):
        values = [e["values"][0] for e in run(OPTUNA_FF_NAME, seed=seed, budget=40).archive]
        early.append(sum(values[:5]) / 5)
        late.append(sum(values[-10:]) / 10)
    assert sum(late) / len(late) < sum(early) / len(early)


@pytest.mark.skipif(SMAC_FF_NAME not in OPTIMIZERS or RANDOM_NAME not in OPTIMIZERS,
                    reason="registry names differ")
def test_smac_ff_beats_random_on_smooth_objective() -> None:
    """The RF model should beat random search after its Sobol initial design.

    Budget 40 means floor(0.25 * 40) = 10 Sobol points, then 30 model-based
    proposals. Fewer seeds than the optuna test: SMAC refits its forest
    after every evaluation, which is slow.
    """
    seeds = range(5)
    smac = sum(_best(SMAC_FF_NAME, s, 40) for s in seeds) / len(seeds)
    rs = sum(_best(RANDOM_NAME, s, 40) for s in seeds) / len(seeds)
    assert smac < rs


@pytest.mark.skipif(SMAC_FF_NAME not in OPTIMIZERS, reason="registry name differs")
def test_smac_ff_leaves_no_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """SMAC's run logs go to a temporary directory that is removed afterwards.

    Without it, every cell would write ``smac3_output/`` into the working
    directory.
    """
    import glob
    import tempfile

    pattern = os.path.join(tempfile.gettempdir(), "smac_*")
    before = set(glob.glob(pattern))
    monkeypatch.chdir(tmp_path)

    run(SMAC_FF_NAME, budget=8)

    assert list(tmp_path.iterdir()) == []
    assert set(glob.glob(pattern)) == before


# --------------------------------------------------------------------------
# 4. YAHPO smoke test (skipped without data)
# --------------------------------------------------------------------------

DATA_PATH = Path(os.environ.get("STRATA_DATA_PATH", "../yahpo_data"))


@pytest.mark.skipif(not DATA_PATH.exists(), reason="YAHPO data not available")
@pytest.mark.parametrize("name", SINGLE)
def test_yahpo_smoke(name: str, tmp_path: Path) -> None:
    """A tiny lcbench run through the real Evaluator.

    Adapt the CLI arguments if your argument names or defaults differ.
    """
    from yahpo_gym import BenchmarkSet, local_config

    from src.evaluator import Evaluator
    from src.setup_cli import parse_args
    from src.suite import resolve_suite

    local_config.init_config()
    local_config.set_data_path(str(DATA_PATH))
    args = parse_args([
        "--scenario", "lcbench",
        "--instances", "3945",
        "--objectives", "accuracy",
        "--optimizers", name,
        "--budget-size", "8",
        "--out-path", str(tmp_path / "out"),
        "--data-path", str(DATA_PATH),
    ])
    suite = resolve_suite(args)
    task = suite.tasks[0]
    evaluator = Evaluator(BenchmarkSet(task.scenario), task, suite.scenarios[task.scenario])

    OPTIMIZERS[name]().optimize(evaluator, 0)

    assert len(evaluator.archive) == 8
    assert all(len(entry["values"]) == 1 for entry in evaluator.archive)