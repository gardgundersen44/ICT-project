"""Contract tests for every optimizer in the ``OPTIMIZERS`` registry.

Every registered optimizer is tested automatically: registering a new one
is enough to put it under these tests. Tests are selected per optimizer by
its class attributes:

- ``single_objective`` / ``multi_objective``: which objective counts it supports;
- ``multi_fidelity``: whether it passes a ``fidelity`` to ``evaluate``;
- ``supports_conditionals`` (optional, default ``True``): whether it can
  search a conditional space. Optimizers that cannot (e.g. Syne Tune's
  BOHB this semester) are tested on a flat space instead;
- ``cost_scale`` (optional, default ``1.0``): multiplier on every call's
  cost (Random x4: 0.25), passed to the evaluator as ``run_job`` does.

Sections
--------
1. A fake evaluator (no YAHPO): same interface the optimizers use.
2. Contract tests, parametrized over the registry.
3. Multi-fidelity contract tests.
4. Optimizer-specific tests (behaviour unique to one method).
5. YAHPO smoke tests, single- and multi-objective (skipped without data).

Slow tests are marked ``@pytest.mark.slow`` and deselected by default
(see ``[tool.pytest.ini_options]`` in ``pyproject.toml``); run them with
``pytest -m slow``, or everything with ``pytest -m ""``.
"""

import json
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

from src.evaluator import BUDGET_TOL, BudgetExhausted
from src.setup_cli import OPTIMIZERS

SINGLE = [name for name, cls in OPTIMIZERS.items() if cls.single_objective]
MULTI = [name for name, cls in OPTIMIZERS.items() if cls.multi_objective]
MF = [name for name, cls in OPTIMIZERS.items() if cls.multi_fidelity]
FF = [name for name, cls in OPTIMIZERS.items() if not cls.multi_fidelity]

INSTANCE = "42"
BUDGET = 30

# Fake fidelity, shaped like lcbench's epoch.
FIDELITY = "epoch"
Z_MIN, Z_MAX = 1, 52
# Hyperband rungs for z_max = 52, eta = 3, rounded: 52 * 3**-k → {2, 6, 17, 52}.
RUNGS = {2, 6, 17, 52}
# Low fidelity looks worse by up to this much, so rankings are preserved.
FIDELITY_BIAS = 0.5

# Registry keys used by the optimizer-specific tests (section 4).
RANDOM_NAME = "rnd"
RANDOM_X4_NAME = "rnd-x4"
OPTUNA_FF_NAME = "optuna-FF"
SMAC_FF_NAME = "smac-FF"
NSGA2_NAME = "optuna-NSGA2"
MOTPE_NAME = "optuna-MOTPE"
PAREGO_NAME = "smac-ParEGO"


def conditional(name: str) -> bool:
    """Whether optimizer ``name`` is tested on the conditional space."""
    return getattr(OPTIMIZERS[name], "supports_conditionals", True)


def cost_scale(name: str) -> float:
    """Cost multiplier the real ``run_job`` passes to the Evaluator for ``name``."""
    return float(getattr(OPTIMIZERS[name], "cost_scale", 1.0))


def supported_n_obj(name: str) -> int:
    """An objective count the optimizer supports (1 if it can, else 2)."""
    return 1 if OPTIMIZERS[name].single_objective else 2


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
    cs.add_conditions(
        [
            EqualsCondition(a_x, learner, "a"),
            EqualsCondition(a_k, learner, "a"),
            EqualsCondition(b_y, learner, "b"),
            EqualsCondition(b_kind, learner, "b"),
            AndConjunction(
                EqualsCondition(b_z, b_kind, "p"),
                EqualsCondition(b_z, learner, "b"),
            ),
        ]
    )
    return cs


def make_flat_space(seed: int | None = None) -> ConfigurationSpace:
    """Unconditional space with the same type mixture as lcbench and more.

    ``learner`` is a constant ``"a"``, so ``objectives`` takes the
    ``a`` branch; ``a.kind`` and ``a.lr`` are inert but exercise the
    categorical and log-float conversions.
    """
    cs = ConfigurationSpace(seed=seed)
    cs.add_hyperparameters(
        [
            Constant("learner", "a"),
            Constant("task_id", INSTANCE),
            UniformFloatHyperparameter("a.x", 0.0, 1.0),
            UniformIntegerHyperparameter("a.units", 64, 1024, log=True),
            UniformIntegerHyperparameter("a.k", 1, 10),
            UniformFloatHyperparameter("a.lr", 1e-4, 1e-1, log=True),
            CategoricalHyperparameter("a.kind", ["p", "q"]),
        ]
    )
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

    Same public interface and semantics as the real one: an integer
    fidelity ``epoch`` in [1, 52], rounding half to even, cost
    ``cost_scale * z / 52`` per call, ``can_afford``, ``BudgetExhausted`` at
    the first overshoot (and on every call after it), an instance check on
    the constant, ``n_objectives``, and minimization-oriented return values.
    """

    fidelity_name = FIDELITY
    z_min = Z_MIN
    z_max = Z_MAX
    fidelity_is_int = True

    def __init__(
        self,
        budget: float = BUDGET,
        n_objectives: int = 1,
        conditional: bool = True,
        cost_scale: float = 1.0,
    ) -> None:
        self.budget = budget
        self.n_objectives = n_objectives
        self.conditional = conditional
        self.cost_scale = cost_scale
        self.fixed_fidelity: dict[str, Any] = {}
        self.spent = 0.0
        self.exhausted = False
        self.archive: list[dict[str, Any]] = []

    @property
    def remaining(self) -> float:
        return self.budget - self.spent

    def space(self, seed: int) -> ConfigurationSpace:
        return make_space(seed) if self.conditional else make_flat_space(seed)

    def _resolve(self, fidelity: float | None) -> tuple[int, float]:
        if fidelity is None:
            z = Z_MAX
        else:
            if not math.isfinite(fidelity):
                raise ValueError(f"Fidelity must be finite, got {fidelity!r}.")
            z = int(round(fidelity))
            if not Z_MIN <= z <= Z_MAX:
                raise ValueError(f"Fidelity {fidelity!r} resolved to {z} is out of bounds.")
        return z, self.cost_scale * z / Z_MAX

    def can_afford(self, fidelity: float | None = None) -> bool:
        if self.exhausted:
            return False
        _, cost = self._resolve(fidelity)
        return self.spent + cost <= self.budget + BUDGET_TOL

    def evaluate(self, config: dict[str, Any], fidelity: float | None = None) -> tuple[float, ...]:
        if self.exhausted:
            raise BudgetExhausted("Budget already exhausted.")
        if config.get("task_id") != INSTANCE:
            raise ValueError(f"wrong instance: {config.get('task_id')!r}")
        if FIDELITY in config:
            raise ValueError(f"Config contains fidelity parameter(s) {[FIDELITY]}")
        z, cost = self._resolve(fidelity)
        if not self.can_afford(fidelity):
            self.exhausted = True
            raise BudgetExhausted("budget exhausted")
        f = objectives(config)[: self.n_objectives]
        # Lower fidelity is uniformly worse on the first objective: rank-preserving.
        values = (f[0] + FIDELITY_BIAS * (1 - z / Z_MAX), *f[1:])
        self.spent += cost
        self.archive.append(
            {
                "index": len(self.archive),
                "fidelity": z,
                "cost": cost,
                "spent": self.spent,
                "config": dict(config),
                "values": values,
            }
        )
        return values


def make_fake(name: str, budget: float = BUDGET, n_objectives: int = 1) -> FakeEvaluator:
    """Fake evaluator configured for optimizer ``name``, as ``run_job`` would."""
    return FakeEvaluator(
        budget=budget,
        n_objectives=n_objectives,
        conditional=conditional(name),
        cost_scale=cost_scale(name),
    )


def run(name: str, seed: int = 0, budget: float = BUDGET, n_objectives: int = 1) -> FakeEvaluator:
    """Run one fresh optimizer of registry entry ``name`` on a fake evaluator."""
    evaluator = make_fake(name, budget=budget, n_objectives=n_objectives)
    OPTIMIZERS[name]().optimize(evaluator, seed)
    return evaluator


def assert_budget_used(name: str, evaluator: FakeEvaluator, budget: float) -> None:
    """Full-fidelity: exactly ``budget / cost_scale`` calls. Multi-fidelity: less
    than one full evaluation left over, and never overrun."""
    assert evaluator.remaining >= -BUDGET_TOL
    if OPTIMIZERS[name].multi_fidelity:
        assert evaluator.remaining < 1.0
    else:
        assert len(evaluator.archive) == round(budget / cost_scale(name))
        assert evaluator.remaining == pytest.approx(0.0, abs=BUDGET_TOL)


# Each (optimizer, number of objectives) combination it claims to support.
CASES = [(name, 1) for name in SINGLE] + [(name, 2) for name in MULTI]
CASE_IDS = [f"{name}-{k}obj" for name, k in CASES]
COND_CASES = [(n, k) for n, k in CASES if conditional(n)]
COND_IDS = [f"{n}-{k}obj" for n, k in COND_CASES]


# --------------------------------------------------------------------------
# 2. Contract tests (all optimizers)
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", list(OPTIMIZERS))
def test_flags(name: str) -> None:
    """Capability flags are booleans, at least one objective flag is true,
    and an optional cost scale lies in (0, 1]."""
    cls = OPTIMIZERS[name]
    assert isinstance(cls.single_objective, bool)
    assert isinstance(cls.multi_objective, bool)
    assert isinstance(cls.multi_fidelity, bool)
    assert isinstance(getattr(cls, "supports_conditionals", True), bool)
    assert cls.single_objective or cls.multi_objective
    scale = getattr(cls, "cost_scale", 1.0)
    assert isinstance(scale, float) and 0 < scale <= 1


@pytest.mark.parametrize(("name", "n_obj"), CASES, ids=CASE_IDS)
def test_spends_budget(name: str, n_obj: int) -> None:
    """Uses the budget up and never overruns it."""
    assert_budget_used(name, run(name, n_objectives=n_obj), BUDGET)


@pytest.mark.parametrize("name", SINGLE)
@pytest.mark.parametrize("budget", [1, 3, 7])
def test_small_budgets(name: str, budget: int) -> None:
    """Budgets below a startup phase or a first Hyperband bracket still work."""
    assert_budget_used(name, run(name, budget=budget), budget)


@pytest.mark.parametrize("name", MULTI)
@pytest.mark.parametrize("budget", [1, 3, 7])
def test_small_budgets_multi_objective(name: str, budget: int) -> None:
    """Budgets below NSGA-II's first generation or TPE's startup still work."""
    assert_budget_used(name, run(name, budget=budget, n_objectives=2), budget)


@pytest.mark.parametrize(("name", "n_obj"), CASES, ids=CASE_IDS)
def test_returns_nothing(name: str, n_obj: int) -> None:
    """Results live in the evaluator's archive, not in a return value."""
    evaluator = make_fake(name, n_objectives=n_obj)
    assert OPTIMIZERS[name]().optimize(evaluator, 0) is None


@pytest.mark.parametrize(("name", "n_obj"), CASES, ids=CASE_IDS)
def test_configs_are_valid(name: str, n_obj: int) -> None:
    """Every proposed config is valid in the space it was given."""
    space = make_space() if conditional(name) else make_flat_space()
    for entry in run(name, n_objectives=n_obj).archive:
        space.check_configuration(Configuration(space, values=entry["config"]))


@pytest.mark.parametrize(("name", "n_obj"), CASES, ids=CASE_IDS)
def test_values_have_one_entry_per_objective(name: str, n_obj: int) -> None:
    """Every archived evaluation carries exactly ``n_obj`` values."""
    assert all(len(e["values"]) == n_obj for e in run(name, n_objectives=n_obj).archive)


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
    first = make_fake(name, n_objectives=n_obj)
    optimizer.optimize(first, 5)
    second = make_fake(name, n_objectives=n_obj)
    optimizer.optimize(second, 5)
    assert first.archive == second.archive


@pytest.mark.parametrize(("name", "n_obj"), COND_CASES, ids=COND_IDS)
def test_explores_both_branches(name: str, n_obj: int) -> None:
    """The top-level categorical is not stuck on one value."""
    learners = {e["config"]["learner"] for e in run(name, n_objectives=n_obj).archive}
    assert learners == {"a", "b"}


@pytest.mark.parametrize("name", FF)
def test_full_fidelity_optimizers_use_full_fidelity(name: str) -> None:
    """Full-fidelity optimizers never pass a fidelity: every call is epoch 52,
    charged ``cost_scale`` (1 except for Random x4)."""
    archive = run(name, n_objectives=supported_n_obj(name)).archive
    assert {e["fidelity"] for e in archive} == {Z_MAX}
    assert {e["cost"] for e in archive} == {cost_scale(name)}


@pytest.mark.parametrize("key", sorted(OPTIMIZERS))
def test_settings_are_json_serializable(key: str) -> None:
    """``settings`` is a non-empty dict that survives the JSON round trip used by write_result."""
    settings = OPTIMIZERS[key]().settings
    assert isinstance(settings, dict) and settings
    assert all(isinstance(k, str) for k in settings)
    restored = json.loads(json.dumps(settings))  # TypeError on classes, sets, etc.
    assert set(restored) == set(settings)


@pytest.mark.parametrize("key", sorted(OPTIMIZERS))
def test_settings_identical_across_instances(key: str) -> None:
    """Two fresh instances report the same settings (no per-instance or random state)."""
    assert OPTIMIZERS[key]().settings == OPTIMIZERS[key]().settings


# --------------------------------------------------------------------------
# 3. Multi-fidelity contract tests
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", MF)
def test_mf_runs_until_exhausted(name: str) -> None:
    """The wrapper keeps going until the evaluator refuses a call."""
    assert run(name).exhausted


@pytest.mark.parametrize("name", MF)
def test_mf_uses_low_fidelities(name: str) -> None:
    """A multi-fidelity method must actually evaluate below z_max."""
    assert min(e["fidelity"] for e in run(name).archive) < Z_MAX


@pytest.mark.parametrize("name", MF)
def test_mf_reaches_full_fidelity(name: str) -> None:
    """Budget 30 is several brackets: some configs must be promoted to 52."""
    assert Z_MAX in {e["fidelity"] for e in run(name).archive}


@pytest.mark.parametrize("name", MF)
def test_mf_fidelities_on_shared_rungs(name: str) -> None:
    """All methods use the same eta = 3 rungs counted down from z_max.

    Libraries that count up from the minimum (e.g. 1, 3, 9, 27, 52) fail
    here; their rung levels must be set to match.
    """
    assert {e["fidelity"] for e in run(name).archive} <= RUNGS


@pytest.mark.parametrize("name", MF)
def test_mf_more_evaluations_than_full_budget(name: str) -> None:
    """Cheap low-fidelity calls let a multi-fidelity method make more calls."""
    assert len(run(name).archive) > BUDGET


# --------------------------------------------------------------------------
# 4. Optimizer-specific tests
# --------------------------------------------------------------------------


def _best(name: str, seed: int, budget: int) -> float:
    return min(e["values"][0] for e in run(name, seed=seed, budget=budget).archive)


# --- Optuna TPE (single-objective) ---


@pytest.mark.skipif(
    OPTUNA_FF_NAME not in OPTIMIZERS or RANDOM_NAME not in OPTIMIZERS,
    reason="registry names differ",
)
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


# --- SMAC (single-objective) ---


@pytest.mark.slow
@pytest.mark.skipif(
    SMAC_FF_NAME not in OPTIMIZERS or RANDOM_NAME not in OPTIMIZERS, reason="registry names differ"
)
def test_smac_ff_beats_random_on_smooth_objective() -> None:
    """The RF model should beat random search after its Sobol initial design.

    Budget 40 means floor(0.25 * 40) = 10 Sobol points, then 30 model-based
    proposals. Fewer seeds than the optuna test: SMAC refits its forest
    after every evaluation, which is slow. Marked slow: deselected by
    default, run with ``pytest -m slow``.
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


# --- Random x4 ---


@pytest.mark.skipif(
    RANDOM_X4_NAME not in OPTIMIZERS or RANDOM_NAME not in OPTIMIZERS,
    reason="registry names differ",
)
def test_random_x4_makes_four_times_the_calls() -> None:
    """Same budget, cost 1/4 per call: 4x the evaluations of plain random search."""
    assert len(run(RANDOM_X4_NAME).archive) == 4 * len(run(RANDOM_NAME).archive)


@pytest.mark.skipif(
    RANDOM_X4_NAME not in OPTIMIZERS or RANDOM_NAME not in OPTIMIZERS,
    reason="registry names differ",
)
def test_random_x4_extends_random_with_same_seed() -> None:
    """Same sampler and seed: Random x4's first B configs are exactly Random's."""
    rnd = [e["config"] for e in run(RANDOM_NAME, seed=2).archive]
    x4 = [e["config"] for e in run(RANDOM_X4_NAME, seed=2).archive]
    assert x4[: len(rnd)] == rnd


@pytest.mark.skipif(RANDOM_X4_NAME not in OPTIMIZERS, reason="registry name differs")
def test_random_x4_settings_record_scale() -> None:
    assert OPTIMIZERS[RANDOM_X4_NAME]().settings["cost_scale"] == 0.25


# --- NSGA-II ---


@pytest.mark.skipif(NSGA2_NAME not in OPTIMIZERS, reason="registry name differs")
def test_nsga2_settings() -> None:
    """Population 20 (close to YAHPO's MIES, mu = 21), other operators at Optuna's defaults."""
    settings = OPTIMIZERS[NSGA2_NAME]().settings
    assert settings["population_size"] == 20
    assert settings["crossover_prob"] == 0.9
    assert settings["swapping_prob"] == 0.5


@pytest.mark.skipif(NSGA2_NAME not in OPTIMIZERS, reason="registry name differs")
def test_nsga2_offspring_inherit_parent_values() -> None:
    """On a flat space (like lcbench), children reuse parent values: crossover is active.

    Random sampling essentially never reproduces a float to 1e-9, so a child
    value that matches a first-generation value can only come from crossover.
    Flat space on purpose: Optuna's NSGA-II crosses over only the intersection
    search space (parameters present in every trial); conditional parameters
    are sampled independently, so on a conditional space nothing is inherited.
    """
    evaluator = FakeEvaluator(budget=60, n_objectives=2, conditional=False)
    OPTIMIZERS[NSGA2_NAME]().optimize(evaluator, 0)
    first, later = evaluator.archive[:20], evaluator.archive[20:]
    assert len(later) == 40
    params = ("a.x", "a.lr")
    parents = {p: [e["config"][p] for e in first] for p in params}

    def inherited(entry: dict[str, Any]) -> bool:
        return any(
            math.isclose(entry["config"][p], v, rel_tol=1e-9, abs_tol=1e-12)
            for p in params
            for v in parents[p]
        )

    assert sum(inherited(e) for e in later) > 0


# --- MOTPE ---


@pytest.mark.skipif(
    MOTPE_NAME not in OPTIMIZERS or OPTUNA_FF_NAME not in OPTIMIZERS, reason="registry names differ"
)
def test_motpe_matches_optuna_ff_settings() -> None:
    """MOTPE uses the same TPE settings as optuna-FF, so the two are comparable."""
    motpe = OPTIMIZERS[MOTPE_NAME]().settings
    tpe = OPTIMIZERS[OPTUNA_FF_NAME]().settings
    for key in ("sampler", "n_startup_trials", "multivariate", "constant_liar"):
        assert motpe[key] == tpe[key]


# --------------------------------------------------------------------------
# 5. YAHPO smoke tests (skipped without data)
# --------------------------------------------------------------------------

DATA_PATH = Path(os.environ.get("STRATA_DATA_PATH", "../yahpo_data"))


def _real_evaluator(name: str, objectives: list[str], budget: int, tmp_path: Path):
    """A real Evaluator on lcbench 3945, built as ``run_job`` builds it.

    Adapt the CLI arguments if your argument names or defaults differ.
    """
    from yahpo_gym import BenchmarkSet, local_config

    from src.evaluator import Evaluator
    from src.setup_cli import parse_args
    from src.suite import resolve_suite

    local_config.init_config()
    local_config.set_data_path(str(DATA_PATH))
    args = parse_args(
        [
            "--scenario",
            "lcbench",
            "--instances",
            "3945",
            "--objectives",
            *objectives,
            "--optimizers",
            name,
            "--budget-size",
            str(budget),
            "--out-path",
            str(tmp_path / "out"),
            "--data-path",
            str(DATA_PATH),
        ]
    )
    suite = resolve_suite(args)
    task = suite.tasks[0]
    return Evaluator(
        BenchmarkSet(task.scenario),
        task,
        suite.scenarios[task.scenario],
        cost_scale=cost_scale(name),
    )


@pytest.mark.skipif(not DATA_PATH.exists(), reason="YAHPO data not available")
@pytest.mark.parametrize("name", SINGLE)
def test_yahpo_smoke(name: str, tmp_path: Path) -> None:
    """A tiny single-objective lcbench run through the real Evaluator."""
    evaluator = _real_evaluator(name, ["accuracy"], 8, tmp_path)
    OPTIMIZERS[name]().optimize(evaluator, 0)
    assert_budget_used(name, evaluator, 8)
    assert all(len(entry["values"]) == 1 for entry in evaluator.archive)


@pytest.mark.skipif(not DATA_PATH.exists(), reason="YAHPO data not available")
@pytest.mark.parametrize("name", MULTI)
def test_yahpo_smoke_multi_objective(name: str, tmp_path: Path) -> None:
    """A tiny two-objective lcbench run (accuracy + cross-entropy) through the real Evaluator."""
    evaluator = _real_evaluator(name, ["accuracy", "logloss"], 8, tmp_path)
    assert evaluator.n_objectives == 2
    OPTIMIZERS[name]().optimize(evaluator, 0)
    assert_budget_used(name, evaluator, 8)
    assert all(len(entry["values"]) == 2 for entry in evaluator.archive)


@pytest.mark.skipif(PAREGO_NAME not in OPTIMIZERS, reason="registry name differs")
def test_parego_leaves_no_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Like smac-FF: SMAC's run logs go to a removed temporary directory."""
    import glob
    import tempfile

    pattern = os.path.join(tempfile.gettempdir(), "smac_*")
    before = set(glob.glob(pattern))
    monkeypatch.chdir(tmp_path)

    run(PAREGO_NAME, budget=8, n_objectives=2)

    assert list(tmp_path.iterdir()) == []
    assert set(glob.glob(pattern)) == before


@pytest.mark.skipif(
    PAREGO_NAME not in OPTIMIZERS or SMAC_FF_NAME not in OPTIMIZERS, reason="registry names differ"
)
def test_parego_matches_smac_ff_settings() -> None:
    """Same facade, intensifier and retraining as smac-FF; only the scalarization differs."""
    parego = OPTIMIZERS[PAREGO_NAME]().settings
    ff = OPTIMIZERS[SMAC_FF_NAME]().settings
    for key in ("facade", "deterministic", "max_config_calls", "retrain_after", "initial_design"):
        assert parego[key] == ff[key]
