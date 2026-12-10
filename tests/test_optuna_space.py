"""Unit tests for ``optimizers.optuna_space`` on hand-built search spaces.

These tests need neither YAHPO Gym nor its data. The conditional spaces
mirror the structures found in YAHPO Gym: ``rbv2_svm`` (one level of
``EqualsCondition``) and ``rbv2_super`` (a learner selector plus nested
``AndConjunction`` conditions).
"""

from typing import Any

import optuna
import pytest
from ConfigSpace import Configuration, ConfigurationSpace
from ConfigSpace.conditions import AndConjunction, EqualsCondition, OrConjunction
from ConfigSpace.forbidden import ForbiddenEqualsClause
from ConfigSpace.hyperparameters import (
    CategoricalHyperparameter,
    Constant,
    OrdinalHyperparameter,
    UniformFloatHyperparameter,
    UniformIntegerHyperparameter,
)

from optimizers.optuna_space import sample_config, suggest_value

N_ASKS = 200

optuna.logging.set_verbosity(optuna.logging.WARNING)


# --------------------------------------------------------------------------
# Helpers and fixtures
# --------------------------------------------------------------------------


def make_study(seed: int = 0) -> optuna.Study:
    """Create a seeded single-objective TPE study."""
    return optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))


def draw(space: ConfigurationSpace, n: int = N_ASKS, seed: int = 0) -> list[dict[str, Any]]:
    """Sample ``n`` configurations from ``space`` through fresh trials."""
    study = make_study(seed)
    return [sample_config(study.ask(), space) for _ in range(n)]


@pytest.fixture
def flat_space() -> ConfigurationSpace:
    """Unconditional space with every supported type (lcbench-like)."""
    cs = ConfigurationSpace()
    cs.add_hyperparameters(
        [
            UniformFloatHyperparameter("lr", 1e-4, 1e-1, log=True),
            UniformFloatHyperparameter("dropout", 0.0, 1.0),
            UniformIntegerHyperparameter("batch_size", 16, 512, log=True),
            UniformIntegerHyperparameter("num_layers", 1, 5),
            CategoricalHyperparameter("act", ["relu", "tanh"]),
            Constant("task_id", "3945"),
        ]
    )
    return cs


@pytest.fixture
def svm_space() -> ConfigurationSpace:
    """One-level conditional space (rbv2_svm-like)."""
    cs = ConfigurationSpace()
    kernel = CategoricalHyperparameter("kernel", ["linear", "polynomial", "radial"])
    degree = UniformIntegerHyperparameter("degree", 2, 5)
    gamma = UniformFloatHyperparameter("gamma", 1e-4, 1e3, log=True)
    cs.add_hyperparameters([kernel, degree, gamma])
    cs.add_conditions(
        [
            EqualsCondition(degree, kernel, "polynomial"),
            EqualsCondition(gamma, kernel, "radial"),
        ]
    )
    return cs


@pytest.fixture
def super_space() -> ConfigurationSpace:
    """Two-level conditional space with AndConjunction (rbv2_super-like)."""
    cs = ConfigurationSpace()
    learner = CategoricalHyperparameter("learner_id", ["svm", "ranger"])
    task = Constant("task_id", "3")
    kernel = CategoricalHyperparameter("svm.kernel", ["linear", "polynomial", "radial"])
    cost = UniformFloatHyperparameter("svm.cost", 1e-4, 1e3, log=True)
    degree = UniformIntegerHyperparameter("svm.degree", 2, 5)
    trees = UniformIntegerHyperparameter("ranger.num.trees", 1, 2000)
    cs.add_hyperparameters([learner, task, kernel, cost, degree, trees])
    cs.add_conditions(
        [
            EqualsCondition(kernel, learner, "svm"),
            EqualsCondition(cost, learner, "svm"),
            EqualsCondition(trees, learner, "ranger"),
            AndConjunction(
                EqualsCondition(degree, kernel, "polynomial"),
                EqualsCondition(degree, learner, "svm"),
            ),
        ]
    )
    return cs


# --------------------------------------------------------------------------
# suggest_value
# --------------------------------------------------------------------------


def test_types_and_bounds(flat_space: ConfigurationSpace) -> None:
    """Every value has the right Python type and lies in its domain."""
    for config in draw(flat_space):
        for hp in flat_space.get_hyperparameters():
            value = config[hp.name]
            if isinstance(hp, UniformIntegerHyperparameter):
                assert type(value) is int
                assert hp.lower <= value <= hp.upper
            elif isinstance(hp, UniformFloatHyperparameter):
                assert isinstance(value, float)
                assert hp.lower <= value <= hp.upper
            elif isinstance(hp, CategoricalHyperparameter):
                assert value in hp.choices
            elif isinstance(hp, Constant):
                assert value == hp.value


def test_constant_is_not_suggested(flat_space: ConfigurationSpace) -> None:
    """Constants are returned as-is and never reach the Optuna trial."""
    trial = make_study().ask()
    config = sample_config(trial, flat_space)
    assert config["task_id"] == "3945"
    assert "task_id" not in trial.params


def test_quantized_hyperparameter_raises() -> None:
    """Quantized numerical hyperparameters are rejected."""
    hp = UniformFloatHyperparameter("x", 0.0, 1.0, q=0.5)
    with pytest.raises(ValueError):
        suggest_value(make_study().ask(), hp)


def test_unsupported_type_raises() -> None:
    """Hyperparameter classes outside the supported four are rejected."""
    hp = OrdinalHyperparameter("size", ["S", "M", "L"])
    with pytest.raises(TypeError):
        suggest_value(make_study().ask(), hp)


# --------------------------------------------------------------------------
# sample_config: conditional structure
# --------------------------------------------------------------------------


def test_flat_space_samples_everything(flat_space: ConfigurationSpace) -> None:
    """In an unconditional space every hyperparameter is always present."""
    names = set(flat_space.get_hyperparameter_names())
    for config in draw(flat_space, n=20):
        assert set(config) == names


def test_one_level_conditions(svm_space: ConfigurationSpace) -> None:
    """``degree``/``gamma`` are present iff their kernel is selected."""
    configs = draw(svm_space)
    for config in configs:
        assert ("degree" in config) == (config["kernel"] == "polynomial")
        assert ("gamma" in config) == (config["kernel"] == "radial")
    # Every branch was actually exercised, so the test is not vacuous.
    assert {c["kernel"] for c in configs} == {"linear", "polynomial", "radial"}


def test_nested_conditions(super_space: ConfigurationSpace) -> None:
    """Learner blocks switch on/off, and ``svm.degree`` needs both parents."""
    configs = draw(super_space)
    for config in configs:
        is_svm = config["learner_id"] == "svm"
        assert ("svm.kernel" in config) == is_svm
        assert ("svm.cost" in config) == is_svm
        assert ("ranger.num.trees" in config) == (not is_svm)
        expect_degree = is_svm and config["svm.kernel"] == "polynomial"
        assert ("svm.degree" in config) == expect_degree
    # The depth-2 hyperparameter was active at least once and inactive at
    # least once while its depth-1 parent was active.
    svm_configs = [c for c in configs if c["learner_id"] == "svm"]
    assert any("svm.degree" in c for c in svm_configs)
    assert any("svm.degree" not in c for c in svm_configs)


@pytest.mark.parametrize("space_name", ["flat_space", "svm_space", "super_space"])
def test_configs_are_valid(space_name: str, request: pytest.FixtureRequest) -> None:
    """Every sampled dict is a valid configuration according to ConfigSpace."""
    space = request.getfixturevalue(space_name)
    for config in draw(space, n=50):
        space.check_configuration(Configuration(space, values=config))


def test_inactive_hyperparameters_never_reach_trial(super_space: ConfigurationSpace) -> None:
    """Optuna only records hyperparameters that were active in that trial."""
    study = make_study()
    for _ in range(50):
        trial = study.ask()
        config = sample_config(trial, super_space)
        non_constant = {k for k in config if k != "task_id"}
        assert set(trial.params) == non_constant


def test_same_seed_same_configs(super_space: ConfigurationSpace) -> None:
    """Sampling is reproducible for a fixed sampler seed."""
    assert draw(super_space, n=30, seed=7) == draw(super_space, n=30, seed=7)


# --------------------------------------------------------------------------
# sample_config: rejected structures
# --------------------------------------------------------------------------


def test_forbidden_clauses_raise(svm_space: ConfigurationSpace) -> None:
    """Spaces with forbidden clauses are rejected."""
    # Must not forbid the default value ("linear"), or ConfigSpace refuses
    # the clause itself.
    svm_space.add_forbidden_clause(
        ForbiddenEqualsClause(svm_space.get_hyperparameter("kernel"), "radial")
    )
    with pytest.raises(ValueError):
        sample_config(make_study().ask(), svm_space)


def test_or_conjunction_raises() -> None:
    """OrConjunction conditions are rejected (only AND semantics supported)."""
    cs = ConfigurationSpace()
    a = CategoricalHyperparameter("a", ["x", "y", "z"])
    b = UniformFloatHyperparameter("b", 0.0, 1.0)
    cs.add_hyperparameters([a, b])
    cs.add_condition(OrConjunction(EqualsCondition(b, a, "x"), EqualsCondition(b, a, "y")))
    # `a` is always sampled, so `b`'s conditions are inspected on every trial.
    with pytest.raises(ValueError):
        sample_config(make_study().ask(), cs)
