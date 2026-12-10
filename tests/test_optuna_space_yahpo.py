"""Integration tests for ``optimizers.optuna_space`` against YAHPO Gym spaces.

Skipped when the YAHPO data directory is not available. Align the data
path and skip logic with ``tests/test_suite_yahpo.py``.
"""

import os
from pathlib import Path

import optuna
import pytest
from ConfigSpace import Configuration
from yahpo_gym import BenchmarkSet, local_config

from optimizers.optuna_space import sample_config

DATA_PATH = Path(os.environ.get("STRATA_DATA_PATH", "../yahpo_data"))

# Hard-coded because parametrize runs at import time, before YAHPO is
# configured. All 14 YAHPO Gym v1 scenarios.
SCENARIOS = (
    "lcbench",
    "nb301",
    "rbv2_svm",
    "rbv2_ranger",
    "rbv2_rpart",
    "rbv2_glmnet",
    "rbv2_xgboost",
    "rbv2_aknn",
    "rbv2_super",
    "iaml_ranger",
    "iaml_rpart",
    "iaml_glmnet",
    "iaml_xgboost",
    "iaml_super",
)

pytestmark = pytest.mark.skipif(not DATA_PATH.exists(), reason="YAHPO data not available")

optuna.logging.set_verbosity(optuna.logging.WARNING)


@pytest.fixture(scope="module", autouse=True)
def yahpo_config() -> None:
    """Point YAHPO Gym at the local data directory."""
    local_config.init_config()
    local_config.set_data_path(str(DATA_PATH))


def opt_space(scenario: str):
    """Return the fidelity-free search space of the scenario's first instance."""
    bench = BenchmarkSet(scenario)
    bench.set_instance(bench.instances[0])
    return bench, bench.get_opt_space(drop_fidelity_params=True)


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_parents_precede_children(scenario: str) -> None:
    """Every direct parent appears before its child in get_hyperparameters()."""
    _, space = opt_space(scenario)
    position = {hp.name: i for i, hp in enumerate(space.get_hyperparameters())}
    for hp in space.get_hyperparameters():
        for parent in space.get_parents_of(hp.name):
            assert position[parent.name] < position[hp.name], (
                f"{scenario}: parent {parent.name!r} listed after child {hp.name!r}"
            )


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_sampled_configs_are_valid(scenario: str) -> None:
    """TPE-sampled configurations are valid in every YAHPO search space."""
    _, space = opt_space(scenario)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    for _ in range(25):
        config = sample_config(study.ask(), space)
        space.check_configuration(Configuration(space, values=config))


def test_lcbench_config_evaluates() -> None:
    """A sampled lcbench config carries the instance and is accepted by YAHPO."""
    bench, space = opt_space("lcbench")
    config = sample_config(optuna.create_study().ask(), space)

    instance_param = bench.config.instance_names
    assert config[instance_param] == bench.instances[0]

    fidelity = {hp.name: hp.upper for hp in bench.get_fidelity_space().get_hyperparameters()}
    result = bench.objective_function({**config, **fidelity})[0]
    assert "val_accuracy" in result
