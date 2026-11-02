"""Tests for the YAHPO-dependent level-3 code in ``src/suite.py`` and
``src/objectives.py``.

These tests need the YAHPO Gym surrogate data. They use the data folder
given by the environment variable ``STRATA_DATA_PATH``, or otherwise the
project default ``DATA_DIR`` (``../yahpo_data``). If the folder does not
exist, every test in this file is skipped, so the rest of the test suite
still runs on machines without the data.

Loading benchmarks takes a few seconds per scenario, so this file is
slower than the other test files.
"""

from __future__ import annotations

import os
from argparse import Namespace
from pathlib import Path

import pytest
from ConfigSpace.hyperparameters import Constant
from yahpo_gym import BenchmarkSet, list_scenarios, local_config

from src.errors import SuiteError
from src.objectives import OBJECTIVES, Column, family, resolve_objectives
from src.setup_cli import DATA_DIR
from src.suite import resolve_suite, yahpo_budget

DATA_PATH = Path(os.environ.get("STRATA_DATA_PATH", DATA_DIR)).resolve()

pytestmark = pytest.mark.skipif(
    not DATA_PATH.is_dir(),
    reason=f"YAHPO data not found at {DATA_PATH}",
)


@pytest.fixture(scope="module", autouse=True)
def configure_yahpo() -> None:
    """Point YAHPO Gym at the data folder once for this test module."""
    local_config.init_config()
    local_config.set_data_path(DATA_PATH)


@pytest.fixture(scope="module")
def y_names() -> dict[str, list[str]]:
    """Map every YAHPO scenario to the result columns it offers."""
    return {name: list(BenchmarkSet(name).config.y_names)
            for name in list_scenarios()}


def make_args(**overrides) -> Namespace:
    """Build the arguments ``resolve_suite`` reads, with defaults.

    Using a plain ``Namespace`` instead of ``parse_args`` keeps these
    tests independent of the CLI checks, which ``test_cli.py`` covers.

    Parameters
    ----------
    **overrides
        Fields to change, e.g. ``scenario=["rbv2_super"]``.

    Returns
    -------
    Namespace
        Arguments for ``resolve_suite``.
    """
    defaults = {
        "suite_file": None,
        "scenario": ["lcbench"],
        "instances": None,
        "data_path": DATA_PATH,
        "budget_size": None,
        "objectives": ["accuracy"],
    }
    defaults.update(overrides)
    return Namespace(**defaults)


# ---------------------------------------------------------------------------
# Dimensionality and budget
# ---------------------------------------------------------------------------

# Budgets as reported in the YAHPO Gym paper (Tables 3 and 4).
PAPER_BUDGETS = {
    "lcbench": 126,
    "rbv2_glmnet": 90,
    "rbv2_ranger": 134,
    "rbv2_rpart": 110,
    "rbv2_super": 267,
    "rbv2_xgboost": 170,
    "iaml_glmnet": 77,
    "iaml_ranger": 134,
    "iaml_super": 232,
    "iaml_xgboost": 165,
}


@pytest.mark.parametrize("scenario", sorted(PAPER_BUDGETS))
def test_budget_matches_paper(scenario: str) -> None:
    """The default budget equals the YAHPO paper's budget."""
    suite = resolve_suite(make_args(scenario=[scenario]))
    assert suite.scenarios[scenario].budget == PAPER_BUDGETS[scenario]


def test_nb301_budget_differs_from_paper() -> None:
    """nb301 is the one scenario where our budget differs from the paper.

    nb301 has 34 non-constant hyperparameters and, unlike every other
    scenario, no instance parameter. YAHPO's own count subtracts one
    hyperparameter for the instance parameter anyway (the ``- 1`` in
    ``configuration.cfg()``), so the paper uses d = 33 and budget 250.
    Our count gives d = 34 and budget 254. This test documents that
    difference; if you decide to match the paper for nb301, change it.
    """
    spec = resolve_suite(make_args(scenario=["nb301"])).scenarios["nb301"]
    assert spec.dim == 34
    assert spec.budget == 254
    assert yahpo_budget(33) == 250


@pytest.mark.parametrize("scenario", list_scenarios())
def test_dim_matches_yahpo_config(scenario: str) -> None:
    """dim equals the hyperparameter count derived from YAHPO's config.

    YAHPO's config lists categorical and continuous parameters,
    including the fidelity parameters and (if present) the instance
    parameter. Removing those two must leave exactly our dim.
    """
    config = BenchmarkSet(scenario).config
    n_instance = 1 if config.instance_names else 0
    expected = (len(config.cat_names) + len(config.cont_names)
                - len(config.fidelity_params) - n_instance)
    spec = resolve_suite(make_args(scenario=[scenario])).scenarios[scenario]
    assert spec.dim == expected


def test_dim_excludes_instance_parameter() -> None:
    """Without set_instance the instance parameter would be counted."""
    bench = BenchmarkSet("lcbench")
    cs = bench.get_opt_space(drop_fidelity_params=True)
    unset = sum(1 for hp in cs.get_hyperparameters()
                if not isinstance(hp, Constant))
    assert unset == 8
    assert resolve_suite(make_args()).scenarios["lcbench"].dim == 7


def test_budget_override() -> None:
    """--budget-size replaces the formula for every scenario."""
    suite = resolve_suite(make_args(
        scenario=["lcbench", "iaml_glmnet"], budget_size=50.0))
    assert suite.scenarios["lcbench"].budget == 50.0
    assert suite.scenarios["iaml_glmnet"].budget == 50.0
    assert suite.scenarios["lcbench"].dim == 7


@pytest.mark.parametrize(
    ("scenario", "expected"),
    [
        ("lcbench", ("epoch",)),
        ("nb301", ("epoch",)),
        ("rbv2_super", ("repl", "trainsize")),
        ("iaml_glmnet", ("trainsize",)),
    ],
)
def test_fidelity_params(scenario: str, expected: tuple[str, ...]) -> None:
    """The fidelity parameters are read from YAHPO's fidelity space."""
    spec = resolve_suite(make_args(scenario=[scenario])).scenarios[scenario]
    assert set(spec.fidelity_params) == set(expected)


# ---------------------------------------------------------------------------
# The OBJECTIVES table against YAHPO
# ---------------------------------------------------------------------------

def test_every_table_family_exists() -> None:
    """Every family in OBJECTIVES is the family of a real scenario.

    Catches typos such as "rvb2", which would otherwise just make the
    objective look undefined for those scenarios.
    """
    families = {family(name) for name in list_scenarios()}
    for obj, per_family in OBJECTIVES.items():
        unknown = set(per_family) - families
        assert not unknown, f"{obj!r} uses unknown families {unknown}"


@pytest.mark.parametrize("obj", sorted(OBJECTIVES))
def test_table_columns_exist(obj: str, y_names: dict[str, list[str]]) -> None:
    """Each table entry names a column every scenario of its family has."""
    for scenario, columns in y_names.items():
        entry = OBJECTIVES[obj].get(family(scenario))
        if entry is not None:
            assert entry.name in columns, (
                f"{obj!r} maps to {entry.name!r}, missing in {scenario!r}"
            )


@pytest.mark.parametrize("scenario", list_scenarios())
def test_accuracy_and_runtime_cover_all_scenarios(
    scenario: str, y_names: dict[str, list[str]]
) -> None:
    """accuracy and runtime resolve for every scenario."""
    columns = resolve_objectives(scenario, ["accuracy", "runtime"],
                                 y_names[scenario])
    assert len(columns) == 2


# ---------------------------------------------------------------------------
# resolve_objectives
# ---------------------------------------------------------------------------

def test_resolve_objectives_per_family(
    y_names: dict[str, list[str]]
) -> None:
    """The same canonical name resolves to each family's own column."""
    expected = {
        "lcbench": Column("val_accuracy", minimize=False),
        "rbv2_xgboost": Column("acc", minimize=False),
        "iaml_xgboost": Column("mmce", minimize=True),
    }
    for scenario, column in expected.items():
        assert resolve_objectives(
            scenario, ["accuracy"], y_names[scenario]) == (column,)


def test_resolve_objectives_keeps_order(
    y_names: dict[str, list[str]]
) -> None:
    """Columns come back in the order the objectives were given."""
    columns = resolve_objectives(
        "rbv2_ranger", ["runtime", "accuracy"], y_names["rbv2_ranger"])
    assert [c.name for c in columns] == ["timetrain", "acc"]


def test_resolve_objectives_undefined_for_family(
    y_names: dict[str, list[str]]
) -> None:
    """An objective without an entry for the family is an error."""
    with pytest.raises(SuiteError, match="auc"):
        resolve_objectives("lcbench", ["auc"], y_names["lcbench"])


def test_resolve_objectives_column_missing() -> None:
    """A table entry whose column the scenario lacks is an error."""
    with pytest.raises(SuiteError):
        resolve_objectives("lcbench", ["accuracy"], ["time"])


# ---------------------------------------------------------------------------
# resolve_suite
# ---------------------------------------------------------------------------

def test_all_instances_expand_in_yahpo_order() -> None:
    """A scenario without --instances expands to all its instances."""
    suite = resolve_suite(make_args())
    instances = [t.instance for t in suite.tasks]
    assert instances == list(BenchmarkSet("lcbench").instances)
    assert len(instances) == 34
    assert all(t.scenario == "lcbench" for t in suite.tasks)


def test_given_instances_keep_order() -> None:
    """Instances from --instances keep the order they were given in."""
    suite = resolve_suite(make_args(instances=["7593", "3945"]))
    assert [t.instance for t in suite.tasks] == ["7593", "3945"]


def test_resolve_is_deterministic() -> None:
    """Resolving the same arguments twice gives the same task order."""
    args = make_args(scenario=["iaml_glmnet", "lcbench"])
    assert resolve_suite(args).tasks == resolve_suite(args).tasks


def test_suite_file_mixing_families(tmp_path: Path) -> None:
    """A suite file can mix families, lists and "all"."""
    suite_file = tmp_path / "suite.toml"
    suite_file.write_text(
        '[scenarios]\nlcbench = ["3945", 7593]\niaml_glmnet = "all"\n',
        encoding="utf-8",
    )
    suite = resolve_suite(make_args(scenario=None, suite_file=suite_file))
    lcbench = [t.instance for t in suite.tasks if t.scenario == "lcbench"]
    iaml = [t.instance for t in suite.tasks if t.scenario == "iaml_glmnet"]
    assert lcbench == ["3945", "7593"]
    assert iaml == list(BenchmarkSet("iaml_glmnet").instances)
    assert set(suite.scenarios) == {"lcbench", "iaml_glmnet"}


def test_metrics_resolved_per_scenario() -> None:
    """Each ScenarioSpec holds its own resolved objective columns."""
    suite = resolve_suite(make_args(
        scenario=["lcbench", "iaml_glmnet"],
        objectives=["accuracy", "runtime"],
    ))
    assert [c.name for c in suite.scenarios["lcbench"].metrics] == [
        "val_accuracy", "time"]
    assert [c.name for c in suite.scenarios["iaml_glmnet"].metrics] == [
        "mmce", "timetrain"]


def test_rejects_unknown_scenario() -> None:
    """A scenario YAHPO does not know is an error."""
    with pytest.raises(SuiteError, match="lcbnech"):
        resolve_suite(make_args(scenario=["lcbnech"]))


def test_rejects_missing_scenario_data(tmp_path: Path) -> None:
    """A known scenario without a data folder is an error."""
    with pytest.raises(SuiteError):
        resolve_suite(make_args(data_path=tmp_path))


def test_rejects_unknown_instance() -> None:
    """Instances that are not in the scenario are an error."""
    with pytest.raises(SuiteError, match="99999"):
        resolve_suite(make_args(instances=["3945", "99999"]))


def test_rejects_unknown_instance_in_suite_file(tmp_path: Path) -> None:
    """Unknown instances in a suite file are an error too."""
    suite_file = tmp_path / "suite.toml"
    suite_file.write_text('[scenarios]\nlcbench = ["99999"]\n',
                          encoding="utf-8")
    with pytest.raises(SuiteError, match="99999"):
        resolve_suite(make_args(scenario=None, suite_file=suite_file))


def test_rejects_objective_undefined_for_scenario() -> None:
    """An objective missing in one scenario of the suite is an error."""
    with pytest.raises(SuiteError, match="auc"):
        resolve_suite(make_args(
            scenario=["iaml_glmnet", "lcbench"], objectives=["auc"]))


def test_unknown_scenario_fails_before_loading() -> None:
    """A typo in a later scenario is reported before any loading work.

    The first scenario is valid and the second is unknown. The error
    must be the unknown-scenario error, not one from loading lcbench.
    """
    with pytest.raises(SuiteError, match="Unknown scenario"):
        resolve_suite(make_args(scenario=["lcbench", "nope"]))