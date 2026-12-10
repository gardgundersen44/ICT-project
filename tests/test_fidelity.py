"""Tests for ``src.fidelity``: the chosen fidelity parameter per scenario.

Unit tests need no data. The last test checks ``CHOSEN_FIDELITY`` against
every YAHPO scenario that has a data folder (skipped without data).
"""

import os
from pathlib import Path

import pytest

from src.errors import SuiteError
from src.fidelity import CHOSEN_FIDELITY, resolve_fidelity


@pytest.mark.parametrize(
    ("scenario", "names", "expected"),
    [
        ("lcbench", ["epoch"], "epoch"),
        ("nb301", ["epoch"], "epoch"),
        ("rbv2_svm", ["repl", "trainsize"], "trainsize"),
        ("rbv2_super", ["trainsize", "repl"], "trainsize"),  # order does not matter
        ("iaml_ranger", ["trainsize"], "trainsize"),
    ],
)
def test_resolves_chosen_fidelity(scenario: str, names: list[str], expected: str) -> None:
    assert resolve_fidelity(scenario, names) == expected


def test_unknown_family_raises() -> None:
    with pytest.raises(SuiteError, match="No chosen fidelity"):
        resolve_fidelity("fcnet_naval", ["epoch"])


def test_chosen_name_missing_from_space_raises() -> None:
    with pytest.raises(SuiteError, match="CHOSEN_FIDELITY maps"):
        resolve_fidelity("lcbench", ["trainsize"])


def test_suite_error_is_value_error() -> None:
    """Callers that catch ValueError also catch fidelity problems."""
    with pytest.raises(ValueError):
        resolve_fidelity("unknown", [])


# --------------------------------------------------------------------------
# Real fidelity spaces (skipped without data)
# --------------------------------------------------------------------------

DATA_PATH = Path(os.environ.get("STRATA_DATA_PATH", "../yahpo_data"))

# The 14 scenarios of YAHPO Gym v1 (Pfisterer et al. 2022, Table 2).
SCENARIOS = [
    "lcbench",
    "nb301",
    "rbv2_super",
    "rbv2_svm",
    "rbv2_rpart",
    "rbv2_aknn",
    "rbv2_glmnet",
    "rbv2_ranger",
    "rbv2_xgboost",
    "iaml_super",
    "iaml_rpart",
    "iaml_glmnet",
    "iaml_ranger",
    "iaml_xgboost",
]


@pytest.mark.skipif(not DATA_PATH.exists(), reason="YAHPO data not available")
@pytest.mark.parametrize("scenario", SCENARIOS)
def test_chosen_fidelity_matches_real_space(scenario: str) -> None:
    """For every scenario: the chosen name exists, and any other fidelity
    parameter is ``repl`` with upper bound 10 (fixed at 10, as in YAHPO).
    """
    if not (DATA_PATH / scenario).exists():
        pytest.skip(f"no data folder for {scenario}")

    from yahpo_gym import BenchmarkSet, local_config

    local_config.init_config()
    local_config.set_data_path(str(DATA_PATH))
    space = BenchmarkSet(scenario).get_fidelity_space()
    names = list(space.get_hyperparameter_names())

    chosen = resolve_fidelity(scenario, names)
    assert chosen in names

    others = set(names) - {chosen}
    assert others <= {"repl"}, f"unexpected fidelity parameters {others}"
    if others:
        assert space.get_hyperparameter("repl").upper == 10


def test_table_covers_all_families() -> None:
    """Every family in SCENARIOS has an entry, so no scenario fails at level 3."""
    families = {s.split("_")[0] for s in SCENARIOS}
    assert families <= set(CHOSEN_FIDELITY)


from optimizers._fidelity import compute_rungs


@pytest.mark.parametrize(
    ("z_min", "z_max", "expected"),
    [
        (1, 52, [52 / 27, 52 / 9, 52 / 3, 52]),
        (0.03, 1.0, [1 / 27, 1 / 9, 1 / 3, 1.0]),
        (1, 27, [1, 3, 9, 27]),  # exact power of eta: lowest rung kept
        (20, 52, [52]),  # range narrower than eta: one rung
    ],
)
def test_compute_rungs(z_min: float, z_max: float, expected: list[float]) -> None:
    assert compute_rungs(z_min, z_max, 3) == pytest.approx(expected)
