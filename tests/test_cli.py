"""Tests for the level-1 and level-2 checks in ``src/setup_cli.py``.

Every test runs against fresh temporary folders (pytest's ``tmp_path``),
so the outcome never depends on what exists in ``results/`` or
``yahpo_data/`` on the machine running the tests.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.setup_cli import OPTIMIZERS, parse_args


def base_args(tmp_path: Path) -> list[str]:
    """Return the arguments every test needs.

    The output folder does not exist yet (so the results check passes)
    and the data folder exists (so the data check passes). Arguments
    appended after these override them, since argparse keeps the last
    occurrence of a repeated flag.

    Parameters
    ----------
    tmp_path : Path
        Fresh temporary folder provided by pytest.

    Returns
    -------
    list of str
        Base command-line arguments.
    """
    return [
        "--objectives", "accuracy",
        "--out-path", str(tmp_path / "out"),
        "--data-path", str(tmp_path),
    ]


class SingleObjectiveOnly:
    """Dummy optimizer that does not support multiple objectives."""

    multi_objective = False
    single_objective = True


# ---------------------------------------------------------------------------
# Level 1: type functions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "extra",
    [
        ["--scenario", "lcbench", "--seeds", "-1"],
        ["--scenario", "lcbench", "--seeds", "abc"],
        ["--scenario", "lcbench", "--budget-size", "0"],
        ["--scenario", "lcbench", "--budget-size", "-5"],
        ["--scenario", "lcbench", "--budget-size", "nan"],
        ["--scenario", "lcbench", "--budget-size", "inf"],
        ["--scenario", "lcbench", "--optimizers", "unknown"],
    ],
    ids=[
        "negative-seed",
        "non-integer-seed",
        "zero-budget",
        "negative-budget",
        "nan-budget",
        "inf-budget",
        "unknown-optimizer",
    ],
)
def test_level1_rejects(extra: list[str], tmp_path: Path) -> None:
    """Invalid single values are rejected while parsing."""
    with pytest.raises(SystemExit):
        parse_args(base_args(tmp_path) + extra)


def test_level1_types(tmp_path: Path) -> None:
    """Valid values are converted to the expected types."""
    args = parse_args(
        base_args(tmp_path)
        + ["--scenario", "lcbench", "--seeds", "0", "1", "--budget-size", "100"]
    )
    assert args.seeds == [0, 1]
    assert args.budget_size == 100.0
    assert isinstance(args.out_path, Path)
    assert isinstance(args.data_path, Path)


# ---------------------------------------------------------------------------
# Mutually exclusive groups
# ---------------------------------------------------------------------------

def test_requires_scenario_or_suite(tmp_path: Path) -> None:
    """Neither --scenario nor --suite-file is an error."""
    with pytest.raises(SystemExit):
        parse_args(base_args(tmp_path))


def test_rejects_scenario_and_suite(tmp_path: Path) -> None:
    """Both --scenario and --suite-file is an error."""
    suite = tmp_path / "suite.toml"
    suite.touch()
    with pytest.raises(SystemExit):
        parse_args(
            base_args(tmp_path)
            + ["--scenario", "lcbench", "--suite-file", str(suite)]
        )


def test_rejects_overwrite_and_resume(tmp_path: Path) -> None:
    """Both --overwrite and --resume is an error."""
    with pytest.raises(SystemExit):
        parse_args(
            base_args(tmp_path)
            + ["--scenario", "lcbench", "--overwrite", "--resume"]
        )


# ---------------------------------------------------------------------------
# Level 2: checks that need no files
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "extra",
    [
        ["--scenario", "lcbench", "rbv2_ranger", "--instances", "3945"],
        ["--scenario", "lcbench", "lcbench"],
        ["--scenario", "lcbench", "--instances", "1", "1"],
        ["--scenario", "lcbench", "--objectives", "accuracy", "accuracy"],
        ["--scenario", "lcbench", "--optimizers", "rnd", "rnd"],
        ["--scenario", "lcbench", "--seeds", "0", "0"],
    ],
    ids=[
        "instances-with-two-scenarios",
        "dup-scenario",
        "dup-instances",
        "dup-objectives",
        "dup-optimizers",
        "dup-seeds",
    ],
)
def test_level2_rejects(extra: list[str], tmp_path: Path) -> None:
    """Invalid combinations of arguments are rejected after parsing."""
    with pytest.raises(SystemExit):
        parse_args(base_args(tmp_path) + extra)


def test_rejects_missing_data_path(tmp_path: Path) -> None:
    """A data path that does not exist is an error."""
    with pytest.raises(SystemExit):
        parse_args(
            base_args(tmp_path)
            + ["--scenario", "lcbench", "--data-path", str(tmp_path / "nowhere")]
        )


@pytest.mark.parametrize(
    "extra",
    [
        ["--scenario", "lcbench", "--instances", "3945"],
        ["--scenario", "lcbench", "--seeds", "0", "1", "2"],
        ["--scenario", "lcbench", "rbv2_ranger"],
        ["--scenario", "lcbench", "--objectives", "accuracy", "runtime"],
    ],
    ids=[
        "one-scenario-with-instances",
        "several-seeds",
        "several-scenarios",
        "two-objectives",
    ],
)
def test_level2_accepts(extra: list[str], tmp_path: Path) -> None:
    """Valid combinations of arguments pass."""
    parse_args(base_args(tmp_path) + extra)


# ---------------------------------------------------------------------------
# Level 2: checks that need files
# ---------------------------------------------------------------------------

def test_rejects_instances_with_suite_file(tmp_path: Path) -> None:
    """--instances with --suite-file is an error, not a crash."""
    suite = tmp_path / "suite.toml"
    suite.touch()
    with pytest.raises(SystemExit):
        parse_args(
            base_args(tmp_path)
            + ["--suite-file", str(suite), "--instances", "3945"]
        )


def test_accepts_existing_suite_file(tmp_path: Path) -> None:
    """An existing suite file passes."""
    suite = tmp_path / "suite.toml"
    suite.touch()
    args = parse_args(base_args(tmp_path) + ["--suite-file", str(suite)])
    assert args.suite_file == suite
    assert args.scenario is None


def test_rejects_missing_suite_file(tmp_path: Path) -> None:
    """A suite file that does not exist is an error."""
    with pytest.raises(SystemExit):
        parse_args(
            base_args(tmp_path)
            + ["--suite-file", str(tmp_path / "missing.toml")]
        )


def test_rejects_out_path_is_file(tmp_path: Path) -> None:
    """An output path that is a file is an error."""
    out_file = tmp_path / "out.txt"
    out_file.touch()
    with pytest.raises(SystemExit):
        parse_args(
            base_args(tmp_path)
            + ["--scenario", "lcbench", "--out-path", str(out_file)]
        )


@pytest.fixture
def non_empty_out(tmp_path: Path) -> Path:
    """Create an output folder that already contains a result file."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "old_result.json").touch()
    return out


def test_rejects_existing_results_without_flag(
    tmp_path: Path, non_empty_out: Path
) -> None:
    """Existing results without --overwrite or --resume is an error."""
    with pytest.raises(SystemExit):
        parse_args(base_args(tmp_path) + ["--scenario", "lcbench"])


@pytest.mark.parametrize("flag", ["--overwrite", "--resume"])
def test_accepts_existing_results_with_flag(
    flag: str, tmp_path: Path, non_empty_out: Path
) -> None:
    """Existing results with --overwrite or --resume passes."""
    parse_args(base_args(tmp_path) + ["--scenario", "lcbench", flag])


def test_accepts_empty_existing_out_path(tmp_path: Path) -> None:
    """An existing but empty output folder needs no flag."""
    (tmp_path / "out").mkdir()
    parse_args(base_args(tmp_path) + ["--scenario", "lcbench"])


# ---------------------------------------------------------------------------
# Level 2: optimizers vs. number of objectives
# ---------------------------------------------------------------------------

def test_default_optimizers_single_objective(tmp_path: Path) -> None:
    """Without --optimizers, one objective selects all SO-capable methods."""
    args = parse_args(base_args(tmp_path) + ["--scenario", "lcbench"])
    expected = [n for n, c in OPTIMIZERS.items() if c.single_objective]
    assert args.optimizers == expected


def test_default_optimizers_multi_objective(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without --optimizers, two objectives skip SO-only methods."""
    monkeypatch.setitem(OPTIMIZERS, "so_only", SingleObjectiveOnly)
    args = parse_args(
        base_args(tmp_path)
        + ["--scenario", "lcbench", "--objectives", "accuracy", "runtime"]
    )
    assert "so_only" not in args.optimizers
    assert "rnd" in args.optimizers


def test_rejects_so_only_optimizer_with_two_objectives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Explicitly choosing an SO-only method for two objectives is an error."""
    monkeypatch.setitem(OPTIMIZERS, "so_only", SingleObjectiveOnly)
    with pytest.raises(SystemExit):
        parse_args(
            base_args(tmp_path)
            + [
                "--scenario", "lcbench",
                "--objectives", "accuracy", "runtime",
                "--optimizers", "so_only",
            ]
        )


def test_accepts_so_only_optimizer_with_one_objective(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An SO-only method is fine for one objective."""
    monkeypatch.setitem(OPTIMIZERS, "so_only", SingleObjectiveOnly)
    args = parse_args(
        base_args(tmp_path)
        + ["--scenario", "lcbench", "--optimizers", "so_only"]
    )
    assert args.optimizers == ["so_only"]