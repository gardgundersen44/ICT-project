"""Tests for the level-3 suite file checks in ``src/suite.py``.

These tests need no YAHPO Gym: each one writes a small TOML file to a
fresh temporary folder (pytest's ``tmp_path``) and checks what
``load_suite_file`` returns or raises.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.suite import SuiteError, load_suite_file


def write_suite(tmp_path: Path, text: str) -> Path:
    """Write ``text`` to a suite file and return its path.

    Parameters
    ----------
    tmp_path : Path
        Fresh temporary folder provided by pytest.
    text : str
        Contents of the TOML file.

    Returns
    -------
    Path
        Path to the written file.
    """
    path = tmp_path / "suite.toml"
    path.write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Valid files: check the returned dict, not only that nothing is raised
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            '[scenarios]\nlcbench = ["3945", "7593"]\n',
            {"lcbench": ("3945", "7593")},
        ),
        (
            '[scenarios]\nrbv2_super = "all"\n',
            {"rbv2_super": None},
        ),
        (
            "[scenarios]\nlcbench = [3945, 7593]\n",
            {"lcbench": ("3945", "7593")},
        ),
        (
            '[scenarios]\nlcbench = [3945, "7593"]\n',
            {"lcbench": ("3945", "7593")},
        ),
        (
            '[scenarios]\nlcbench = ["3945"]\nrbv2_super = "all"\n'
            'rbv2_ranger = ["6", "375"]\n',
            {
                "lcbench": ("3945",),
                "rbv2_super": None,
                "rbv2_ranger": ("6", "375"),
            },
        ),
        (
            # Inline-table syntax gives the same result as a [scenarios] header.
            'scenarios = { lcbench = ["3945"] }\n',
            {"lcbench": ("3945",)},
        ),
    ],
    ids=[
        "string-ids",
        "all",
        "integer-ids-become-strings",
        "mixed-int-and-string-ids",
        "several-scenarios-mixed-forms",
        "inline-table",
    ],
)
def test_load_valid(tmp_path: Path, text: str, expected: dict) -> None:
    """Valid suite files are parsed into the expected mapping."""
    assert load_suite_file(write_suite(tmp_path, text)) == expected


def test_load_keeps_instance_order(tmp_path: Path) -> None:
    """Instances keep the order in which they are listed in the file."""
    path = write_suite(tmp_path, '[scenarios]\nlcbench = ["7593", "3945"]\n')
    assert load_suite_file(path)["lcbench"] == ("7593", "3945")


def test_load_ignores_other_tables(tmp_path: Path) -> None:
    """Tables other than [scenarios] do not change the result."""
    path = write_suite(
        tmp_path,
        '[meta]\nname = "pilot"\n\n[scenarios]\nlcbench = ["3945"]\n',
    )
    assert load_suite_file(path) == {"lcbench": ("3945",)}


# ---------------------------------------------------------------------------
# Invalid files
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "[scenarios\nlcbench = [3945]\n",
        '[other]\nlcbench = ["3945"]\n',
        "",
        "scenarios = 5\n",
        'scenarios = ["lcbench"]\n',
        "[scenarios]\n",
        "[scenarios]\nlcbench = []\n",
        "[scenarios]\nlcbench = 5\n",
        '[scenarios]\nlcbench = "some"\n',
        '[scenarios]\nlcbench = "ALL"\n',
        '[scenarios.lcbench]\ninstances = ["3945"]\n',
        "[scenarios]\nlcbench = [true]\n",
        "[scenarios]\nlcbench = [1.5]\n",
        "[scenarios]\nlcbench = [[3945]]\n",
        '[scenarios]\nlcbench = ["3945", "3945"]\n',
        '[scenarios]\nlcbench = [3945, "3945"]\n',
        '[scenarios]\nlcbench = ["3945"]\nrbv2_super = []\n',
    ],
    ids=[
        "invalid-toml-syntax",
        "missing-scenarios-table",
        "empty-file",
        "scenarios-not-a-table-int",
        "scenarios-not-a-table-list",
        "empty-scenarios-table",
        "empty-instance-list",
        "value-is-int",
        "value-is-other-string",
        "value-is-uppercase-all",
        "value-is-nested-table",
        "bool-instance",
        "float-instance",
        "nested-list-instance",
        "duplicate-instance",
        "duplicate-int-and-string",
        "second-scenario-invalid",
    ],
)
def test_load_rejects(tmp_path: Path, text: str) -> None:
    """Invalid suite files raise SuiteError."""
    with pytest.raises(SuiteError):
        load_suite_file(write_suite(tmp_path, text))


# ---------------------------------------------------------------------------
# Error messages point the user to the problem
# ---------------------------------------------------------------------------

def test_invalid_toml_keeps_original_error(tmp_path: Path) -> None:
    """A TOML syntax error is chained, so its line/column is kept."""
    path = write_suite(tmp_path, "[scenarios\n")
    with pytest.raises(SuiteError) as exc_info:
        load_suite_file(path)
    assert exc_info.value.__cause__ is not None


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("[scenarios]\nrbv2_super = []\n", "rbv2_super"),
        ("[scenarios]\nrbv2_super = 5\n", "rbv2_super"),
        ("[scenarios]\nrbv2_super = [1.5]\n", "rbv2_super"),
        ('[scenarios]\nlcbench = ["3945", "3945"]\n', "3945"),
    ],
    ids=["empty-list", "wrong-type", "bad-instance", "duplicate"],
)
def test_error_message_names_problem(
    tmp_path: Path, text: str, fragment: str
) -> None:
    """Error messages name the offending scenario or instance."""
    with pytest.raises(SuiteError, match=fragment):
        load_suite_file(write_suite(tmp_path, text))


def test_error_message_names_file(tmp_path: Path) -> None:
    """Error messages name the suite file."""
    path = write_suite(tmp_path, "[scenarios]\n")
    with pytest.raises(SuiteError, match="suite.toml"):
        load_suite_file(path)