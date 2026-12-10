"""Tests for the --overwrite safety check in ``src/setup_cli.py``.

``--overwrite`` deletes the output folder, so the CLI must refuse any
output path that is the project folder or one of its parents, including
relative paths such as ``.`` or ``..`` that resolve to them.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from src.setup_cli import PROJECT_ROOT, RESULTS_DIR, parse_args


def base_args(tmp_path: Path) -> list[str]:
    """Return the arguments every test needs (same as in test_cli.py)."""
    return [
        "--objectives",
        "accuracy",
        "--out-path",
        str(tmp_path / "out"),
        "--data-path",
        str(tmp_path),
    ]


# ---------------------------------------------------------------------------
# Level 2: --overwrite must never point at the project or above it
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "out_path",
    [PROJECT_ROOT, PROJECT_ROOT.parent, PROJECT_ROOT / ".." / PROJECT_ROOT.name],
    ids=["project-root", "parent-of-project", "project-root-via-dotdot"],
)
def test_overwrite_rejects_project_and_parents(out_path: Path, tmp_path: Path) -> None:
    """--overwrite on the project folder or above it is an error."""
    with pytest.raises(SystemExit):
        parse_args(
            base_args(tmp_path)
            + ["--scenario", "lcbench", "--overwrite", "--out-path", str(out_path)]
        )


@pytest.mark.parametrize("relative", [".", "..", "src/.."], ids=["dot", "dotdot", "src-dotdot"])
def test_overwrite_rejects_relative_project_paths(
    relative: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative paths that resolve to the project are caught too.

    The working directory is set to the project root, so "." is the
    project itself, whichever folder pytest was started from.
    """
    monkeypatch.chdir(PROJECT_ROOT)
    with pytest.raises(SystemExit):
        parse_args(
            base_args(tmp_path) + ["--scenario", "lcbench", "--overwrite", "--out-path", relative]
        )


def test_overwrite_allows_results_dir(tmp_path: Path) -> None:
    """The default results folder inside the project may be overwritten."""
    args = parse_args(
        base_args(tmp_path)
        + ["--scenario", "lcbench", "--overwrite", "--out-path", str(RESULTS_DIR)]
    )
    assert args.out_path == RESULTS_DIR


def test_overwrite_allows_folder_outside_project(tmp_path: Path) -> None:
    """A folder outside the project may be overwritten."""
    parse_args(base_args(tmp_path) + ["--scenario", "lcbench", "--overwrite"])


def test_parsing_with_overwrite_deletes_nothing(tmp_path: Path) -> None:
    """Parsing arguments never deletes anything, even with --overwrite."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "old_result.json").touch()
    parse_args(base_args(tmp_path) + ["--scenario", "lcbench", "--overwrite"])
    assert (out / "old_result.json").exists()
