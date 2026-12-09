"""End-to-end tests for ``run_suite`` in ``run.py``.

Each test resolves a small suite (lcbench, two instances, budget 5) and
runs random search into a temporary output folder, then checks the
result files. Like ``test_suite_yahpo.py``, these tests need the YAHPO
Gym data and are skipped without it (set ``STRATA_DATA_PATH`` if the
data is not in the default location).
"""

from __future__ import annotations

import json
import os
from argparse import Namespace
from pathlib import Path

import pytest
from yahpo_gym import local_config

from run import run_suite
from src.results import result_path
from src.setup_cli import DATA_DIR
from src.suite import Suite, resolve_suite

DATA_PATH = Path(os.environ.get("STRATA_DATA_PATH", DATA_DIR)).resolve()

pytestmark = pytest.mark.skipif(
    not DATA_PATH.is_dir(),
    reason=f"YAHPO data not found at {DATA_PATH}",
)

INSTANCES = ["3945", "7593"]
SEEDS = [0, 1]
BUDGET = 5.0


@pytest.fixture(scope="module", autouse=True)
def configure_yahpo() -> None:
    """Point YAHPO Gym at the data folder once for this test module."""
    local_config.init_config()
    local_config.set_data_path(DATA_PATH)


@pytest.fixture(scope="module")
def suite() -> Suite:
    """A small suite: two lcbench instances with budget 5."""
    return resolve_suite(Namespace(
        suite_file=None,
        scenario=["lcbench"],
        instances=INSTANCES,
        data_path=DATA_PATH,
        budget_size=BUDGET,
        objectives=["accuracy", "runtime"],
    ))


def make_args(out_path: Path, **overrides) -> Namespace:
    """Build the arguments ``run_suite`` reads, with defaults.

    Parameters
    ----------
    out_path : Path
        Output folder for the result files.
    **overrides
        Fields to change, e.g. ``resume=True``.

    Returns
    -------
    Namespace
        Arguments for ``run_suite``.
    """
    defaults = {
        "out_path": out_path,
        "optimizers": ["rnd"],
        "seeds": SEEDS,
        "overwrite": False,
        "resume": False,
        "workers": 1,
    }
    defaults.update(overrides)
    return Namespace(**defaults)


def load(path: Path) -> dict:
    """Read one result file."""
    return json.loads(path.read_text(encoding="utf-8"))


def all_results(out: Path) -> list[Path]:
    """Return every finished result file below ``out``, sorted."""
    return sorted(out.rglob("*.json"))


def expected_paths(suite: Suite, out: Path) -> list[Path]:
    """Return the result paths run_suite should create, sorted."""
    return sorted(
        result_path(out, task, "rnd", seed)
        for task in suite.tasks
        for seed in SEEDS
    )


# ---------------------------------------------------------------------------
# Files and their contents
# ---------------------------------------------------------------------------

def test_creates_one_file_per_cell(suite: Suite, tmp_path: Path) -> None:
    """Exactly one result file per (task, optimizer, seed), no leftovers."""
    out = tmp_path / "results"
    run_suite(suite, make_args(out))
    assert all_results(out) == expected_paths(suite, out)
    assert not list(out.rglob("*.tmp"))


def test_file_contents(suite: Suite, tmp_path: Path) -> None:
    """Each file has a full archive on its own instance and correct meta."""
    out = tmp_path / "results"
    run_suite(suite, make_args(out))
    for task in suite.tasks:
        for seed in SEEDS:
            data = load(result_path(out, task, "rnd", seed))
            meta, archive = data["meta"], data["archive"]

            assert meta["scenario"] == "lcbench"
            assert meta["instance"] == task.instance
            assert meta["optimizer"] == "rnd"
            assert meta["seed"] == seed
            assert meta["budget"] == BUDGET
            assert [m["name"] for m in meta["metrics"]] == [
                "val_accuracy", "time"]

            assert len(archive) == int(BUDGET)
            assert [e["index"] for e in archive] == list(range(int(BUDGET)))
            assert archive[-1]["spent"] == BUDGET
            assert {e["config"]["OpenML_task_id"] for e in archive} == {
                task.instance}
            assert all(e["config"]["epoch"] == 52 for e in archive)
            assert all(len(e["values"]) == 2 for e in archive)


def test_archive_values_are_raw(suite: Suite, tmp_path: Path) -> None:
    """The archive stores raw metric values, not the negated ones."""
    out = tmp_path / "results"
    run_suite(suite, make_args(out))
    for path in all_results(out):
        for entry in load(path)["archive"]:
            accuracy, runtime = entry["values"]
            assert 0 < accuracy <= 100
            assert runtime > 0


def test_progress_output(
    suite: Suite, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """The run starts with one summary line: all cells to run, none skipped."""
    run_suite(suite, make_args(tmp_path / "results"))
    total = len(INSTANCES) * len(SEEDS)
    assert f"{total} jobs to run, 0 skipped (already exist)." in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def test_same_seed_same_archive(suite: Suite, tmp_path: Path) -> None:
    """Two runs with the same seeds give identical archives."""
    out_a, out_b = tmp_path / "a", tmp_path / "b"
    run_suite(suite, make_args(out_a))
    run_suite(suite, make_args(out_b))
    for path_a in all_results(out_a):
        path_b = out_b / path_a.relative_to(out_a)
        assert load(path_a)["archive"] == load(path_b)["archive"]


def test_different_seeds_differ(suite: Suite, tmp_path: Path) -> None:
    """Different seeds sample different configurations."""
    out = tmp_path / "results"
    run_suite(suite, make_args(out))
    task = suite.tasks[0]
    a = load(result_path(out, task, "rnd", 0))["archive"]
    b = load(result_path(out, task, "rnd", 1))["archive"]
    assert [e["config"] for e in a] != [e["config"] for e in b]


# ---------------------------------------------------------------------------
# --resume and --overwrite
# ---------------------------------------------------------------------------

def test_resume_reruns_only_missing(
    suite: Suite, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """--resume recreates a deleted file and leaves the others untouched."""
    out = tmp_path / "results"
    run_suite(suite, make_args(out))
    paths = all_results(out)
    deleted = paths[1]
    before = {p: p.stat().st_mtime_ns for p in paths if p != deleted}
    deleted.unlink()
    capsys.readouterr()

    run_suite(suite, make_args(out, resume=True))

    assert deleted.exists()
    assert {p: p.stat().st_mtime_ns for p in before} == before
    output = capsys.readouterr().out
    assert f"1 jobs to run, {len(paths) - 1} skipped (already exist)." in output


def test_resume_counts_skipped_cells(
    suite: Suite, tmp_path: Path, capsys: pytest.CaptureFixture
) -> None:
    """With everything finished, --resume skips every cell and runs nothing."""
    out = tmp_path / "results"
    run_suite(suite, make_args(out))
    before = {p: p.stat().st_mtime_ns for p in all_results(out)}
    capsys.readouterr()

    run_suite(suite, make_args(out, resume=True))

    total = len(INSTANCES) * len(SEEDS)
    assert f"0 jobs to run, {total} skipped (already exist)." in capsys.readouterr().out
    assert {p: p.stat().st_mtime_ns for p in before} == before


def test_overwrite_removes_stale_files(suite: Suite, tmp_path: Path) -> None:
    """--overwrite deletes files that the new run does not produce."""
    out = tmp_path / "results"
    run_suite(suite, make_args(out))
    stale = out / "lcbench" / "3945" / "rnd" / "seed_99.json"
    stale.write_text("{}", encoding="utf-8")
    other = out / "rbv2_super" / "notes.txt"
    other.parent.mkdir(parents=True)
    other.write_text("old", encoding="utf-8")

    run_suite(suite, make_args(out, overwrite=True))

    assert not stale.exists()
    assert not other.exists()
    assert all_results(out) == expected_paths(suite, out)


def test_overwrite_on_missing_folder(suite: Suite, tmp_path: Path) -> None:
    """--overwrite on a folder that does not exist yet just runs."""
    out = tmp_path / "does_not_exist"
    run_suite(suite, make_args(out, overwrite=True))
    assert all_results(out) == expected_paths(suite, out)


def test_without_flags_existing_files_are_rewritten(
    suite: Suite, tmp_path: Path
) -> None:
    """Without --resume, run_suite rewrites cells that already exist.

    In real use this cannot happen on a non-empty folder, because the
    level-2 check stops the run first. This test documents what
    run_suite itself does: it never skips without --resume.
    """
    out = tmp_path / "results"
    run_suite(suite, make_args(out))
    path = all_results(out)[0]
    path.write_text('{"meta": {}, "archive": []}', encoding="utf-8")
    run_suite(suite, make_args(out))
    assert len(load(path)["archive"]) == int(BUDGET)
    
# ---------------------------------------------------------------------------
# Parallel execution
# ---------------------------------------------------------------------------

def test_parallel_matches_serial(suite: Suite, tmp_path: Path) -> None:
    """--workers 2 writes the same files with identical archives as --workers 1.

    Workers are spawned processes that build their own BenchmarkSet, so this
    also checks that the YAHPO config written by the main process is found
    by the workers, and that random search is seeded independently of job order.
    """
    serial, parallel = tmp_path / "serial", tmp_path / "parallel"
    run_suite(suite, make_args(serial, workers=1))
    run_suite(suite, make_args(parallel, workers=2))

    files = all_results(serial)
    assert [p.relative_to(serial) for p in files] == \
        [p.relative_to(parallel) for p in all_results(parallel)]
    for path in files:
        assert load(path)["archive"] == load(parallel / path.relative_to(serial))["archive"]