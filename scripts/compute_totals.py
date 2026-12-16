"""Total compute per study: summed wall-clock time of all runs and elapsed time.

Usage
-----
    uv run python -m scripts.compute_totals results/final_so results/final_mo

For every run folder, prints the number of runs, the summed wall-clock time
of all runs (``meta.wall_time_s``, which covers ``optimize`` only) and an
estimate of the elapsed time of the study. The elapsed time is estimated
from the modification times of the result files: each file is written
atomically when its run finishes, so the span between the first and the last
file, plus the duration of the first run, approximates the elapsed time.
This holds only if the study ran in one go. A study resumed after a pause
(``--resume``) includes the pause. Ends with the total over all studies.

The summed wall-clock time equals CPU time only if every run used a single
thread, which is not guaranteed for ONNX Runtime (see the report).
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StudyTotals:
    """Compute totals of one study.

    Attributes
    ----------
    name : str
        Name of the run folder.
    runs : int
        Number of result files with a recorded wall time.
    summed_hours : float
        Sum of the wall-clock times of all runs, in hours.
    elapsed_hours : float
        Estimated elapsed time of the whole study, in hours.
    """

    name: str
    runs: int
    summed_hours: float
    elapsed_hours: float


def study_totals(run_dir: Path) -> StudyTotals:
    """Summed wall-clock time and estimated elapsed time of one study.

    Parameters
    ----------
    run_dir : Path
        Experiment folder, searched recursively for ``seed_*.json``.

    Returns
    -------
    StudyTotals
        Totals of the study.

    Raises
    ------
    FileNotFoundError
        If the folder has no result files.
    ValueError
        If no result file records a wall time.
    """
    files = sorted(run_dir.rglob("seed_*.json"))
    if not files:
        raise FileNotFoundError(f"No result files under {run_dir}")

    walls: list[float] = []
    finished: list[tuple[float, float]] = []  # (mtime, wall time of that run)
    for path in files:
        meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
        if "wall_time_s" not in meta:
            continue
        wall = float(meta["wall_time_s"])
        walls.append(wall)
        finished.append((path.stat().st_mtime, wall))

    if not walls:
        raise ValueError(f"No result file under {run_dir} records wall_time_s.")

    finished.sort()
    first_end, first_wall = finished[0]
    last_end = finished[-1][0]
    elapsed = (last_end - first_end) + first_wall
    return StudyTotals(
        name=run_dir.name,
        runs=len(walls),
        summed_hours=sum(walls) / 3600,
        elapsed_hours=elapsed / 3600,
    )


def main(argv: list[str] | None = None) -> None:
    """Print the totals of each study and of all studies together.

    Parameters
    ----------
    argv : list of str, optional
        Command-line arguments. None uses ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", type=Path, help="Experiment folders.")
    args = parser.parse_args(argv)

    totals: list[StudyTotals] = []
    for run_dir in args.run_dirs:
        try:
            totals.append(study_totals(run_dir))
        except (FileNotFoundError, ValueError) as err:
            print(f"compute_totals: {err}", file=sys.stderr)
            sys.exit(1)

    header = f"{'study':<16}{'runs':>8}{'summed (h)':>14}{'elapsed (h)':>14}"
    print(header)
    print("-" * len(header))
    for t in totals:
        print(f"{t.name:<16}{t.runs:>8}{t.summed_hours:>14.2f}{t.elapsed_hours:>14.2f}")
    print("-" * len(header))
    print(
        f"{'total':<16}{sum(t.runs for t in totals):>8}"
        f"{sum(t.summed_hours for t in totals):>14.2f}"
        f"{sum(t.elapsed_hours for t in totals):>14.2f}"
    )


if __name__ == "__main__":
    main()