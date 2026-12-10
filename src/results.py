"""Result files: one JSON file per run with its metadata and archive.

Layout: ``<out_dir>/<scenario>/<instance>/<optimizer>/seed_<seed>.json``.
Each file holds two parts:

- ``meta``: everything needed to interpret and reproduce the run. This
  covers the task, budget, metrics, fidelity and cost rules, optimizer
  settings, wall time and library versions.
- ``archive``: one entry per evaluation, as recorded by the ``Evaluator``.

Files are written atomically. A run that is killed while writing leaves no
half-written file, so ``--resume`` simply repeats it.
"""

import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

from src.evaluator import COST_RULE, FIDELITY_ROUNDING, Evaluator
from src.suite import ScenarioSpec, Task

VERSIONS: dict[str, str] = {
    "python": platform.python_version(),
    "yahpo_gym": version("yahpo_gym"),
    "ConfigSpace": version("ConfigSpace"),
    "numpy": version("numpy"),
    "onnxruntime": version("onnxruntime"),
    "optuna": version("optuna"),
    "smac": version("smac"),
    "pyrfr": version("pyrfr"),
    "syne-tune": version("syne-tune"),
    "dehb": version("dehb"),
}
"""Versions of Python and every library that can change a result, read at import."""


def result_path(out_dir: Path, task: Task, optimizer: str, seed: int) -> Path:
    """Path of the result file for one run.

    Parameters
    ----------
    out_dir : Path
        Root folder of the experiment (``--out-path``).
    task : Task
        Scenario and instance.
    optimizer : str
        Optimizer key into ``OPTIMIZERS``.
    seed : int
        Seed of the run.

    Returns
    -------
    Path
        ``<out_dir>/<scenario>/<instance>/<optimizer>/seed_<seed>.json``.
    """
    return out_dir / task.scenario / task.instance / optimizer / f"seed_{seed}.json"


def write_result(path: Path, meta: dict, archive: list[dict]) -> None:
    """Write one run's result file atomically.

    The JSON is written to ``<path>.tmp`` first and then renamed to ``path``.
    A rename within one folder replaces the file in a single step, so ``path``
    either holds the complete result or does not exist. If writing fails, the
    temporary file is removed and the error is re-raised.

    Parameters
    ----------
    path : Path
        Target file (see ``result_path``). Parent folders are created.
    meta : dict
        Output of ``build_meta``.
    archive : list of dict
        The evaluator's archive.

    Raises
    ------
    Exception
        Whatever writing or JSON serialization raised (e.g. ``TypeError``
        for a value that is not JSON-serializable).
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(".json.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump({"meta": meta, "archive": archive}, f, indent=2)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(path)


def build_meta(
    task: Task,
    spec: ScenarioSpec,
    optimizer: str,
    seed: int,
    evaluator: Evaluator,
    wall_time_s: float,
    optimizer_settings: dict[str, Any],
) -> dict[str, Any]:
    """Collect run metadata stored alongside the archive.

    Parameters
    ----------
    task : Task
        Scenario and instance the run optimized on.
    spec : ScenarioSpec
        Scenario specification (budget, dimension, metrics, fidelity).
    optimizer : str
        Optimizer key into ``OPTIMIZERS``.
    seed : int
        Seed passed to the optimizer.
    evaluator : Evaluator
        Evaluator after the run. Supplies the fidelity range and cost scale.
    wall_time_s : float
        Wall-clock time of ``optimize`` in seconds (excludes benchmark
        loading and result writing).
    optimizer_settings : dict
        The optimizer's ``settings`` (JSON-serializable).

    Returns
    -------
    dict
        JSON-serializable metadata.
    """
    return {
        "scenario": task.scenario,
        "instance": task.instance,
        "optimizer": optimizer,
        "seed": seed,
        "budget": spec.budget,
        "dim": spec.dim,
        "metrics": [asdict(c) for c in spec.metrics],
        "fidelity_params": spec.fidelity_params,
        "fidelity_param": spec.fidelity_param,
        "z_min": evaluator.z_min,
        "z_max": evaluator.z_max,
        "cost_rule": COST_RULE,
        "cost_scale": evaluator.cost_scale,
        "fidelity_rounding": FIDELITY_ROUNDING,
        "wall_time_s": wall_time_s,
        "optimizer_settings": optimizer_settings,
        "versions": VERSIONS,
    }
