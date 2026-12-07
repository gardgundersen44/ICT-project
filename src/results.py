from pathlib import Path
import json
from dataclasses import asdict
import platform
from importlib.metadata import version
from typing import Any

from src.suite import Task, ScenarioSpec
from src.evaluator import Evaluator, COST_RULE, FIDELITY_ROUNDING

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
    "dehb": version("dehb")
}

def result_path(out_dir: Path, task: Task, optimizer: str, seed: int) -> Path:
    return out_dir / task.scenario / task.instance / optimizer / f"seed_{seed}.json"

def write_result(path: Path, meta: dict, archive: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp = path.with_suffix(".json.tmp")
    try: 
        with tmp.open("w", encoding="utf-8") as f:
            json.dump({
                "meta": meta,
                "archive": archive
            }, f, indent=2)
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
    optimizer_settings: dict[str, Any]
) -> dict:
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
        Evaluator after the run; supplies the resolved fidelity range.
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
        "versions": VERSIONS
    }
