from pathlib import Path
import json
from src.suite import Task, ScenarioSpec
from dataclasses import asdict
import platform
from importlib.metadata import version

VERSIONS: dict[str, str] = {
    "python": platform.python_version(),
    "yahpo_gym": version("yahpo_gym"),
    "ConfigSpace": version("ConfigSpace"),
    "numpy": version("numpy"),
    "onnxruntime": version("onnxruntime"),
    "optuna": version("optuna"),
    "smac": version("smac"),
    "pyrfr": version("pyrfr"),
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

def build_meta(task: Task, spec: ScenarioSpec, optimizer: str, seed: int) -> dict:
    return {
        "scenario": task.scenario,
        "instance": task.instance,
        "optimizer": optimizer,
        "seed": seed,
        "budget": spec.budget,
        "dim": spec.dim,
        "metrics": [asdict(c) for c in spec.metrics],
        "fidelity_params": spec.fidelity_params,
        "versions": VERSIONS
    }
