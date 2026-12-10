"""Show the best configurations found on one instance (evidence for the surrogate-corner limitation).

Single-objective folders: the best evaluation of each selected run, with its
value, fidelity and configuration. Two-objective folders: the points of the
instance's reference front P* (the non-dominated set of all evaluations of
all runs), with the run that found each point.

Usage
-----
    uv run python -m scripts.inspect_best results/final_so --instance 126029 --optimizers smac-FF smac-HB
    uv run python -m scripts.inspect_best results/final_mo --instance 126029

On lcbench 126029 the best single-objective values (about 99 % accuracy)
lie at a corner of the search space: learning rate and momentum at their
upper bounds, batch size at its lower bound, and 5 layers with about 1024
units. Random search reaches about 96 %. This points to surrogate
extrapolation in a region with no training data.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.mo_analysis import nondominated


def _rounded(config: dict) -> dict:
    """Configuration with floats rounded to 5 decimals, for printing."""
    return {k: round(v, 5) if isinstance(v, float) else v for k, v in config.items()}


def best_per_run(inst_dir: Path, optimizers: list[str] | None, seeds: list[int] | None) -> None:
    """Print the best evaluation of every selected single-objective run.

    Parameters
    ----------
    inst_dir : Path
        ``<run_dir>/<scenario>/<instance>``.
    optimizers : list of str, optional
        Optimizer folders to include. Default: all.
    seeds : list of int, optional
        Seeds to include. Default: all.
    """
    for opt_dir in sorted(p for p in inst_dir.iterdir() if p.is_dir()):
        if optimizers and opt_dir.name not in optimizers:
            continue
        for path in sorted(opt_dir.glob("seed_*.json")):
            seed = int(path.stem.split("_")[1])
            if seeds is not None and seed not in seeds:
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            metric = data["meta"]["metrics"][0]
            pick = min if metric["minimize"] else max
            best = pick(data["archive"], key=lambda e: e["values"][0])
            print(
                f"{opt_dir.name:<12} seed {seed:>2}: {metric['name']} {best['values'][0]:.4f} "
                f"at fidelity {best['fidelity']}  {_rounded(best['config'])}"
            )


def reference_front(inst_dir: Path) -> None:
    """Print the points of the reference front P* of a two-objective instance.

    Parameters
    ----------
    inst_dir : Path
        ``<run_dir>/<scenario>/<instance>``.
    """
    points, sources = [], []
    names, signs = None, None
    for path in sorted(inst_dir.glob("*/seed_*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        metrics = data["meta"]["metrics"]
        names = [m["name"] for m in metrics]
        signs = np.array([1.0 if m["minimize"] else -1.0 for m in metrics])
        for entry in data["archive"]:
            points.append(np.asarray(entry["values"], dtype=float) * signs)
            sources.append((path.parent.name, path.stem, entry))
    front = {tuple(p) for p in nondominated(np.array(points))}
    seen = set()
    for p, (opt, seed, entry) in zip(points, sources):
        if tuple(p) in front and tuple(p) not in seen:
            seen.add(tuple(p))
            values = ", ".join(f"{n} {v:.4f}" for n, v in zip(names, entry["values"]))
            print(f"{opt:<14} {seed:<8} {values}  {_rounded(entry['config'])}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, help="experiment folder, e.g. results/final_so")
    parser.add_argument("--instance", required=True, help="instance ID, e.g. 126029")
    parser.add_argument("--scenario", default="lcbench")
    parser.add_argument("--optimizers", nargs="+", help="single-objective only: optimizers to show")
    parser.add_argument("--seeds", nargs="+", type=int, help="single-objective only: seeds to show")
    args = parser.parse_args(argv)

    inst_dir = args.run_dir / args.scenario / args.instance
    first = next(iter(sorted(inst_dir.glob("*/seed_*.json"))), None)
    if first is None:
        print(f"inspect_best: no result files under {inst_dir}", file=sys.stderr)
        sys.exit(1)
    n_obj = len(json.loads(first.read_text(encoding="utf-8"))["meta"]["metrics"])
    if n_obj == 1:
        best_per_run(inst_dir, args.optimizers, args.seeds)
    else:
        reference_front(inst_dir)


if __name__ == "__main__":
    main()
