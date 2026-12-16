"""Appendix tables from result meta: optimizer settings and wall times per study.

Usage
-----
    uv run python -m scripts.appendix_tables results/final_so results/final_mo --out results/appendix

Writes ``<out>/<study>_settings.csv`` (optimizer, setting, value) and
``<out>/<study>_wall_times.csv`` (n, mean, median, max, summed wall-clock hours, share),
where ``<study>`` is the run folder's name. Fails if an optimizer's settings
differ between its runs.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd


def collect(run_dir: Path) -> tuple[dict[str, dict], dict[str, list[float]], set[str]]:
    """Settings, wall times and library versions from every result file.

    Parameters
    ----------
    run_dir : Path
        Experiment folder.

    Returns
    -------
    settings : dict
        Optimizer -> its settings (identical across its runs).
    times : dict
        Optimizer -> wall time per run in seconds.
    versions : set of str
        Distinct ``meta.versions`` entries (JSON), ideally one.

    Raises
    ------
    FileNotFoundError
        If the folder has no result files.
    ValueError
        If an optimizer's settings differ between runs.
    """
    files = sorted(run_dir.rglob("seed_*.json"))
    if not files:
        raise FileNotFoundError(f"No result files under {run_dir}")
    settings: dict[str, dict] = {}
    times: dict[str, list[float]] = defaultdict(list)
    versions: set[str] = set()
    for path in files:
        meta = json.loads(path.read_text(encoding="utf-8"))["meta"]
        opt = meta["optimizer"]
        these = meta.get("optimizer_settings", {})
        if opt in settings and settings[opt] != these:
            raise ValueError(f"{path}: settings of {opt} differ from its other runs.")
        settings[opt] = these
        if "wall_time_s" in meta:
            times[opt].append(float(meta["wall_time_s"]))
        versions.add(json.dumps(meta.get("versions"), sort_keys=True))
    return settings, times, versions


def settings_table(settings: dict[str, dict]) -> pd.DataFrame:
    """Long table: one row per (optimizer, setting)."""
    rows = [
        {"optimizer": opt, "setting": key, "value": json.dumps(value)}
        for opt, s in sorted(settings.items())
        for key, value in s.items()
    ]
    return pd.DataFrame(rows, columns=["optimizer", "setting", "value"])


def wall_time_table(times: dict[str, list[float]]) -> pd.DataFrame:
    """Per optimizer: n, mean, median, max (s), summed wall-clock hours, share of total."""
    df = pd.DataFrame([{"optimizer": opt, "seconds": t} for opt, ts in times.items() for t in ts])
    out = df.groupby("optimizer")["seconds"].agg(["count", "mean", "median", "max", "sum"])
    out["wall_hours"] = out["sum"] / 3600
    out["share"] = out["sum"] / out["sum"].sum()
    return (
        out.drop(columns="sum")
        .rename(columns={"count": "n"})
        .sort_values("mean", ascending=False)
        .reset_index()
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/appendix"))
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    for run_dir in args.run_dirs:
        try:
            settings, times, versions = collect(run_dir)
        except (FileNotFoundError, ValueError) as err:
            print(f"appendix_tables: {err}", file=sys.stderr)
            sys.exit(1)
        study = run_dir.name
        settings_table(settings).to_csv(args.out / f"{study}_settings.csv", index=False)
        wt = wall_time_table(times)
        wt.to_csv(args.out / f"{study}_wall_times.csv", index=False, float_format="%.4g")

        print(
            f"== {study}: {len(settings)} optimizers, "
            f"{sum(len(t) for t in times.values())} runs with wall time"
        )
        print(wt.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
        print(f"total summed wall-clock hours: {wt['wall_hours'].sum():.2f}")
        if len(versions) == 1:
            print("versions:", json.loads(next(iter(versions))))
        else:
            print(f"WARNING: {len(versions)} different version sets in {study}")


if __name__ == "__main__":
    main()