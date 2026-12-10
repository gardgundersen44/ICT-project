"""Command-line interface of ``run.py``: arguments, registry and the first two levels of checks.

Arguments are checked in three levels, from cheap to expensive:

1. Type functions (``non_negative``, ``positive_float``) check single values
   while argparse reads them.
2. ``validate_args`` checks combinations of arguments and the file system,
   before anything is loaded.
3. ``src.suite.resolve_suite`` checks against YAHPO itself (scenarios,
   instances, objectives and fidelities) and raises ``SuiteError``.

This module also holds the optimizer registry ``OPTIMIZERS`` and the default
project paths.
"""

import argparse
import math
from pathlib import Path

from optimizers.dehb_mf import DEHBOptimizer
from optimizers.optuna_ff import OptunaFF
from optimizers.optuna_mo import OptunaMOTPE, OptunaNSGA2
from optimizers.optuna_tpe import OptunaTPE
from optimizers.random_search import RandomSearch, RandomSearchX4
from optimizers.smac_ff import SMACFF
from optimizers.smac_mf import SMACHB, SMACHyperband
from optimizers.smac_parego import SMACParEGO
from optimizers.synetune_bohb import SynetuneBOHB
from src.objectives import OBJECTIVES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
"""The project folder (parent of ``src``)."""

RESULTS_DIR = PROJECT_ROOT / "results"
"""Default output folder (``--out-path``)."""

DATA_DIR = PROJECT_ROOT.parent / "yahpo_data"
"""Default YAHPO Gym data folder (``--data-path``), next to the project folder."""

OPTIMIZERS = {
    # Baselines.
    "rnd": RandomSearch,
    "rnd-x4": RandomSearchX4,
    # Single-objective, full fidelity.
    "optuna-FF": OptunaFF,
    "smac-FF": SMACFF,
    # Single-objective, multi-fidelity.
    "hyperband": SMACHyperband,
    "smac-HB": SMACHB,
    "optuna-TPE": OptunaTPE,
    "dehb": DEHBOptimizer,
    "bohb": SynetuneBOHB,
    # Multi-objective, full fidelity.
    "optuna-NSGA2": OptunaNSGA2,
    "optuna-MOTPE": OptunaMOTPE,
    "smac-ParEGO": SMACParEGO,
}
"""Optimizer key (as used on the command line and in result paths) -> class.

Each class declares what it supports through the flags ``single_objective``,
``multi_objective`` and ``multi_fidelity``. Registering a class here is
enough to put it under the contract tests in ``tests/test_optimizers.py``.
"""


def non_negative(seed: str) -> int:
    """Argparse type for seeds: an integer >= 0.

    Raises
    ------
    argparse.ArgumentTypeError
        If the value is negative.
    """
    seed = int(seed)
    if seed < 0:
        raise argparse.ArgumentTypeError(f"{seed} must be >= 0.")
    return seed


def positive_float(nmb: str) -> float:
    """Argparse type for budgets: a finite number > 0.

    Raises
    ------
    argparse.ArgumentTypeError
        If the value is not finite or not positive.
    """
    nmb = float(nmb)
    if not math.isfinite(nmb) or nmb <= 0:
        raise argparse.ArgumentTypeError(f"{nmb} must be a positive number.")
    return nmb


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Check combinations of arguments and paths (level 2), filling in defaults.

    Checks run before any YAHPO model is loaded:

    - ``--instances`` needs exactly one ``--scenario`` and no ``--suite-file``.
    - No list argument contains duplicates.
    - Without ``--optimizers``, every optimizer supporting the number of
      objectives is selected. With it, each must support that number.
    - A non-empty output folder needs ``--overwrite`` or ``--resume``.
    - ``--overwrite`` is refused for the project folder or its parents.
    - ``--workers`` is at least 1 and the data folder and suite file exist.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed arguments. ``args.optimizers`` is filled in if it was omitted.
    parser : argparse.ArgumentParser
        Used to report errors (``parser.error`` exits with code 2).
    """
    if args.instances and args.suite_file:
        parser.error("Instances cannot be provided along with a custom suite. Choose either one.")

    if args.instances and len(args.scenario) > 1:
        parser.error("Exactly one scenario has to be defined for the provided instances.")

    check_dupl = {
        "--scenario": args.scenario,
        "--instances": args.instances,
        "--objectives": args.objectives,
        "--optimizers": args.optimizers,
        "--seeds": args.seeds,
    }
    for name, values in check_dupl.items():
        if values is None:
            continue
        if len(values) != len(set(values)):
            parser.error(f"The argument {name} contains duplicates {values}.")

    multi = len(args.objectives) > 1
    if args.optimizers is None:
        if multi:
            args.optimizers = [name for name, cls in OPTIMIZERS.items() if cls.multi_objective]
        else:
            args.optimizers = [name for name, cls in OPTIMIZERS.items() if cls.single_objective]
    elif multi:
        not_supported = [name for name in args.optimizers if not OPTIMIZERS[name].multi_objective]
        if not_supported:
            parser.error(
                f"The optimizers {not_supported} do not support multi-objective optimization."
            )

    if args.out_path.exists():
        if args.out_path.is_file():
            parser.error("The path for output must be a directory, not a file.")

        if args.out_path.is_dir() and any(args.out_path.iterdir()):
            if not args.overwrite and not args.resume:
                parser.error(
                    "Overwrite and resume arguments cannot both be False. Please select one of them."
                )

    if args.overwrite:
        out = args.out_path.resolve()
        if out == PROJECT_ROOT or out in PROJECT_ROOT.parents:
            parser.error(f"refusing to overwrite {args.out_path}: it contains the project.")

    if args.workers < 1:
        parser.error("--workers must be at least 1.")

    if not args.data_path.is_dir():
        parser.error("Could not find the YAHPO-Gym data folder.")

    if args.suite_file is not None:
        if not args.suite_file.is_file():
            parser.error("Could not find the file containing the benchmark suite.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse and validate the command line (levels 1 and 2).

    Parameters
    ----------
    argv : list of str, optional
        Arguments to parse. None reads ``sys.argv`` (tests pass a list).

    Returns
    -------
    argparse.Namespace
        Validated arguments with defaults filled in.
    """
    parser = setup_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    return args


def setup_parser() -> argparse.ArgumentParser:
    """Build the argument parser of ``run.py``.

    Returns
    -------
    argparse.ArgumentParser
        Parser with all arguments, without validation.
    """
    parser = argparse.ArgumentParser(
        prog="strata",
        description="STRATA: matched-budget evaluation of HPO algorithms over a benchmark suite.",
        epilog="If you use this software, please cite the accompanying report.",
    )
    group_instances = parser.add_mutually_exclusive_group(required=True)
    group_rerun = parser.add_mutually_exclusive_group()

    parser.add_argument(
        "--instances",
        nargs="+",
        help="Instances of the scenario to run on (optional; default: all).",
    )
    group_instances.add_argument(
        "--scenario", nargs="+", help="YAHPO Gym scenario(s) to run on, e.g. lcbench."
    )
    group_instances.add_argument(
        "--suite-file",
        type=Path,
        help="TOML file defining a custom suite of scenarios and instances.",
    )
    parser.add_argument(
        "--objectives",
        nargs="+",
        choices=list(OBJECTIVES),
        required=True,
        help="Canonical objective(s) to optimize; two or more make the run multi-objective.",
    )
    parser.add_argument(
        "--optimizers",
        nargs="+",
        choices=list(OPTIMIZERS),
        help="Optimizers to compare. Default: all that support the number of objectives.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=[0],
        type=non_negative,
        help="Seeds to run for every (instance, optimizer) pair.",
    )
    parser.add_argument(
        "--budget-size",
        default=None,
        type=positive_float,
        help="Budget in full-evaluation units. Default: YAHPO's ceil(20 + 40 * sqrt(d)).",
    )
    parser.add_argument(
        "--budget-type",
        default="fidelity",
        choices=["fidelity"],
        help="Unit of the budget (only fidelity-based budgets are supported).",
    )
    parser.add_argument(
        "--out-path", type=Path, default=RESULTS_DIR, help="Folder for the result files."
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DATA_DIR,
        help="Folder with the YAHPO Gym scenarios and surrogates (yahpo_data).",
    )
    group_rerun.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete the output folder first, then run everything.",
    )
    group_rerun.add_argument(
        "--resume", action="store_true", help="Skip runs whose result file already exists."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes (1: run in this process).",
    )

    return parser
