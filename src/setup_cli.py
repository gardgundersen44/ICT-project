import argparse
import math
from pathlib import Path
from optimizers.random_search import RandomSearch, RandomSearchX4
from optimizers.optuna_ff import OptunaFF
from optimizers.smac_ff import SMACFF
from optimizers.smac_mf import SMACHyperband, SMACHB
from optimizers.optuna_tpe import OptunaTPE
from optimizers.dehb_mf import DEHBOptimizer
from optimizers.synetune_bohb import SynetuneBOHB
from optimizers.optuna_mo import OptunaNSGA2, OptunaMOTPE
from optimizers.smac_parego import SMACParEGO
from src.objectives import OBJECTIVES

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
DATA_DIR = PROJECT_ROOT.parent / "yahpo_data"

OPTIMIZERS = {
    "rnd": RandomSearch,
    "rnd-x4": RandomSearchX4,
    "optuna-FF": OptunaFF,
    "smac-FF": SMACFF,
    "hyperband": SMACHyperband,
    "smac-HB": SMACHB,
    "optuna-TPE": OptunaTPE,
    "dehb": DEHBOptimizer,
    "bohb": SynetuneBOHB,
    "optuna-NSGA2": OptunaNSGA2,
    "optuna-MOTPE": OptunaMOTPE,
    "smac-ParEGO": SMACParEGO
}

def non_negative(seed):
    seed = int(seed)
    if seed < 0:
        raise argparse.ArgumentTypeError(f"{seed} must be >= 0.")
    return seed

def positive_float(nmb):
    nmb = float(nmb)
    if not math.isfinite(nmb) or nmb <= 0:
        raise argparse.ArgumentTypeError(f"{nmb} must be a positive number.")
    return nmb

def validate_args(args, parser):
    if args.instances and args.suite_file:
        parser.error("Instances cannot be provided along with a custom suite. Choose either one.")
    
    if args.instances and len(args.scenario) > 1:
        parser.error("Exactly one scenario has to be defined for the provided instances.")

    check_dupl = {
        "--scenario": args.scenario,
        "--instances": args.instances,
        "--objectives": args.objectives,
        "--optimizers": args.optimizers,
        "--seeds": args.seeds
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
            parser.error(f"The optimizers {not_supported} do not support multi-objective optimization.")

    if args.out_path.exists():
        if args.out_path.is_file():
            parser.error("The path for output must be a directory, not a file.")
        
        if args.out_path.is_dir() and any(args.out_path.iterdir()):
            if not args.overwrite and not args.resume:
                parser.error("Overwrite and resume arguments cannot both be False. Please select one of them.")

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

def parse_args(argv=None):
    parser = setup_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)
    return args

def setup_parser():
    parser = argparse.ArgumentParser(
            prog="strata",
            description=(
                "STRATA: matched-budget evaluation of HPO algorithms "
                "over a benchmark suite."
            ),
            epilog="If you use this software, please cite the accompanying report.",
    )
    group_instances = parser.add_mutually_exclusive_group(required=True)
    group_rerun = parser.add_mutually_exclusive_group()

    parser.add_argument("--instances", nargs="+", help="Set of benchmark instances to run comparison on (optional).")
    group_instances.add_argument("--scenario", nargs="+", help="A benchmark scenario from YAHPO Gym to run comparison on.")
    group_instances.add_argument("--suite-file", type=Path, help="A custom benchmark suite for running comparison on.")
    parser.add_argument("--objectives", nargs="+", choices=list(OBJECTIVES), required=True, help="The metrics that HPO algorithms should optimize over.")
    parser.add_argument("--optimizers", nargs="+", choices=list(OPTIMIZERS), help="The set of optimizers to be used in the comparison. Defaults to all algorithms available for single-objective or multi-objective.")
    parser.add_argument("--seeds", nargs="+", default=[0], type=non_negative, help="The seeds to run comparisons over.")
    parser.add_argument("--budget-size", default=None, type=positive_float, help="The maximum budget each HPO algorithm can use.")
    parser.add_argument("--budget-type", default="fidelity", choices=["fidelity"], help="The unit budget is measured in.")
    parser.add_argument("--out-path", type=Path, default=RESULTS_DIR, help="The path to output the results to.")
    parser.add_argument("--data-path", type=Path, default=DATA_DIR, help="The path to the YAHPO Gym scenarios and surrogates (yahpo_gym directory).")
    group_rerun.add_argument("--overwrite", action="store_true", help="If true, overwrites any previous results.")
    group_rerun.add_argument("--resume", action="store_true", help="If true, skip runs whose results already exist.")
    parser.add_argument("--workers", type=int, default=1, help="Number of workers for parallelism.")
    
    return parser