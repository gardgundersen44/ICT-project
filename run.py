# Utility packages.
from pathlib import Path
import sys
import shutil

# Core packages.
from yahpo_gym import local_config, BenchmarkSet
from src.suite import resolve_suite, Suite
from src.errors import SuiteError
from src.setup_cli import PROJECT_ROOT, OPTIMIZERS, parse_args
from src.results import result_path, write_result, build_meta
from src.evaluator import Evaluator

# Run the pipeline.
def run():
    args = parse_args()
    
    # Initialization for YAHPO Gym.
    local_config.init_config()
    local_config.set_data_path(args.data_path)
    
    try:
        suite = resolve_suite(args)
    except SuiteError as err:
        print(f"strata: error: {err}", file=sys.stderr)
        sys.exit(1)

    run_suite(suite, args)

def run_suite(suite: Suite, args) -> None:
    # Overwrite older results if path matches what is expected. 
    if args.overwrite and args.out_path.exists():
        print(f"Removing existing results in {args.out_path}.")
        shutil.rmtree(args.out_path)

    nmb_of_iterations = len(suite.tasks) * len(args.optimizers) * len(args.seeds)
    counter = 0
    for name, spec in suite.scenarios.items():
        bench = BenchmarkSet(name)
        tasks = [t for t in suite.tasks if t.scenario == name]
        for task in tasks:
            for opt in args.optimizers:
                for seed in args.seeds:
                    counter += 1
                    path = result_path(args.out_path, task, opt, seed)

                    # Only checks that the file exists, not if it was produced with the same settings (will be adressed later).
                    if args.resume and path.exists():
                        print(f"[{counter}/{nmb_of_iterations}] {task.scenario}/{task.instance} {opt} seed={seed}. (skipped, already exists)")
                        continue
                    print(f"[{counter}/{nmb_of_iterations}] {task.scenario}/{task.instance} {opt} seed={seed}.")

                    evaluator = Evaluator(bench, task, spec)
                    OPTIMIZERS[opt]().optimize(evaluator, seed)
                    write_result(path, build_meta(task, spec, opt, seed, evaluator), evaluator.archive)

if __name__ == "__main__":
    run()