# Utility packages.
from pathlib import Path
from src.setup_cli import parse_args
import sys

# Core packages.
from yahpo_gym import local_config
from src.suite import resolve_suite
from src.errors import SuiteError

# seed = 0
# trials = 20 + 40 *
# random_search(scenario, seed, ["16"])

# Runs the program.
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


if __name__ == "__main__":
    run()