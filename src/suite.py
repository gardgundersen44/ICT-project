from dataclasses import dataclass
from pathlib import Path
import math
import tomllib
from yahpo_gym import list_scenarios, BenchmarkSet
from ConfigSpace.hyperparameters import Constant
from src.errors import SuiteError
from src.objectives import resolve_objectives, Column
from src.fidelity import resolve_fidelity
from src.bench import make_bench

@dataclass(frozen=True)
class Task:
    scenario: str
    instance: str
    #rho: float | None = None

@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    fidelity_params: tuple[str, ...]
    fidelity_param: str # the chosen fidelity parameter.
    metrics: tuple[Column, ...]
    dim: int
    budget: float

@dataclass(frozen=True)
class Suite:
    tasks: tuple[Task, ...]
    scenarios: dict[str, ScenarioSpec]

def yahpo_budget(dim: int) -> int:
    return math.ceil(20 + 40 * math.sqrt(dim))

def load_suite_file(path: Path) -> dict[str, tuple[str, ...] | None]:
    with path.open("rb") as f:
        try:
            data = tomllib.load(f)
        except tomllib.TOMLDecodeError as err:
            raise SuiteError(f"{path}: TOML file is invalid (err: {err}).") from err

    if "scenarios" not in data:
        raise SuiteError(f"{path}: Missing the [scenarios] table.")

    scenarios = data["scenarios"]

    if not isinstance(scenarios, dict):
        raise SuiteError(f"{path}: [scenarios] must be a table.")

    if not scenarios:
        raise SuiteError(f"{path}: The suite does not contain any scenarios.")

    result = {}
    for name, value in scenarios.items():
        if value == "all":
            result[name] = None
        elif isinstance(value, list):
            if not value: 
                raise SuiteError(f"{path}: The scenario {name} does not contain any instances.")

            recorded = []
            duplicate_instances = []
            for inst in value:
                if not isinstance(inst, (str, int)) or isinstance(inst, bool):
                    raise SuiteError(f"{path}: The instance {inst} in scenario {name} must be a string or integer.")

                inst = str(inst)
                if inst in recorded:
                    duplicate_instances.append(inst)
                recorded.append(inst)
            if duplicate_instances:
                raise SuiteError(f"{path}: The scenario {name} contains the duplicate instances {sorted(set(duplicate_instances))}.")

            result[name] = tuple(recorded)
        else:
            raise SuiteError(f"{path}: The scenario {name} must be defined with \"all\" or as a list of instances.")
    return result
            
def requested_instances(args) -> dict[str, tuple[str, ...] | None]:
    if args.suite_file is not None:
        return load_suite_file(args.suite_file)
    if args.instances is not None:
        return {args.scenario[0]: tuple(args.instances)}
    return {name: None for name in args.scenario}

def check_scenario(name: str, data_path: Path, acceptable_scenarios: list[str]) -> None:
    if name not in acceptable_scenarios:
        raise SuiteError(f"Unknown scenario {name!r}. Choose from: {','.join(acceptable_scenarios)}")

    if not (data_path / name).is_dir():
        raise SuiteError(f"No data folder in {data_path} found for the scenario {name}.")

def make_spec(name: str, bench: BenchmarkSet, objectives: list[str], instance: str, budget_size: float | None) -> ScenarioSpec:
    fidelity_params = tuple(bench.get_fidelity_space().get_hyperparameter_names())
    fidelity_param = resolve_fidelity(name, list(fidelity_params))
    metrics = resolve_objectives(name, objectives, bench.config.y_names)

    # set_instance turns the instance parameter into a Constant, skip this in the count of dim.
    bench.set_instance(instance)
    cs = bench.get_opt_space(drop_fidelity_params=True)
    dim = sum(1 for hp in cs.get_hyperparameters() if not isinstance(hp, Constant))
    budget = budget_size if budget_size is not None else yahpo_budget(dim)

    return ScenarioSpec(
        name=name,
        fidelity_params=fidelity_params,
        fidelity_param=fidelity_param,
        metrics=metrics,
        dim=dim,
        budget=budget
    )

def resolve_suite(args) -> Suite:
    suite = requested_instances(args)
    acceptable_scenarios = list_scenarios()
    resolved = {}
    specs = {}

    for name in suite:
        check_scenario(name, args.data_path, acceptable_scenarios)

    for name in suite:
        bench = make_bench(scenario=name)
        available = set(bench.instances)

        instances = suite[name]
        if instances is None:
            instances = tuple(bench.instances)
        else:
            missing_instances = [inst for inst in instances if inst not in available]
            if len(missing_instances) > 0:
                raise SuiteError(f"The instances: {','.join(missing_instances)} are not present in the scenario {name}.")
        resolved[name] = instances
        specs[name] = make_spec(name, bench, args.objectives, instances[0], args.budget_size)

    tasks = tuple(Task(name, inst) for name, insts in resolved.items() for inst in insts)
    return Suite(tasks, specs)
        

    

