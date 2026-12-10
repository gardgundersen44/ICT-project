"""Resolve the command line into a suite of tasks (level 3 of the argument checks).

A suite is a set of (scenario, instance) pairs, possibly from several
scenarios. It comes from ``--scenario`` (all instances), ``--scenario`` with
``--instances``, or a TOML ``--suite-file``. This module checks the request
against YAHPO itself and builds one ``ScenarioSpec`` per scenario with its
metrics, fidelity, dimension and budget. Every problem raises ``SuiteError``.

All scenario names are checked before any surrogate model is loaded, so a
typo fails fast. Instance order follows YAHPO's own list, which keeps runs
deterministic.
"""

import argparse
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path

from ConfigSpace.hyperparameters import Constant
from yahpo_gym import BenchmarkSet, list_scenarios

from src.bench import make_bench
from src.errors import SuiteError
from src.fidelity import resolve_fidelity
from src.objectives import Column, resolve_objectives


@dataclass(frozen=True)
class Task:
    """One instance to optimize on.

    Attributes
    ----------
    scenario : str
        YAHPO scenario name, e.g. ``"lcbench"``.
    instance : str
        Instance ID within the scenario, e.g. ``"126029"``.
    """

    scenario: str
    instance: str


@dataclass(frozen=True)
class ScenarioSpec:
    """Everything a run needs to know about its scenario.

    Attributes
    ----------
    name : str
        YAHPO scenario name.
    fidelity_params : tuple of str
        All fidelity parameters of the scenario.
    fidelity_param : str
        The chosen fidelity parameter (see ``src.fidelity``).
    metrics : tuple of Column
        Objectives to optimize, in command-line order.
    dim : int
        Number of hyperparameters that are not constant, fidelities excluded.
    budget : float
        Budget in full-evaluation units.
    """

    name: str
    fidelity_params: tuple[str, ...]
    fidelity_param: str
    metrics: tuple[Column, ...]
    dim: int
    budget: float


@dataclass(frozen=True)
class Suite:
    """The resolved suite.

    Attributes
    ----------
    tasks : tuple of Task
        All (scenario, instance) pairs, in YAHPO's instance order.
    scenarios : dict of str to ScenarioSpec
        One specification per scenario in the suite.
    """

    tasks: tuple[Task, ...]
    scenarios: dict[str, ScenarioSpec]


def yahpo_budget(dim: int) -> int:
    """YAHPO Gym's budget for a search space of dimension ``dim``.

    ``ceil(20 + 40 * sqrt(dim))`` full-fidelity evaluations, as in the paper.
    lcbench has dim = 7, which gives 126.

    Parameters
    ----------
    dim : int
        Number of non-constant hyperparameters, fidelities excluded.

    Returns
    -------
    int
        Budget in full-evaluation units.
    """
    return math.ceil(20 + 40 * math.sqrt(dim))


def load_suite_file(path: Path) -> dict[str, tuple[str, ...] | None]:
    """Read a suite from a TOML file.

    The file needs a ``[scenarios]`` table. Each key is a scenario and each
    value is either ``"all"`` or a non-empty list of instances. Integer
    instances are converted to strings::

        [scenarios]
        lcbench = [126029, 167168]
        rbv2_svm = "all"

    Parameters
    ----------
    path : Path
        The suite file.

    Returns
    -------
    dict
        Scenario -> tuple of instances, or None for all instances.

    Raises
    ------
    SuiteError
        If the TOML is invalid, the table is missing or empty, a value has the
        wrong form, or a scenario lists an instance twice.
    """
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
                    raise SuiteError(
                        f"{path}: The instance {inst} in scenario {name} must be a string or integer."
                    )

                inst = str(inst)
                if inst in recorded:
                    duplicate_instances.append(inst)
                recorded.append(inst)
            if duplicate_instances:
                raise SuiteError(
                    f"{path}: The scenario {name} contains the duplicate instances "
                    f"{sorted(set(duplicate_instances))}."
                )

            result[name] = tuple(recorded)
        else:
            raise SuiteError(
                f'{path}: The scenario {name} must be defined with "all" or as a list of instances.'
            )
    return result


def requested_instances(args: argparse.Namespace) -> dict[str, tuple[str, ...] | None]:
    """The scenarios and instances requested on the command line.

    Parameters
    ----------
    args : argparse.Namespace
        Validated arguments (``suite_file``, ``scenario``, ``instances``).

    Returns
    -------
    dict
        Scenario -> tuple of instances, or None for all instances.
    """
    if args.suite_file is not None:
        return load_suite_file(args.suite_file)
    if args.instances is not None:
        return {args.scenario[0]: tuple(args.instances)}
    return {name: None for name in args.scenario}


def check_scenario(name: str, data_path: Path, acceptable_scenarios: list[str]) -> None:
    """Check that a scenario exists in YAHPO and has a data folder.

    Raises
    ------
    SuiteError
        If the name is unknown or ``data_path / name`` is missing.
    """
    if name not in acceptable_scenarios:
        raise SuiteError(
            f"Unknown scenario {name!r}. Choose from: {','.join(acceptable_scenarios)}"
        )

    if not (data_path / name).is_dir():
        raise SuiteError(f"No data folder in {data_path} found for the scenario {name}.")


def make_spec(
    name: str,
    bench: BenchmarkSet,
    objectives: list[str],
    instance: str,
    budget_size: float | None,
) -> ScenarioSpec:
    """Build the specification of one scenario.

    The dimension is counted on one instance's search space after
    ``set_instance``. That call turns the instance parameter into a
    ``Constant``, and constants are not counted. Within a scenario every
    instance has the same space, so the first instance is used.

    Parameters
    ----------
    name : str
        YAHPO scenario name.
    bench : BenchmarkSet
        The scenario's benchmark.
    objectives : list of str
        Canonical objective names.
    instance : str
        Instance used to count the dimension.
    budget_size : float or None
        Budget from ``--budget-size``. None uses ``yahpo_budget(dim)``.

    Returns
    -------
    ScenarioSpec

    Raises
    ------
    SuiteError
        If the chosen fidelity or an objective is not available for the scenario.
    """
    fidelity_params = tuple(bench.get_fidelity_space().get_hyperparameter_names())
    fidelity_param = resolve_fidelity(name, list(fidelity_params))
    metrics = resolve_objectives(name, objectives, bench.config.y_names)

    # set_instance turns the instance parameter into a Constant, so it is not counted in dim.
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
        budget=budget,
    )


def resolve_suite(args: argparse.Namespace) -> Suite:
    """Resolve the command line into a ``Suite``, checked against YAHPO.

    All scenario names and data folders are checked first. Only then is each
    scenario's benchmark loaded, its instances checked and its specification
    built.

    Parameters
    ----------
    args : argparse.Namespace
        Validated arguments from ``parse_args``.

    Returns
    -------
    Suite

    Raises
    ------
    SuiteError
        On an unknown scenario, a missing data folder, unknown instances, an
        objective or fidelity not available for a scenario, or an invalid
        suite file.
    """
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
            if missing_instances:
                raise SuiteError(
                    f"The instances: {','.join(missing_instances)} are not present in the scenario {name}."
                )
        resolved[name] = instances
        specs[name] = make_spec(name, bench, args.objectives, instances[0], args.budget_size)

    tasks = tuple(Task(name, inst) for name, insts in resolved.items() for inst in insts)
    return Suite(tasks, specs)
