from __future__ import annotations

from argparse import ArgumentParser
from contextlib import nullcontext
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import optuna
import optunahub
import scipy  # noqa: F401 - warm the imports before measuring suggestion times.
import torch  # noqa: F401
from optuna._gp.acqf import LogEI
from optuna._gp.gp import GPRegressor
from optuna._gp.search_space import SearchSpace
from optuna.samplers._gp import sampler as gp_sampler

_SETUPS = ((False, 1), (False, 4), (True, 4), (False, 8), (True, 8))
_DIMENSIONS = (5, 10)
_EVALUATION_TIME = 100.0
_RESULTS_DIR = Path("results/q-benchmark")
_OPTUNAHUB_REF = "9c08e2f981260bfe24fbce7d7ee9714c4bd482ea"


def history_key(use_q: bool, workers: int) -> str:
    return f"{'qlogei' if use_q else 'logei'}_q{workers}"


def _logei_instead_of_qlogei(
    gpr: GPRegressor, search_space: SearchSpace, threshold: float, **_: object
) -> LogEI:
    # GPSampler still draws the QMC seed before invoking this factory.
    return LogEI(gpr=gpr, search_space=search_space, threshold=threshold)


def main(
    output_dir: Path,
    dimensions: list[int],
    function_ids: list[int],
    seeds: list[int],
    n_trials: int,
) -> None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    acqf_module = gp_sampler.acqf_module  # type: ignore[attr-defined]
    async_benchmark = optunahub.load_module(
        "benchmarks/async_opt_simulator", ref=_OPTUNAHUB_REF
    )
    bbob = optunahub.load_module("benchmarks/bbob", ref=_OPTUNAHUB_REF)
    for dimension, function_id, seed in product(dimensions, function_ids, seeds):
        path = (
            output_dir
            / f"trial{n_trials}"
            / f"{dimension}d"
            / f"f{function_id}-seed{seed}.npz"
        )
        if path.exists():
            continue
        print(f"Running BBOB f{function_id}, D={dimension}, seed={seed}", flush=True)
        histories: dict[str, np.ndarray] = {}
        for use_q, workers in _SETUPS:
            problem = bbob.Problem(
                function_id=function_id, dimension=dimension, instance_id=1
            )
            study = optuna.create_study(sampler=optuna.samplers.GPSampler(seed=seed))
            simulator = async_benchmark.AsyncOptBenchmarkSimulator(n_workers=workers)
            context = (
                patch.object(acqf_module, "qLogEI", _logei_instead_of_qlogei)
                if workers > 1 and not use_q
                else nullcontext()
            )
            with context:
                simulator.optimize(
                    study,
                    problem,
                    runtime_func=lambda _: _EVALUATION_TIME,
                    n_trials=n_trials,
                )
            results = simulator.get_results_from_study(study)
            histories[history_key(use_q, workers)] = np.column_stack(
                (results["cumtime"], np.asarray(results["values"])[:, 0])
            )[:n_trials]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, allow_pickle=False, **histories)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=_RESULTS_DIR)
    parser.add_argument(
        "--dimensions",
        type=int,
        nargs="+",
        choices=_DIMENSIONS,
        default=list(_DIMENSIONS),
    )
    parser.add_argument(
        "--function-ids", type=int, nargs="+", default=list(range(1, 25))
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--n-trials", type=int, default=200)
    args = parser.parse_args()
    main(args.output_dir, args.dimensions, args.function_ids, args.seeds, args.n_trials)
