from __future__ import annotations

import math
from argparse import ArgumentParser
from collections.abc import Callable
from contextlib import ExitStack
from itertools import product
from pathlib import Path
from unittest.mock import patch

import cocoex
import numpy as np
import optuna
import torch
from optuna._gp import gp
from optuna._gp.thread_limiting import limit_threads_in_optimization
from scipy.optimize import minimize

_DIMENSIONS = (5, 10, 20, 40)
_N_STARTUP_TRIALS = 10
_VARIANTS = tuple(product(("optuna", "hvarfner"), ("matern", "rbf")))
_RESULTS_DIR = Path("results/prior-benchmark")


class _RBFKernel:
    @staticmethod
    def apply(squared_distance: torch.Tensor) -> torch.Tensor:
        return torch.exp(-0.5 * squared_distance)


class _HvarfnerGPRegressor(gp.GPRegressor):
    def _fit_kernel_params(
        self,
        log_prior: Callable[[gp.GPRegressor], torch.Tensor],
        minimum_noise: float,
        deterministic_objective: bool,
        gtol: float,
    ) -> gp.GPRegressor:
        # Hvarfner et al. (2024) use unit kernel scale and log-normal priors.
        # Keep Optuna's warm start and optimize only the length scales and noise.
        initial_params = np.log(
            np.r_[self.inverse_squared_lengthscales.numpy(), self.noise_var.item()]
        )
        bounds = [(None, -2 * math.log(0.025))] * (len(initial_params) - 1) + [
            (math.log(minimum_noise), None)
        ]

        def loss(params: np.ndarray) -> tuple[float, np.ndarray]:
            raw = torch.from_numpy(params).requires_grad_(True)
            with torch.enable_grad():
                self.inverse_squared_lengthscales = raw[:-1].exp()
                self.noise_var = raw[-1].exp()
                value = -self.marginal_log_likelihood() - log_prior(self)
                (gradient,) = torch.autograd.grad(value, raw)
            return value.item(), gradient.numpy()

        with limit_threads_in_optimization():
            result = minimize(
                loss,
                initial_params,
                jac=True,
                bounds=bounds,
                method="L-BFGS-B",
                options={"gtol": gtol},
            )
        if not result.success:
            raise RuntimeError(f"Optimization failed: {result.message}")

        params = torch.from_numpy(result.x).exp()
        self.inverse_squared_lengthscales = params[:-1]
        self.noise_var = params[-1]
        self._cache_matrix()
        return self


def _hvarfner_log_prior(gpr: gp.GPRegressor) -> torch.Tensor:
    log_lengthscales = -0.5 * gpr.inverse_squared_lengthscales.log()
    mu = math.sqrt(2) + 0.5 * math.log(log_lengthscales.numel())
    log_noise = gpr.noise_var.log()
    return (
        (-0.5 / 3 * (log_lengthscales - mu).square() - log_lengthscales).sum()
        - 0.5 * (log_noise + 4).square()
        - log_noise
    )


def _run_study(
    objective: Callable[[optuna.Trial], float],
    seed: int,
    n_trials: int,
    prior: str,
    kernel: str,
) -> np.ndarray:
    sampler = optuna.samplers.GPSampler(seed=seed, n_startup_trials=_N_STARTUP_TRIALS)
    # Scope the Optuna 5.0 GP overrides to this serial study.
    with ExitStack() as stack:
        if kernel == "rbf":
            stack.enter_context(patch.object(gp, "Matern52Kernel", _RBFKernel))
        if prior == "hvarfner":
            stack.enter_context(patch.object(gp, "GPRegressor", _HvarfnerGPRegressor))
            sampler._log_prior = _hvarfner_log_prior
            sampler._minimum_noise = 1e-4
        study = optuna.create_study(sampler=sampler)
        study.optimize(objective, n_trials=n_trials)
    return np.array([trial.value for trial in study.trials], dtype=float)


def main(
    output_dir: Path,
    dimensions: list[int],
    function_ids: list[int],
    seeds: list[int],
    n_trials: int,
) -> None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    suite = cocoex.Suite("bbob", "", "")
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
        with suite.get_problem_by_function_dimension_instance(
            function=function_id, dimension=dimension, instance=1
        ) as problem:
            bounds = list(zip(problem.lower_bounds, problem.upper_bounds, strict=True))

            def objective(trial: optuna.Trial) -> float:
                return float(
                    problem(
                        [
                            trial.suggest_float(f"x{i}", lo, hi)
                            for i, (lo, hi) in enumerate(bounds)
                        ]
                    )
                )

            values = {
                f"{prior}_{kernel}": _run_study(
                    objective, seed, n_trials, prior, kernel
                )
                for prior, kernel in _VARIANTS
            }
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, allow_pickle=False, **values)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=_RESULTS_DIR)
    parser.add_argument("--dimensions", type=int, nargs="+", default=list(_DIMENSIONS))
    parser.add_argument(
        "--function-ids", type=int, nargs="+", default=list(range(1, 25))
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--n-trials", type=int, default=200)
    args = parser.parse_args()
    main(args.output_dir, args.dimensions, args.function_ids, args.seeds, args.n_trials)
