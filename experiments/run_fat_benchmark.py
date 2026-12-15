from __future__ import annotations

import math
from argparse import ArgumentParser
from collections.abc import Callable
from contextlib import nullcontext
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import optuna
import torch
from botorch.utils.safe_math import fatmin, log_fatplus, log_softplus, smooth_amin
from optproblems.wfg import WFG
from optuna._gp import acqf
from optuna.visualization._hypervolume_history import _get_hypervolume_history_info

type Setup = tuple[str, float, float]

_TEMPERATURES = tuple(product((1e-3, 1e-6), (1e-2, 1e-4)))
_SETUPS: tuple[Setup, ...] = (
    ("hard", 0.0, 0.0),
    *(
        (operator, relu, minimum)
        for relu, minimum in _TEMPERATURES
        for operator in ("soft", "fat")
    ),
)
_FUNCTION_IDS = tuple(range(1, 10))
_N_OBJECTIVES = (2, 3)
_N_STARTUP_TRIALS = 10
_RESULTS_DIR = Path("results/fat-benchmark")


def history_key(setup: Setup) -> str:
    operator, tau_relu, tau_min = setup
    return f"{operator}_{tau_relu:g}_{tau_min:g}"


def _make_logehvi(
    operator: str, tau_relu: float, tau_min: float
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    # Ament et al. (2023), Appendix A. Use the q=1 form with box decomposition.
    log_relu, smooth_min = (
        (log_softplus, smooth_amin) if operator == "soft" else (log_fatplus, fatmin)
    )

    def logehvi(
        Y_post: torch.Tensor,  # noqa: N803 - keyword used by Optuna's LogEHVI.
        non_dominated_box_lower_bounds: torch.Tensor,
        non_dominated_box_intervals: torch.Tensor,
    ) -> torch.Tensor:
        log_improvement = log_relu(
            Y_post.unsqueeze(-2) - non_dominated_box_lower_bounds, tau=tau_relu
        )
        log_intervals = non_dominated_box_intervals.clamp_max(1e10).log()
        log_hvi = smooth_min(
            torch.stack(
                [log_improvement, log_intervals.expand_as(log_improvement)], dim=-1
            ),
            dim=-1,
            tau=tau_min,
        ).sum(dim=-1)
        return torch.logsumexp(log_hvi, dim=(-2, -1)) - math.log(Y_post.shape[-2])

    return logehvi


def _run_study(
    objective: Callable[[optuna.Trial], list[float]],
    seed: int,
    n_trials: int,
    reference_point: np.ndarray,
    setup: Setup,
) -> np.ndarray:
    study = optuna.create_study(
        sampler=optuna.samplers.GPSampler(
            seed=seed, n_startup_trials=_N_STARTUP_TRIALS
        ),
        directions=["minimize"] * len(reference_point),
    )
    context = (
        nullcontext()
        if setup[0] == "hard"
        else patch.object(acqf, "logehvi", _make_logehvi(*setup))
    )
    with context:
        study.optimize(objective, n_trials=n_trials)
    return np.asarray(_get_hypervolume_history_info(study, reference_point).values)


def main(
    output_dir: Path,
    n_objectives: list[int],
    function_ids: list[int],
    seeds: list[int],
    n_trials: int,
) -> None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    problems = {m: WFG(num_objectives=m, num_variables=10, k=4) for m in n_objectives}
    for m, function_id, seed in product(n_objectives, function_ids, seeds):
        path = (
            output_dir
            / f"trial{n_trials}"
            / f"{m}obj"
            / f"f{function_id}-seed{seed}.npz"
        )
        if path.exists():
            continue
        print(f"Running WFG{function_id}, M={m}, seed={seed}", flush=True)
        problem = problems[m][function_id - 1]
        bounds = list(zip(problem.min_bounds, problem.max_bounds, strict=True))
        reference_point = 3.0 + 2.0 * np.arange(m)

        def objective(trial: optuna.Trial) -> list[float]:
            params = [
                trial.suggest_float(f"x{i}", lo, hi)
                for i, (lo, hi) in enumerate(bounds)
            ]
            return list(problem(params))

        values = {
            history_key(setup): _run_study(
                objective, seed, n_trials, reference_point, setup
            )
            for setup in _SETUPS
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, allow_pickle=False, **values)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=_RESULTS_DIR)
    parser.add_argument(
        "--n-objectives",
        type=int,
        nargs="+",
        choices=_N_OBJECTIVES,
        default=list(_N_OBJECTIVES),
    )
    parser.add_argument(
        "--function-ids",
        type=int,
        nargs="+",
        choices=_FUNCTION_IDS,
        default=list(_FUNCTION_IDS),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    parser.add_argument("--n-trials", type=int, default=200)
    args = parser.parse_args()
    main(
        args.output_dir, args.n_objectives, args.function_ids, args.seeds, args.n_trials
    )
