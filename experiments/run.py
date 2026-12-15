from __future__ import annotations

import json
from argparse import ArgumentParser, Namespace
from pathlib import Path

import optuna
import optuna_integration
import optunahub
import torch
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend


def main(args: Namespace) -> None:
    config = {
        "experiment_name": args.experiment_name,
        "problem": args.problem,
        "problem_class": args.problem_class,
        "problem_kwargs": args.problem_kwargs,
        "optunahub_ref": args.optunahub_ref,
        "sampler": args.sampler,
        "n_trials": args.n_trials,
        "timeout": args.timeout,
        "seed": args.seed,
    }
    save_path = (
        Path(args.output_dir)
        / args.experiment_name
        / f"{args.sampler}_trial{args.n_trials}"
        / f"seed{args.seed}.log"
    )
    if save_path.exists():
        print(f"{save_path} already exists. Skipping...")
        return

    module = optunahub.load_module(args.problem, ref=args.optunahub_ref)
    objective = getattr(module, args.problem_class)(**args.problem_kwargs)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sampler = {  # type: ignore
        "gp": optuna.samplers.GPSampler,
        "tpe": optuna.samplers.TPESampler,
        "random": optuna.samplers.RandomSampler,
        "botorch": lambda seed: optuna_integration.BoTorchSampler(
            seed=seed, device=device
        ),
    }[args.sampler](seed=args.seed)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        sampler=sampler,
        directions=objective.directions,
        storage=JournalStorage(JournalFileBackend(str(save_path))),
        study_name=save_path.stem,
    )
    for key, value in config.items():
        study.set_user_attr(key, value)
    print(f"Running {args.problem}.{args.problem_class}: {save_path}")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--problem", required=True, help="OptunaHub module path.")
    parser.add_argument(
        "--problem-class", default="Problem", help="Problem class name."
    )
    parser.add_argument(
        "--problem-kwargs",
        type=json.loads,
        default="{}",
        help="Problem constructor keyword arguments as a JSON object.",
    )
    parser.add_argument(
        "--optunahub-ref",
        default="main",
        help="OptunaHub registry branch, tag, or commit SHA.",
    )
    parser.add_argument(
        "--experiment-name",
        required=True,
        help="Experiment directory under --output-dir.",
    )
    parser.add_argument(
        "--sampler", choices=["gp", "tpe", "random", "botorch"], default="gp"
    )
    parser.add_argument("--n-trials", type=int, default=200)
    parser.add_argument(
        "--timeout",
        type=float,
        help="Time limit in seconds. The active trial is allowed to finish.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--timezone", default="Asia/Tokyo")
    main(parser.parse_args())
