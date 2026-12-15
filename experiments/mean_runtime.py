from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

import optuna

from experiments._utils import extract_elapsed_time, load_journal_study


def main(run_dir: Path, n_trials: int, seeds: list[int]) -> None:
    studies = (load_journal_study(run_dir / f"seed{seed}.log") for seed in seeds)
    print(mean(float(extract_elapsed_time(study)[n_trials - 1]) for study in studies))


if __name__ == "__main__":
    parser = ArgumentParser(description="Print the mean cumulative runtime in seconds.")
    parser.add_argument("run_dir", type=Path, help="Seed journal directory.")
    parser.add_argument("n_trials", type=int, help="Trial count at which to measure.")
    parser.add_argument("seeds", nargs="+", type=int, help="Seeds to average.")
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    main(args.run_dir, args.n_trials, args.seeds)
