from __future__ import annotations

from argparse import ArgumentParser, Namespace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import optuna
from matplotlib.figure import Figure

from experiments._plot import plot_results
from experiments._utils import (
    extract_constraint_values,
    extract_elapsed_time,
    extract_objective_value,
    load_journal_study,
)


def _prepare_data_single(
    study: optuna.study.Study,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    times = extract_elapsed_time(study)
    values = extract_objective_value(study)
    constraint_values = extract_constraint_values(study)

    feasible = np.all(constraint_values <= 0, axis=1)
    sign = 1 if study.direction == optuna.study.StudyDirection.MINIMIZE else -1
    best_values = sign * np.minimum.accumulate(
        np.where(feasible, sign * values, np.inf)
    )
    best_values[~np.isfinite(best_values)] = np.nan
    violation = np.maximum(constraint_values, 0).sum(axis=1)
    feasible_run = np.maximum.accumulate(feasible).astype(float)
    return times, best_values, violation, feasible_run


def _prepare_data(
    studies: list[optuna.study.Study],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    times, values, violations, feasible_runs = zip(
        *[_prepare_data_single(study) for study in studies]
    )
    return (
        np.stack(times),
        np.stack(values),
        np.stack(violations),
        np.stack(feasible_runs),
    )


def _prepare_data_by_sampler(
    studies: list[optuna.study.Study],
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    data: dict[str, list[optuna.study.Study]] = {}
    for study in studies:
        data.setdefault(study.user_attrs["sampler"], []).append(study)
    return {sampler: _prepare_data(runs) for sampler, runs in data.items()}


def _save_figure(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)


def main(args: Namespace) -> None:
    groups = [
        [load_journal_study(path) for path in paths] for paths in args.sampler_logs
    ]
    data = [_prepare_data_by_sampler(studies) for studies in groups]
    constrained = any(
        study.trials[0].constraints for studies in groups for study in studies
    )
    figsize = (6 * len(groups), 4)

    fig = plot_results(
        [
            {sampler: metrics[0] for sampler, metrics in target.items()}
            for target in data
        ],
        figsize=figsize,
        ylabel="Elapsed Time / s",
        accumulate=False,
    )
    _save_figure(fig, args.output_dir / "runtime.pdf")

    fig = plot_results(
        [
            {sampler: metrics[1] for sampler, metrics in target.items()}
            for target in data
        ],
        figsize=figsize,
        ylabel="Best Feasible Objective Value"
        if constrained
        else "Best Objective Value",
        accumulate=False,
        legend_loc="upper right",
        ignore_non_finite=True,
    )
    _save_figure(fig, args.output_dir / "values.pdf")

    if constrained:
        fig = plot_results(
            [
                {sampler: metrics[2] for sampler, metrics in target.items()}
                for target in data
            ],
            figsize=figsize,
            ylabel="Best Constraint Violation",
            accumulate=True,
            legend_loc="upper right",
        )
        _save_figure(fig, args.output_dir / "constraint_violations.pdf")

        fig = plot_results(
            [
                {sampler: metrics[3] for sampler, metrics in target.items()}
                for target in data
            ],
            figsize=figsize,
            ylabel="Feasible Run Rate",
            accumulate=False,
            legend_loc="lower right",
        )
        for ax in fig.axes:
            ax.set_ylim(-0.05, 1.05)
        _save_figure(fig, args.output_dir / "feasibility.pdf")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--sampler-logs",
        type=Path,
        nargs="+",
        action="append",
        required=True,
        help="Journal files to aggregate by sampler. Repeat for separate panels.",
    )
    parser.add_argument("--out-dir", type=Path, default="figures")
    main(parser.parse_args())
