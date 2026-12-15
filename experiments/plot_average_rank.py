from __future__ import annotations

from argparse import ArgumentParser
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import optuna
from optuna._hypervolume import compute_hypervolume
from optuna.trial import TrialState
from scipy.stats import rankdata

from experiments._plot import _COLORS, _LABELS, _MARKERS, _ZORDER, trial_ticks
from experiments._utils import load_journal_study

_SAMPLERS = ("gp", "botorch", "tpe", "random")
_SEEDS = range(42, 47)
_N_TRIALS = 200
_SUITES = {
    "bbob": ("BBOB", (5, 10, 20)),
    "bbob_constrained": ("Constrained BBOB", (5, 10, 20)),
    "wfg": ("WFG", (6, 10, 20)),
}


def _journal_values(journal: Path) -> np.ndarray:
    study = load_journal_study(journal)
    trials = study.get_trials(deepcopy=False)
    if len(trials) != _N_TRIALS:
        raise ValueError(
            f"Expected {_N_TRIALS} trials in {journal}, found {len(trials)}"
        )

    values = np.full((_N_TRIALS, len(study.directions)), np.inf)
    for trial in trials:
        if (
            trial.values is not None
            and trial.state == TrialState.COMPLETE
            and all(value <= 0 for value in trial.constraints.values())
        ):
            values[trial.number] = trial.values
    return values


def _hypervolume_history(values: np.ndarray) -> np.ndarray:
    # OptunaHub's WFG Problem.reference_point is (3, 5, ..., 2M + 1).
    reference = 3.0 + 2.0 * np.arange(values.shape[1])
    eligible = np.all(values < reference, axis=1)
    history = np.zeros(len(values))
    for index in np.flatnonzero(eligible):
        points = values[: index + 1][eligible[: index + 1]]
        if not np.any(np.all(points[:-1] <= points[-1], axis=1)):
            history[index] = compute_hypervolume(points, reference)
    return np.maximum.accumulate(history)


def _sampler_losses(run_dir: Path, *, all_seeds: bool) -> np.ndarray:
    journals = (
        sorted(run_dir.glob("seed*.log"))
        if all_seeds
        else [run_dir / f"seed{seed}.log" for seed in _SEEDS]
    )
    values = np.stack([_journal_values(journal) for journal in journals])
    if values.shape[-1] == 1:
        return np.minimum.accumulate(values[..., 0], axis=-1)
    return -np.stack([_hypervolume_history(run) for run in values])


def _all_seed_ranks(losses: list[np.ndarray]) -> np.ndarray:
    ranks = np.ones((len(losses), losses[0].shape[-1]))
    for i, j in combinations(range(len(losses)), 2):
        a = losses[i][:, None, :]
        b = losses[j][None, :, :]
        outranked = ((b < a) + 0.5 * (b == a)).mean(axis=(0, 1))
        ranks[i] += outranked
        ranks[j] += 1 - outranked
    return ranks


def _problem_ranks(problem: Path, *, all_seeds: bool) -> np.ndarray:
    losses = [
        _sampler_losses(problem / f"{sampler}_trial{_N_TRIALS}", all_seeds=all_seeds)
        for sampler in _SAMPLERS
    ]
    if all_seeds:
        return _all_seed_ranks(losses)
    return rankdata(losses, axis=0, method="average").mean(axis=1)


def _average_ranks(
    suite_dir: Path,
    dimensions: list[int | None],
    *,
    all_seeds: bool,
    n_objectives: int | None = None,
) -> dict[int | None, np.ndarray]:
    dimension_tags = {f"dim{dimension}" for dimension in dimensions}
    ranks = {
        path: _problem_ranks(path, all_seeds=all_seeds)
        for path in sorted(suite_dir.glob("fn*"))
        if path.is_dir()
        and (n_objectives is None or f"obj{n_objectives}" in path.name.split("_"))
        and (None in dimensions or dimension_tags.intersection(path.name.split("_")))
    }
    return {
        dimension: np.mean(
            [
                values
                for path, values in ranks.items()
                if dimension is None or f"dim{dimension}" in path.name.split("_")
            ],
            axis=0,
        )
        for dimension in dimensions
    }


def main(
    results_dir: Path,
    output: Path,
    *,
    by_dimension: bool = False,
    all_seeds: bool = False,
    include_overall: bool = False,
) -> None:
    by_dimension = by_dimension or include_overall
    suite_groups = [
        (suite, title, dimensions, n_objectives)
        for suite, (title, dimensions) in _SUITES.items()
        for n_objectives in ((2, 3) if suite == "wfg" else (None,))
    ]
    panels: list[tuple[str, int | None, np.ndarray]] = []
    for suite, title, dimensions, n_objectives in suite_groups:
        if n_objectives is not None:
            title = f"{title} ($M={n_objectives}$)"
        panel_dimensions: list[int | None] = (
            list(dimensions) if by_dimension else [None]
        )
        if include_overall:
            panel_dimensions.append(None)
        suite_ranks = _average_ranks(
            results_dir / suite,
            panel_dimensions,
            all_seeds=all_seeds,
            n_objectives=n_objectives,
        )
        panels.extend(
            (title, dimension, history) for dimension, history in suite_ranks.items()
        )
    n_rows = len(suite_groups) if by_dimension else 1
    n_cols = len(panels) // n_rows
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        sharex=True,
        sharey=True,
        squeeze=False,
        figsize=(8.8 if n_cols == 4 else 6.8, 2.4 + 1.3 * (n_rows - 1)),
        layout="constrained",
    )
    trials = np.arange(1, _N_TRIALS + 1)
    for ax, (title, dimension, ranks) in zip(axes.flat, panels, strict=True):
        for sampler, history in zip(_SAMPLERS, ranks, strict=True):
            ax.plot(
                trials,
                history,
                label=_LABELS[sampler],
                color=_COLORS[sampler],
                marker=_MARKERS[sampler][0],
                markersize=_MARKERS[sampler][1],
                markevery=(0, 25),
                zorder=_ZORDER[sampler],
            )
        if dimension is not None:
            title = f"{title}, $D={dimension}$"
        elif include_overall:
            title = f"{title}, All Dimensions"
        ax.set_title(title, fontsize=10, pad=4)
        ax.set(
            xlim=(0, _N_TRIALS),
            ylim=(0.9, 4.1),
            xticks=trial_ticks(_N_TRIALS),
            yticks=(1, 2, 3, 4),
        )
        ax.tick_params(labelsize=10)
        ax.grid(which="major", color="gray", linestyle="--", linewidth=0.5)

    fig.supylabel("Average Rank", fontsize=10)
    xlabel = axes[-1, n_cols // 2].set_xlabel("Number of Trials", fontsize=10)
    if n_cols % 2 == 0:
        xlabel.set_x(0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=len(_SAMPLERS),
        frameon=True,
        edgecolor="0.82",
        fontsize=10,
    )
    legend.get_frame().set_linewidth(0.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--by-dimension", action="store_true", help="Plot each dimension separately."
    )
    parser.add_argument(
        "--all-seeds",
        action="store_true",
        help="Average ranks over all combinations of sampler runs.",
    )
    parser.add_argument(
        "--include-overall",
        action="store_true",
        help="Plot each dimension and append the overall average as a final column.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    output_name = "average-rank"
    if args.all_seeds:
        output_name += "-all-seeds"
    if args.by_dimension or args.include_overall:
        output_name += "-by-dimension"
    if args.include_overall:
        output_name += "-with-overall"
    main(
        args.results_dir,
        args.output or Path("figures", f"{output_name}.pdf"),
        by_dimension=args.by_dimension,
        all_seeds=args.all_seeds,
        include_overall=args.include_overall,
    )
