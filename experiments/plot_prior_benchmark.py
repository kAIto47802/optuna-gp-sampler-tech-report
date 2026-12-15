from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

from experiments._plot import _COLORS, _MARKERS, trial_ticks
from experiments.run_prior_benchmark import _DIMENSIONS, _RESULTS_DIR, _VARIANTS


def _average_ranks(paths: list[Path]) -> np.ndarray:
    histories = []
    for path in paths:
        with np.load(path) as values:
            histories.append(
                [values[f"{prior}_{kernel}"] for prior, kernel in _VARIANTS]
            )
    losses = np.minimum.accumulate(histories, axis=-1)
    return rankdata(losses, axis=1, method="average").mean(axis=0)


def main(results_dir: Path, output: Path, dimensions: list[int]) -> None:
    n_cols = min(2, len(dimensions))
    n_rows = (len(dimensions) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        sharex=True,
        sharey=True,
        squeeze=False,
        figsize=(6.8 if n_cols == 2 else 4, 2.4 + 1.3 * (n_rows - 1)),
        layout="constrained",
    )
    for ax, dimension in zip(axes.flat, dimensions):
        paths = sorted((results_dir / f"{dimension}d").glob("*.npz"))
        if not paths:
            raise FileNotFoundError(f"No results in {results_dir / f'{dimension}d'}")
        ranks = _average_ranks(paths)
        trials = np.arange(1, ranks.shape[1] + 1)
        for (prior, kernel), history in zip(_VARIANTS, ranks, strict=True):
            color = _COLORS["gp" if prior == "optuna" else "botorch"]
            marker, markersize = _MARKERS["tpe" if kernel == "matern" else "botorch"]
            prior_label = "Optuna" if prior == "optuna" else "Hvarfner"
            kernel_label = "Matérn 5/2" if kernel == "matern" else "RBF"
            ax.plot(
                trials,
                history,
                label=f"{prior_label}, {kernel_label}",
                color=color,
                linestyle="-" if kernel == "matern" else "--",
                marker=marker,
                markersize=markersize,
                markevery=(0, 25),
            )
        ax.set_title(f"$D={dimension}$", fontsize=10, pad=4)
        ax.set(ylim=(0.9, 4.1), yticks=(1, 2, 3, 4))
        ax.margins(x=0)
        ax.set_xticks(trial_ticks(len(trials)))
        ax.tick_params(labelsize=10)
        ax.grid(which="major", color="gray", linestyle="--", linewidth=0.5)
    for ax in axes.flat[len(dimensions) :]:
        ax.set_visible(False)

    fig.supylabel("Average Rank", fontsize=10)
    xlabel = axes[-1, 0].set_xlabel("Number of Trials", fontsize=10)
    if n_cols == 2:
        xlabel.set_x(1)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        labels,
        loc="outside lower center",
        ncols=2,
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
    parser.add_argument("--results-dir", type=Path, default=_RESULTS_DIR / "trial200")
    parser.add_argument("--dimensions", type=int, nargs="+", default=list(_DIMENSIONS))
    parser.add_argument(
        "--output", type=Path, default=Path("figures/log-prior-bench-rank.pdf")
    )
    args = parser.parse_args()
    main(args.results_dir, args.output, args.dimensions)
