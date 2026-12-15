from __future__ import annotations

import math
from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator, NullLocator, StrMethodFormatter

from experiments._plot import _COLORS, _MARKERS, trial_ticks
from experiments.run_fat_benchmark import (
    _FUNCTION_IDS,
    _N_OBJECTIVES,
    _RESULTS_DIR,
    _SETUPS,
    history_key,
)

_OPERATOR_COLORS = {
    "hard": _COLORS["gp"],
    "soft": _COLORS["random"],
    "fat": _COLORS["botorch"],
}


def _plot_panel(ax: Axes, paths: list[Path]) -> None:
    histories = []
    for path in paths:
        with np.load(path) as values:
            histories.append([values[history_key(setup)] for setup in _SETUPS])
    data = np.asarray(histories)
    trials = np.arange(1, data.shape[-1] + 1)
    means = data.mean(axis=0)
    sems = (
        data.std(axis=0, ddof=1) / math.sqrt(len(paths))
        if len(paths) > 1
        else np.zeros_like(means)
    )
    for (operator, tau_relu, tau_min), mean, sem in zip(
        _SETUPS, means, sems, strict=True
    ):
        color = _OPERATOR_COLORS[operator]
        if operator == "hard":
            label, marker, linestyle = "Hard", _MARKERS["gp"][0], "-"
        else:
            label = (
                f"{operator.title()} "
                f"($10^{{{math.log10(tau_relu):g}}}$, $10^{{{math.log10(tau_min):g}}}$)"
            )
            marker = _MARKERS["tpe" if tau_relu == 1e-3 else "botorch"][0]
            linestyle = "--" if tau_min == 1e-2 else ":"
        ax.fill_between(
            trials, mean - sem, mean + sem, color=color, alpha=0.10, linewidth=0
        )
        ax.plot(
            trials,
            mean,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markersize=5.5 if operator == "hard" else 3.5,
            markevery=(20, 40),
            linewidth=1.2,
            label=label,
            zorder=3 if operator == "hard" else 2,
        )
    ax.margins(x=0)
    ax.set_yscale("log")
    ax.set_xticks(trial_ticks(len(trials)))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(labelsize=9)
    ax.grid(which="major", color="gray", linestyle="--", linewidth=0.5)


def main(
    results_dir: Path, output: Path, n_objectives: list[int], function_ids: list[int]
) -> None:
    n_cols = min(3, len(function_ids))
    n_rows = math.ceil(len(function_ids) / n_cols)
    fig = plt.figure(
        figsize=(7.0, 0.65 + len(n_objectives) * (1.04 * n_rows + 0.1)),
        layout="constrained",
    )
    subfigures = fig.subfigures(len(n_objectives), 1, squeeze=False, hspace=0.04)
    for subfigure, m in zip(subfigures.flat, n_objectives, strict=True):
        axes = subfigure.subplots(n_rows, n_cols, sharex=True, squeeze=False)
        for index, (ax, function_id) in enumerate(zip(axes.flat, function_ids)):
            paths = sorted((results_dir / f"{m}obj").glob(f"f{function_id}-seed*.npz"))
            if not paths:
                raise FileNotFoundError(
                    f"No results for WFG{function_id}, M={m} in {results_dir}"
                )
            _plot_panel(ax, paths)
            ax.set_title(f"WFG{function_id}, $M={m}$", fontsize=10, pad=4)
            if index + n_cols >= len(function_ids):
                ax.tick_params(labelbottom=True)
        for ax in axes.flat[len(function_ids) :]:
            ax.set_visible(False)
    last_row_size = (len(function_ids) - 1) % n_cols + 1
    xlabel = axes[-1, (last_row_size - 1) // 2].set_xlabel(
        "Number of Trials", fontsize=10
    )
    if last_row_size == 2:
        xlabel.set_x(1)
    fig.supylabel("Hypervolume", fontsize=10)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    legend = fig.legend(
        handles[1:] + handles[:1],
        labels[1:] + labels[:1],
        loc="outside lower center",
        ncols=5,
        frameon=True,
        edgecolor="0.82",
        fontsize=9,
    )
    legend.get_frame().set_linewidth(0.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=_RESULTS_DIR / "trial200")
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
    parser.add_argument("--output", type=Path, default=Path("figures/fat-bench.pdf"))
    args = parser.parse_args()
    main(args.results_dir, args.output, args.n_objectives, args.function_ids)
