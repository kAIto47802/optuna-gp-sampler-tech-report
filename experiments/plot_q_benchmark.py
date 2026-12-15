from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import SymmetricalLogLocator

from experiments._plot import _COLORS, _MARKERS
from experiments.run_q_benchmark import (
    _DIMENSIONS,
    _EVALUATION_TIME,
    _RESULTS_DIR,
    _SETUPS,
    history_key,
)

_SYMLOG_FUNCTION_IDS = (2, 7, 8, 10, 14, 17)
_WORKER_STYLES = {
    1: ("-", _MARKERS["tpe"]),
    4: ("--", _MARKERS["botorch"]),
    8: (":", _MARKERS["random"]),
}


def _aggregate(runs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    times = runs[..., 0]
    best_values = np.minimum.accumulate(runs[..., 1], axis=-1)
    # Evaluate the best-so-far step functions over the time range shared by the seeds.
    grid = np.geomspace(times[:, 0].max(), times[:, -1].min(), 200)
    values = np.asarray(
        [
            v[np.searchsorted(t, grid, side="right") - 1]
            for t, v in zip(times, best_values, strict=True)
        ]
    )
    mean = values.mean(axis=0)
    sem = (
        values.std(axis=0, ddof=1) / np.sqrt(len(values))
        if len(values) > 1
        else np.zeros_like(mean)
    )
    return grid, mean, sem


def main(
    results_dir: Path, output: Path, dimensions: list[int], function_ids: list[int]
) -> None:
    fig, axes = plt.subplots(
        len(function_ids),
        len(dimensions),
        figsize=(6.8, 2.4 + 1.3 * (len(function_ids) - 1)),
        sharex=True,
        sharey="row",
        squeeze=False,
        layout="constrained",
    )
    for row, function_id in zip(axes, function_ids, strict=True):
        for ax, dimension in zip(row, dimensions, strict=True):
            paths = sorted(
                (results_dir / f"{dimension}d").glob(f"f{function_id}-seed*.npz")
            )
            if not paths:
                raise FileNotFoundError(
                    f"No results for f{function_id}, D={dimension} in {results_dir}"
                )
            histories = []
            for path in paths:
                with np.load(path) as data:
                    histories.append([data[history_key(*setup)] for setup in _SETUPS])
            for (use_q, workers), runs in zip(
                _SETUPS, np.asarray(histories).swapaxes(0, 1), strict=True
            ):
                elapsed, mean, sem = _aggregate(runs)
                linestyle, (marker, markersize) = _WORKER_STYLES[workers]
                color = _COLORS["gp"] if use_q else _COLORS["botorch"]
                if workers == 1:
                    color = _COLORS["random"]
                label = f"{'$q$LogEI' if use_q else 'LogEI'} ($Q={workers}$)"
                ax.plot(
                    elapsed,
                    mean,
                    color=color,
                    linestyle=linestyle,
                    marker=marker,
                    markersize=markersize,
                    markevery=(10, 30),
                    label=label,
                    zorder=3 if use_q else 2,
                )
                ax.fill_between(
                    elapsed, mean - sem, mean + sem, color=color, alpha=0.2, linewidth=0
                )
            ax.set_title(
                f"BBOB $f_{{{function_id}}}$, $D={dimension}$", fontsize=10, pad=4
            )
            ax.set_xscale("log")
            ax.margins(x=0)
            ax.tick_params(labelsize=10)
            ax.grid(which="major", color="gray", linestyle="--", linewidth=0.5)
        if function_id in _SYMLOG_FUNCTION_IDS:
            ax = row[0]
            ax.set_yscale("symlog", linthresh=1)
            locator = SymmetricalLogLocator(base=10, linthresh=1)
            locator.set_params(numticks=7)
            ax.yaxis.set_major_locator(locator)
            for tick, value in zip(
                ax.yaxis.get_major_ticks(), ax.get_yticks(), strict=True
            ):
                if value == 0:
                    tick.set_pad(tick.get_pad() + 3.5)

    axes[0, 0].set_xlim(left=_EVALUATION_TIME)
    fig.supylabel("Best Objective Value", fontsize=10)
    xlabel = axes[-1, len(dimensions) // 2].set_xlabel("Elapsed Time / s", fontsize=10)
    if len(dimensions) == 2:
        xlabel.set_x(0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # Matplotlib fills columns in order. Group parallel runs by acquisition function.
    legend = fig.legend(
        [handles[0], Line2D([], [], visible=False), *handles[1::2], *handles[2::2]],
        [labels[0], "", *labels[1::2], *labels[2::2]],
        loc="outside lower center",
        ncols=3,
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
        "--dimensions",
        type=int,
        nargs="+",
        choices=_DIMENSIONS,
        default=list(_DIMENSIONS),
    )
    parser.add_argument("--function-ids", type=int, nargs="+", default=[2, 7])
    parser.add_argument("--output", type=Path, default=Path("figures/q-concat.pdf"))
    args = parser.parse_args()
    main(args.results_dir, args.output, args.dimensions, args.function_ids)
