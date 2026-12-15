from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import optuna
from matplotlib.ticker import PercentFormatter

from experiments._plot import _COLORS, _LABELS, _MARKERS, _ZORDER, trial_ticks
from experiments.plot_average_rank import _N_TRIALS, _SAMPLERS, _SUITES, _sampler_losses


def main(results_dir: Path, output: Path) -> None:
    suite_dir = results_dir / "bbob_constrained"
    _, dimensions = _SUITES[suite_dir.name]
    problem_rates = {
        problem: np.stack(
            [
                np.isfinite(
                    _sampler_losses(
                        problem / f"{sampler}_trial{_N_TRIALS}", all_seeds=True
                    )
                ).mean(axis=0)
                for sampler in _SAMPLERS
            ]
        )
        for problem in sorted(suite_dir.glob("fn*"))
        if problem.is_dir()
    }
    panels = [
        (
            f"$D={dimension}$",
            np.mean(
                [
                    rates
                    for problem, rates in problem_rates.items()
                    if f"dim{dimension}" in problem.name.split("_")
                ],
                axis=0,
            ),
        )
        for dimension in dimensions
    ]
    panels.append(("All Dimensions", np.mean(list(problem_rates.values()), axis=0)))

    fig, axes = plt.subplots(
        1,
        len(panels),
        sharex=True,
        sharey=True,
        figsize=(8.8, 2),
        layout="constrained",
    )
    trials = np.arange(1, _N_TRIALS + 1)
    for ax, (title, rates) in zip(axes, panels, strict=True):
        for index, (sampler, history) in enumerate(zip(_SAMPLERS, rates, strict=True)):
            ax.plot(
                trials,
                history,
                label=_LABELS[sampler],
                color=_COLORS[sampler],
                marker=_MARKERS[sampler][0],
                markersize=_MARKERS[sampler][1],
                markevery=((sampler == "gp") * 15, 25),
                zorder=_ZORDER[sampler],
            )
        ax.set_title(title, fontsize=10, pad=4)
        ax.set(
            xlim=(0, _N_TRIALS),
            ylim=(-0.03, 1.05),
            xticks=trial_ticks(_N_TRIALS),
            yticks=(0, 0.25, 0.5, 0.75, 1),
        )
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.tick_params(labelsize=10)
        ax.grid(which="major", color="gray", linestyle="--", linewidth=0.5)

    axes[0].set_ylabel("Feasible Run Rate", fontsize=10)
    axes[len(panels) // 2].set_xlabel("Number of Trials", fontsize=10).set_x(0)
    handles, labels = axes[0].get_legend_handles_labels()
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
        "--output", type=Path, default=Path("figures/constrained-bbob-feasibility.pdf")
    )
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    main(args.results_dir, args.output)
