from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import optuna

from experiments._plot import _COLORS, _LABELS, _MARKERS, _ZORDER, trial_ticks
from experiments._utils import extract_elapsed_time, load_journal_study
from experiments.plot_average_rank import _N_TRIALS, _SAMPLERS, _SEEDS

_PROBLEMS = {
    "bbob/fn8_dim10_instance1": "BBOB $f_8$",
    "bbob_constrained/fn44_dim10_instance1": "Constrained BBOB $f_{44}$",
    "wfg/fn4_obj2_dim10_k4": "WFG4 ($M=2$)",
    "wfg/fn4_obj3_dim10_k4": "WFG4 ($M=3$)",
}


def main(results_dir: Path, output: Path) -> None:
    fig, axes = plt.subplots(
        1,
        len(_PROBLEMS),
        sharex=True,
        figsize=(8.8, 2.0),
        layout="constrained",
    )
    for ax, (problem, title) in zip(axes, _PROBLEMS.items(), strict=True):
        timeout = None
        for sampler in _SAMPLERS:
            run_dir = results_dir / problem / f"{sampler}_trial{_N_TRIALS}"
            studies = [
                load_journal_study(run_dir / f"seed{seed}.log") for seed in _SEEDS
            ]
            histories = [extract_elapsed_time(study) for study in studies]
            if sampler == "botorch":
                timeout = studies[0].user_attrs.get("timeout")
            n_trials = max(map(len, histories))
            trials = np.arange(1, n_trials + 1)
            aligned = np.stack(
                [
                    np.pad(
                        history, (0, n_trials - len(history)), constant_values=np.nan
                    )
                    for history in histories
                ]
            )
            lower, upper = np.nanpercentile(aligned, [25, 75], axis=0)
            marker_step = 4 if sampler == "botorch" else 25
            ax.plot(
                trials,
                np.nanmean(aligned, axis=0),
                label=_LABELS[sampler],
                color=_COLORS[sampler],
                marker=_MARKERS[sampler][0],
                markersize=_MARKERS[sampler][1],
                markevery=(0, marker_step),
                zorder=_ZORDER[sampler],
            )
            ax.fill_between(trials, lower, upper, color=_COLORS[sampler], alpha=0.2)
        ax.set_title(title, fontsize=10, pad=4)
        ax.set(xlim=(0, _N_TRIALS), xticks=trial_ticks(_N_TRIALS))
        ax.set_ylim(top=timeout)
        ax.tick_params(labelsize=10)
        ax.grid(which="major", color="gray", linestyle="--", linewidth=0.5)

    axes[0].set_ylabel("Cumulative Time / s", fontsize=10)
    axes[2].set_xlabel("Number of Trials", fontsize=10).set_x(0)
    legend = fig.legend(
        *axes[0].get_legend_handles_labels(),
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
    parser.add_argument(
        "--results-dir", type=Path, default=Path("results/runtime-serial")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("figures/runtime-serial.pdf")
    )
    args = parser.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    main(args.results_dir, args.output)
