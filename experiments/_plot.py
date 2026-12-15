from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

_LABELS = {
    "gp": "GPSampler",
    "tpe": "TPESampler",
    "random": "RandomSampler",
    "botorch": "BoTorchSampler",
}
_COLORS = {
    "gp": "#0072B2",
    "tpe": "#CC79A7",
    "random": "#009E73",
    "botorch": "#D55E00",
}
_MARKERS = {
    "gp": ("*", 8.5),
    "tpe": ("o", 6.0),
    "random": ("D", 5.1),
    "botorch": ("s", 5.1),
}
_ZORDER = {name: i for i, name in enumerate(reversed(_LABELS))}

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": [
            "Times New Roman",
            "Times",
            "TeX Gyre Termes",
            "Liberation Serif",
            "DejaVu Serif",
        ],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
    }
)


def trial_ticks(n_trials: int) -> list[int]:
    ticks = MaxNLocator(nbins=4, integer=True).tick_values(1, n_trials)
    return [1, *(int(tick) for tick in ticks if 1 < tick <= n_trials)]


def plot_results(
    data: dict[str, np.ndarray] | list[dict[str, np.ndarray]],
    ylabel: str,
    colors: dict[str, str] = _COLORS,
    markers: dict[str, tuple[str, float]] = _MARKERS,
    labels: dict[str, str] = _LABELS,
    figsize: tuple[float, float] = (6, 4),
    accumulate: bool = False,
    legend_loc: str = "upper left",
    markevery: int = 8,
    ignore_non_finite: bool = False,
) -> Figure:
    data = [data] if isinstance(data, dict) else data
    fig, axes = plt.subplots(
        figsize=figsize,
        nrows=1,
        ncols=len(data),
        sharey=True,
        squeeze=False,
    )
    for i, (ax, data_single) in enumerate(zip(axes.ravel(), data)):
        for name, d in data_single.items():
            if accumulate:
                d = np.minimum.accumulate(d, axis=-1)
            if ignore_non_finite:
                d_masked = np.ma.masked_invalid(d)
                mean = np.ma.mean(d_masked, axis=0).filled(np.nan)
                n_observations = np.ma.count(d_masked, axis=0)
                std = np.ma.std(d_masked, axis=0).filled(np.nan)
                std = np.divide(
                    std,
                    np.sqrt(n_observations),
                    out=np.full_like(std, np.nan),
                    where=n_observations > 0,
                )
            else:
                mean = np.mean(d, axis=0)
                std = np.std(d, axis=0) / np.sqrt(d.shape[0])
            x = np.arange(mean.shape[0]) + 1
            ax.plot(
                x,
                mean,
                colors[name],
                label=labels[name],
                marker=markers[name][0],
                markersize=markers[name][1],
                markevery=[*range(0, len(x), markevery), len(x) - 1],
                zorder=_ZORDER[name],
            )
            ax.fill_between(
                x,
                mean - std,
                mean + std,
                alpha=0.2,
                color=colors[name],
            )
        if i == len(data) - 1:
            ax.legend(loc=legend_loc, fontsize=10)
        if not i:
            ax.set_ylabel(ylabel, fontsize=10)
        ax.tick_params(labelsize=10)
        ax.grid(which="major", color="gray", linestyle="--", linewidth=0.5)
        ax.set_xlabel("Number of Trials", fontsize=10)

    return fig
