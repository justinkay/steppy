"""Plot the selected T10 context examples as rows of probability heatmaps.

Run with: python visualizations/plot_context_progression.py
Columns retain 1 step, 20%, 40%, 60%, 80%, and 100% of the context.
Orange lines join retained fixes in time order, including across observation
gaps; a black dot marks the origin and a black X marks the observed endpoint.
All panels share a logarithmic cell-probability scale. ES is the energy score.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import MaxNLocator

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / "reports/astra_sep12_qualitative_t10/context_window"
OUTPUT = REPO_ROOT / "visualizations/output/context_progression"
KEYS = ["timescale", "split", "study_id", "point_id_start"]
CONTEXT_LABELS = [
    "1 input step",
    "20% of context",
    "40% of context",
    "60% of context",
    "80% of context",
    "Full context (100%)",
]
TIMESCALES = {"1h": "1 hour", "12h": "12 hours", "1d": "1 day", "7d": "1 week"}


def main():
    examples = json.loads((SOURCE / "data/examples.json").read_text())
    examples = [
        example for example in examples
        if example["taxon"] not in {"Uria lomvia", "Papio anubis"}
    ]
    cases = pd.read_parquet(
        SOURCE.parent / "data/regions.parquet",
        columns=KEYS
        + [
            "case_index",
            "history_x_m",
            "history_y_m",
            "truth_x_m",
            "truth_y_m",
            "timestamp_ns",
        ],
    ).set_index(KEYS)
    all_maps = []
    for example in examples:
        key = tuple(example["key"])
        row = cases.loc[key]
        maps = []
        for step in example["steppy_progression"]:
            path = (
                SOURCE
                / "data/steppy"
                / f"{key[0]}_{key[1]}_{step['level']}_probabilities.npy"
            )
            p = np.load(path, mmap_mode="r")[int(row.case_index)].astype(np.float64)
            maps.append(p / p.sum())
        all_maps.append(maps)
    maximum = max(p.max() for maps in all_maps for p in maps)
    norm = LogNorm(vmin=max(1e-7, maximum * 1e-4), vmax=maximum)
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_under("white")
    plt.rcParams.update(
        {
            "font.size": 14,
            "axes.titlesize": 16,
            "axes.labelsize": 14,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 14,
        }
    )
    fig, axes = plt.subplots(len(examples), 6, figsize=(22, 16))
    fig.suptitle(
        r"Prediction improvements with increasing context ($\bullet$: origin, ✖: target)",
        fontsize=28,
        math_fontfamily="cm",
        y=0.993,
    )
    fig.subplots_adjust(
        left=0.05, right=0.90, bottom=0.055, top=0.87, wspace=0.35, hspace=0.65
    )
    for example, row_axes, maps in zip(examples, axes, all_maps):
        row = cases.loc[tuple(example["key"])]
        xmin, ymin, xmax, ymax = example["limits_m"]
        unit = 1000 if xmax - xmin >= 2000 else 1
        unit_name = "km" if unit == 1000 else "m"
        history = np.column_stack([row.history_x_m, row.history_y_m]) / unit
        for ax, p, step in zip(row_axes, maps, example["steppy_progression"]):
            view = ax.imshow(
                p,
                origin="upper",
                extent=np.array([-50.5, 50.5, -50.5, 50.5])
                * example["pixel_size_m"]
                / unit,
                cmap=cmap,
                norm=norm,
                interpolation="nearest",
            )
            retained = history[-step["context_steps"] :]
            ax.plot(
                retained[:, 0],
                retained[:, 1],
                "o-",
                color="#d47a15",
                lw=2.5,
                ms=2.5,
                alpha=1,
                markeredgewidth=0,
            )
            ax.scatter(0, 0, s=30, color="black", edgecolors="white", lw=0.6, zorder=5)
            ax.scatter(
                row.truth_x_m / unit,
                row.truth_y_m / unit,
                s=110,
                marker="X",
                color="black",
                edgecolors="white",
                lw=0.6,
                zorder=6,
            )
            ax.set(
                xlim=(xmin / unit, xmax / unit),
                ylim=(ymin / unit, ymax / unit),
                aspect="equal",
                xlabel=f"East ({unit_name})",
                ylabel=f"North ({unit_name})",
                title=f"ES = {step['energy_m'] / unit:,.2f} {unit_name}",
            )
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.spines[["top", "right"]].set_visible(False)
        position = row_axes[0].get_position()
        date = pd.Timestamp(row.timestamp_ns, tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
        timescale = TIMESCALES[example["key"][0]]
        fig.text(
            (position.x0 + row_axes[-1].get_position().x1) / 2,
            position.y1 + 0.036,
            f"{example['taxon']} · {timescale} · Forecast: {date}",
            fontsize=18,
            ha="center",
        )
    for ax, label in zip(axes[0], CONTEXT_LABELS):
        position = ax.get_position()
        fig.text(
            (position.x0 + position.x1) / 2,
            0.938,
            label,
            ha="center",
            fontsize=20,
        )
    first = axes[0, 0].get_position()
    last = axes[0, -1].get_position()
    fig.add_artist(
        FancyArrowPatch(
            ((first.x0 + first.x1) / 2, 0.925),
            ((last.x0 + last.x1) / 2, 0.925),
            transform=fig.transFigure,
            arrowstyle="-|>",
            mutation_scale=18,
            lw=1.8,
            color="black",
            shrinkA=0,
            shrinkB=0,
        )
    )
    colorbar_ax = fig.add_axes([0.935, 0.25, 0.012, 0.50])
    fig.colorbar(view, cax=colorbar_ax, label="Cell probability", extend="min")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT.with_suffix(f".{extension}"), dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
