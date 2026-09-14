"""Plot transition-by-direction shares of net ES gain from astra-sep12-t10.md.

Run with: python visualizations/plot_transition_direction_bars.py
Other combines the eight transitions outside N→N, M→M, L→L, and U→L.
All bars together sum to 100% of the net gain over shared MoveFormer.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator, PercentFormatter

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / "reports/astra_sep12_t10/data/full_direction_category.csv"
OUTPUT = REPO_ROOT / "visualizations/output/transition_direction_bars"
TRANSITIONS = ["N→N", "M→M", "L→L", "U→L", "Other"]
DIRECTIONS = {
    "forward": "Forward",
    "reverse": "Reverse",
    "lateral": "Lateral",
    "below_grid_resolution": "Below grid\nresolution",
    "unavailable": "Incoming\nunavailable",
}


def main():
    categories = pd.read_csv(SOURCE)
    categories["transition"] = categories["category"].where(
        categories["category"].isin(TRANSITIONS[:-1]), "Other"
    )
    shares = categories.pivot_table(
        index="direction",
        columns="transition",
        values="net_share",
        aggfunc="sum",
        fill_value=0,
    ).reindex(index=DIRECTIONS, columns=TRANSITIONS)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(DIRECTIONS))
    width = 0.16
    colors = plt.get_cmap("Blues")(np.linspace(0.35, 0.95, len(TRANSITIONS)))
    for i, transition in enumerate(TRANSITIONS):
        ax.bar(
            x + (i - 2) * width,
            shares[transition],
            width=width,
            color=colors[i],
            label=transition,
        )
    ax.set_xticks(x, DIRECTIONS.values(), fontsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Step direction", fontsize=14)
    ax.set_ylabel("Share of total net gain", fontsize=14)
    ax.set_title(
        "Contribution to improvement\nin ES over MoveFormer", fontsize=16, pad=40
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=5,
        frameon=False,
        fontsize=12,
        handlelength=1.2,
        columnspacing=1.2,
    )
    fig.tight_layout(pad=0.4)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT.with_suffix(f".{extension}"))
    plt.close(fig)


if __name__ == "__main__":
    main()
