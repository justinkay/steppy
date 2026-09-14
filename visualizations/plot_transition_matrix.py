"""Plot each transition's share of net gain over shared MoveFormer.

Transition shares come from astra-sep12-t10.md. Direction shares use its saved
turn angles, including below-grid-resolution steps: forward/reverse are within
45 degrees of the incoming/opposite heading; remaining angles are lateral.
Bars retain the full net-gain denominator, omitting incoming-unavailable cases.

Run with: python visualizations/plot_transition_matrix.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / "reports/astra_sep12_t10/data/full_categories.csv"
GEOMETRY_DIR = REPO_ROOT / "reports/astra_sep12_t10/data/full"
OUTPUT = REPO_ROOT / "visualizations/output/transition_matrix"
STATES = ["U", "N", "M", "L"]


def main():
    # plt.rcParams.update(
    #     {"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman"]}
    # )
    categories = pd.read_csv(SOURCE)
    categories[["Incoming", "Outgoing"]] = categories["category"].str.split(
        "→", expand=True
    )
    matrix = categories.pivot(
        index="Incoming", columns="Outgoing", values="net_share"
    ).reindex(index=STATES, columns=STATES[1:])

    fig, (ax, bar_ax) = plt.subplots(
        1, 2, figsize=(6.6, 3.8), gridspec_kw={"width_ratios": [1.4, 1]}
    )
    sns.heatmap(
        matrix,
        annot=True,
        annot_kws={"fontsize": 14},
        fmt=".0%",
        cmap="Blues",
        vmin=0,
        cbar=False,
        ax=ax,
    )
    ax.set_xticklabels(["Short", "Med", "Long"], rotation=0, fontsize=12)
    ax.set_yticklabels(["Unavail", "Short", "Med", "Long"], rotation=0, fontsize=12)
    ax.set_xlabel("Outgoing step length", fontsize=14)
    ax.set_ylabel("Incoming step length", fontsize=14)
    shares = pd.Series(0.0, index=["Forward", "Reverse", "Lateral"])
    for horizon in ["1h", "12h", "1d", "7d"]:
        geometry = pd.read_parquet(
            GEOMETRY_DIR / f"{horizon}_geometry.parquet",
            columns=["incoming_valid", "turn_cosine", "weight", "gain_moveformer_full"],
        )
        geometry = geometry.loc[geometry.incoming_valid]
        direction = np.select(
            [
                geometry.turn_cosine >= np.sqrt(0.5),
                geometry.turn_cosine <= -np.sqrt(0.5),
            ],
            ["Forward", "Reverse"],
            default="Lateral",
        )
        net_gain = geometry.weight * geometry.gain_moveformer_full
        shares += net_gain.groupby(direction).sum().reindex(shares.index)
    shares /= categories.net.sum()
    positions = [0.65, 1.65, 2.65]
    bars = bar_ax.barh(
        positions, shares, height=0.38, color=plt.get_cmap("Blues")(0.7)
    )
    bar_ax.bar_label(
        bars, labels=[f"{value:.0%}" for value in shares], fontsize=14, padding=3
    )
    for y, label in zip(positions, shares.index):
        bar_ax.text(0, y - 0.25, label, fontsize=12, va="bottom")
    bar_ax.set_xlim(0, shares.max() * 1.3)
    bar_ax.set_ylim(3, 0)
    bar_ax.set_xticks([])
    bar_ax.set_yticks([])
    sns.despine(ax=bar_ax, left=True, bottom=True)

    fig.suptitle("Contribution to ES improvement vs. MoveFormer", fontsize=16)
    fig.tight_layout(pad=0.4, w_pad=1)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT.with_suffix(f".{extension}"))
    plt.close(fig)


if __name__ == "__main__":
    main()
