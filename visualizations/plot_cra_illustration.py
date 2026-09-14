"""Illustrate C/R/A attribution with hypothetical forecasts and an observed endpoint.

Run with: python visualizations/plot_cra_illustration.py
Scores are exact energy scores on a schematic 25-cell support, in arbitrary units.
These invented forecasts illustrate the report's method, not measured model results.
"""

from itertools import permutations
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

OUTPUT = Path(__file__).resolve().parent / "output/cra_illustration"
STEPPY = "#1D51DF"
MOVEFORMER = "#669bbc"
FACTOR_COLORS = ["#a9bdf4", "#6d91ee", STEPPY]
FACTORS = [
    (0.45, np.array([0.60, 0.30, 0.10]),
     np.tile([0.35, 0.10, 0.10, 0.15, 0.10, 0.10, 0.05, 0.05], (3, 1))),
    (0.20, np.array([0.20, 0.30, 0.50]),
     np.tile([0.10, 0.60, 0.10, 0.04, 0.04, 0.04, 0.04, 0.04], (3, 1))),
]


def main():
    radii = np.arange(1, 4)[:, None]
    angles = np.arange(8) * np.pi / 4
    cells = np.vstack((
        [0, 0],
        np.stack((radii * np.cos(angles), radii * np.sin(angles)), axis=-1).reshape(-1, 2),
    ))
    observed = cells[18]  # Northeast cell at radius 3.
    distances = np.linalg.norm(cells[:, None] - cells[None, :], axis=2)
    outcome_distances = np.linalg.norm(cells - observed, axis=1)
    forecasts, scores = [], []
    for mask in range(8):
        c, r, a = [FACTORS[bool(mask & (1 << i))][i] for i in range(3)]
        probability = np.r_[c, ((1 - c) * r[:, None] * a).ravel()]
        forecasts.append(probability)
        scores.append(probability @ outcome_distances - 0.5 * probability @ distances @ probability)

    increments = []
    for order in permutations(range(3)):
        mask = 0
        gains = np.zeros(3)
        for factor in order:
            next_mask = mask | (1 << factor)
            gains[factor] = scores[mask] - scores[next_mask]
            mask = next_mask
        increments.append(gains)
    contributions = np.mean(increments, axis=0)
    gap = scores[0] - scores[7]

    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 11, "savefig.facecolor": "white"}
    )
    fig = plt.figure(figsize=(15, 9))
    fig.suptitle("Attributing Sᴛᴇᴘᴘʏ’s improvement over MoveFormer", fontsize=19, y=0.975)
    fig.text(0.5, 0.927, "Hypothetical forecasts and outcome · energy scores in arbitrary units",
             ha="center", color="#555555")
    titles = ["MoveFormer", "Replace C", "Then replace R", "Sᴛᴇᴘᴘʏ · replace A"]
    captions = [
        "Start with MoveFormer’s forecast.",
        "Central-cell probability: 45% → 20%.\nPreserve the shape outside the center.",
        "Distance-3 share: 10% → 50%,\nconditional on being outside the center.",
        "NE share: 10% → 60% at each radius.\nReweight direction within each radius.",
    ]
    for index, mask in enumerate([0, 1, 3, 7]):
        ax = fig.add_axes([0.035 + index * 0.247, 0.52, 0.215, 0.31])
        color = MOVEFORMER if mask == 0 else STEPPY if mask == 7 else "#7e8ba5"
        for radius in range(1, 4):
            ax.add_patch(Circle((0, 0), radius, fill=False, color="#dddddd", ls="--", lw=0.8))
        ax.scatter(*cells[1:].T, s=8, color="#dddddd", zorder=2)
        ax.scatter(*cells[1:].T, s=1900 * forecasts[mask][1:] * 4 / np.pi,
                   color=color, alpha=0.85, linewidths=0, zorder=3)
        ax.scatter(0, 0, s=1900 * forecasts[mask][0], marker="s", color=color,
                   edgecolors="#333333", lw=0.8, zorder=3)
        ax.scatter(*observed, marker="x", s=90, color="#b55400", lw=2.5, zorder=4,
                   path_effects=[pe.withStroke(linewidth=4.5, foreground="white")])
        ax.set(xlim=(-3.8, 3.8), ylim=(-3.8, 3.8), aspect="equal")
        ax.set_xticks([-3, 0, 3])
        ax.set_yticks([-3, 0, 3])
        ax.tick_params(labelsize=9, length=3, color="#bbbbbb")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#bbbbbb")
        ax.set_title(f"{titles[index]}\nES = {scores[mask]:.3f}", fontsize=13, pad=30,
                     color=color, linespacing=1.5)
        for factor, letter in enumerate("CRA"):
            source = STEPPY if mask & (1 << factor) else MOVEFORMER
            ax.text(0.38 + 0.12 * factor, 1.035, letter, color=source, fontweight="bold",
                    ha="center", transform=ax.transAxes, fontsize=12)
        ax.text(0.5, -0.13, captions[index], ha="center", va="top",
                transform=ax.transAxes, fontsize=10, linespacing=1.5)
        if index < 3:
            fig.text(0.268 + 0.247 * index, 0.68, "→", ha="center", fontsize=23, color="#777777")

    fig.text(0.5, 0.405,
             "Marker area = probability (same scale in every map)     □ Central cell at (0, 0)     × Observed endpoint",
             ha="center", fontsize=10, color="#555555")
    fig.text(0.055, 0.335, "C / R / A identify the source of each factor:", fontsize=11)
    fig.text(0.055, 0.3, "MoveFormer", color=MOVEFORMER, fontweight="bold")
    fig.text(0.15, 0.3, "Sᴛᴇᴘᴘʏ", color=STEPPY, fontweight="bold")
    fig.text(0.055, 0.245, "The maps show one replacement order.\nScore all 8 combinations and average each\nfactor’s ES reduction over all 6 orders.",
             fontsize=11, va="top", linespacing=1.7)
    fig.text(0.055, 0.105, f"Total improvement: {gap:.3f} ES\nC + R + A = ES(MoveFormer) − ES(Sᴛᴇᴘᴘʏ)",
             fontsize=11, va="top", linespacing=1.7)

    ax = fig.add_axes([0.43, 0.105, 0.535, 0.245])
    ax.set_title("Average contributions to the ES improvement", loc="left", fontsize=13, pad=16)
    levels = np.r_[scores[0], scores[0] - np.cumsum(contributions)]
    ax.bar([0, 4], [scores[0], scores[7]], color=[MOVEFORMER, STEPPY], width=0.6)
    for factor, contribution in enumerate(contributions):
        x = factor + 1
        ax.bar(x, contribution, bottom=levels[x], color=FACTOR_COLORS[factor], width=0.6)
        ax.plot([x - 0.7, x - 0.3], [levels[factor]] * 2, color="#999999", ls="--", lw=1)
        ax.text(x, levels[factor] + 0.08, f"−{contribution:.3f}", ha="center", fontsize=11)
    ax.plot([3.3, 3.7], [scores[7]] * 2, color="#999999", ls="--", lw=1)
    for x, score in [(0, scores[0]), (4, scores[7])]:
        ax.text(x, score + 0.08, f"{score:.3f}", ha="center", fontsize=11)
    ax.set_xticks(range(5), ["MoveFormer", "C\nCentral cell", "R\nDistance", "A\nDirection", "Sᴛᴇᴘᴘʏ"])
    ax.get_xticklabels()[0].set_color(MOVEFORMER)
    ax.get_xticklabels()[-1].set_color(STEPPY)
    ax.set(ylabel="ES (↓)", ylim=(0, 2.8))
    ax.spines[["top", "right"]].set_visible(False)
    ax.yaxis.grid(True, alpha=0.18)
    ax.set_axisbelow(True)
    fig.text(0.697, 0.025, "Intermediate waterfall heights are averaged allocations, not the hybrid scores above.",
             ha="center", fontsize=9, color="#555555")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT.with_suffix(f".{extension}"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"ES: MoveFormer {scores[0]:.6f}, Steppy {scores[7]:.6f}; improvement {gap:.6f}")
    print(f"Mean contributions: C {contributions[0]:.6f}, R {contributions[1]:.6f}, A {contributions[2]:.6f}")


if __name__ == "__main__":
    main()
