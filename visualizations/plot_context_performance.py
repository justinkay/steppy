"""Standalone context-performance panel from the T10 qualitative report.

Run with: python visualizations/plot_context_performance.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MaxNLocator

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE = REPO_ROOT / "reports/astra_sep12_qualitative_t10/context_window/data/summary.csv"
OUTPUT = REPO_ROOT / "visualizations/output/context_performance"
LEVELS = ["one_step", "p20", "p40", "p60", "p80", "full"]
LABELS = ["1 step", "20%", "40%", "60%", "80%", "100%"]
MODELS = [
    ("steppy", "Sᴛᴇᴘᴘʏ", "#1D51DF"),
    ("moveformer_full", "MoveFormer", "#669bbc"),
]


def main():
    summary = pd.read_csv(SOURCE)
    summary = summary[summary.timescale == "all"]
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 11, "savefig.facecolor": "white"}
    )
    fig, ax = plt.subplots(figsize=(14 / 3, 3.5))
    for model, label, color in MODELS:
        values = summary[summary.method == model].set_index("level").loc[LEVELS]
        ax.plot(range(6), values.score, "o-", color=color, label=label, lw=2, ms=4)
        ax.fill_between(
            range(6), values.score_lower, values.score_upper, color=color, alpha=0.12
        )
    ax.set_xticks(range(6), LABELS, fontsize=9)
    ax.set_title(r"ES ($\downarrow$) with increasing context")
    ax.set_xlabel("Retained context")
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.grid(axis="y", alpha=0.2)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(OUTPUT.with_suffix(f".{extension}"), dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
