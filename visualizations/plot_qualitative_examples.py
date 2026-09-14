"""Export the 16 T10 report examples as three-panel PNGs and PDFs.

Run with: python visualizations/plot_qualitative_examples.py
Outputs: visualizations/qualitative/{success,failure}_{pattern}.{png,pdf}.
Each filename describes the movement pattern or forecasting error.
Uses the report's archived T10 and shared MoveFormer forecasts without inference.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reports/astra_sep12_qualitative_t10"))
from mine import HOURS, ROOT
from plot_cases import COLORS, draw, history

OUTPUT = Path(__file__).resolve().parent / "qualitative"
CASE_NAMES = {
    "departure": "departure",
    "revisit": "return",
    "continuation": "continuation",
    "arrival": "arrival",
    "residence": "residence",
    "shuttle": "shuttling",
    "corridor": "corridor",
    "inward_turn": "inward",
    "curved_continuation": "turning",
    "slowing": "slowing",
    "bounded_roaming": "roaming",
    "pause_resume": "resumption",
    "two_options": "alternatives",
    "failure_departure": "departure",
    "failure_continuation": "overshoot",
    "false_return": "return"
}


def main():
    examples = json.loads((ROOT / "data/examples.json").read_text())
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 10, "savefig.facecolor": "white"}
    )
    for example in examples:
        row = pd.Series(example)
        h, t = history(row, row.motif, row["count"])
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.2))
        fig.subplots_adjust(left=0.07, right=0.91, bottom=0.13, top=0.71, wspace=0.30)
        limits, _, unit = draw(
            axes, row, row.motif, row["count"], limits=np.array(row.limits_m)
        )
        for ax in axes:
            ax.tick_params(labelsize=9)
            ax.xaxis.label.set_fontsize(10)
            ax.yaxis.label.set_fontsize(10)
        for text in list(axes[0].texts):
            if text.get_text():
                text.remove()
        time_unit = 24 if HOURS[row.timescale] >= 12 else 1
        time_name = "days" if time_unit == 24 else "hours"
        abbreviation = "d" if time_unit == 24 else "h"
        width = limits[2] - limits[0]
        labeled = [np.zeros(2)]
        for i in list(range(max(0, len(h) - 4), len(h) - 1))[::-1] + [0]:
            if min(np.linalg.norm(h[i] - point) for point in labeled) > width * 0.06:
                axes[0].annotate(
                    f"{t[i] / time_unit:.1f} {abbreviation}", h[i] / unit,
                    xytext=(3, 5), textcoords="offset points", fontsize=8,
                )
                labeled.append(h[i])
        axes[0].set_title(
            f"Observed fixes · {-t[0] / time_unit:.1f} {time_name} of history", fontsize=10
        )
        for ax, name, energy in zip(
            axes[1:], ["Steppy", "MoveFormer"], [row.energy_m, row.moveformer_full]
        ):
            ax.set_title(f"{name}\nEnergy score: {energy:,.1f} m", fontsize=11)
        if row.truth_distance_m < row.pixel_size_m:
            inset = axes[0].inset_axes([0.06, 0.57, 0.40, 0.37])
            close = h[-4:]
            near = close[np.linalg.norm(close, axis=1) <= 5 * max(row.truth_distance_m, 1)]
            extent = max(np.linalg.norm(near, axis=1).max(), row.truth_distance_m, 1) * 1.3
            inset.plot(close[:, 0], close[:, 1], ".-", color=COLORS["history"], lw=0.8, ms=3)
            inset.scatter(0, 0, s=14, c="black", zorder=3)
            inset.scatter(row.truth_x_m, row.truth_y_m, s=28, marker="X", c=COLORS["truth"], zorder=4)
            inset.set(xlim=(-extent, extent), ylim=(-extent, extent), aspect="equal")
            inset.set_title("Observed detail (m)", fontsize=7)
            inset.tick_params(labelsize=6, length=2)
        cax = fig.add_axes([0.935, 0.17, 0.011, 0.50])
        colorbar = fig.colorbar(axes[1].images[0], cax=cax)
        colorbar.set_label("Cell probability · shared log scale", fontsize=9)
        colorbar.ax.tick_params(labelsize=8)
        fig.suptitle(row.title, fontsize=16, x=0.07, ha="left", y=0.985)
        date = pd.Timestamp(row.timestamp_ns, tz="UTC").strftime("%Y-%m-%d %H:%M UTC")
        fig.text(0.07, 0.91, f"{row.taxon}  ·  {row.timescale} forecast  ·  {date}", fontsize=11)
        handles = [
            Line2D([], [], color=COLORS["history"], marker=".", label="Observed history"),
            Line2D([], [], color="black", marker="o", linestyle="none", label="Forecast origin"),
            Line2D([], [], color=COLORS["truth"], marker="X", linestyle="--", label="Observed future endpoint"),
        ]
        fig.legend(
            handles=handles, loc="center", bbox_to_anchor=(0.49, 0.84),
            ncol=3, frameon=False, fontsize=9,
        )
        group = "success" if row.energy_m < row.moveformer_full else "failure"
        stem = OUTPUT / f"{group}_{CASE_NAMES[row.motif]}"
        for extension in ("png", "pdf"):
            fig.savefig(stem.with_suffix(f".{extension}"), dpi=180, bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)
        print(f"{row.id} -> {stem.name}.png/pdf", flush=True)


if __name__ == "__main__":
    main()
