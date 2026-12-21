import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import pandas as pd
import numpy as np
import seaborn as sns

from visualizations import _style as style
from visualizations._common import arguments, prepare
from steppy.artifacts import write_json

METHODS = ["baseline_nomove", *style.PLOT_METHODS]
COLORS = {"baseline_nomove": "#363636", **style.METHOD_COLORS}
LABELS = {"baseline_nomove": "don't move", **{m: style._method_label(m) for m in style.PLOT_METHODS}}

def removed_portions(data, counts, panel):
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 7.5), sharex=True, sharey=True)
    selected = data[data.panel == panel]
    ymax = float((selected.expected_error + selected.expected_error_sem).max()) * 1.16
    for row, split in enumerate(style.SPLIT_ORDER):
        for column, horizon in enumerate(style.TIMESCALE_ORDER):
            ax = axes[row, column]
            values = selected[(selected.split_key == split) & (selected.timescale == horizon)].set_index("method")
            ax.axhline(1, color="black", ls="--", lw=1.0, zorder=0)
            for x, method in enumerate(METHODS):
                value, color = values.loc[method], COLORS[method]
                ax.bar(x, value.energy, width=0.7, color=color, edgecolor=color, zorder=2)
                ax.bar(x, value.spread, bottom=value.energy, width=0.7,
                       facecolor=to_rgba(color, 0.045), edgecolor=color,
                       hatch="//", linewidth=0.9, zorder=2)
                ax.bar(x, value.expected_error, width=0.7, facecolor="none",
                       edgecolor=color, linewidth=1.1, zorder=3)
                ax.errorbar([x, x], [value.energy, value.expected_error],
                            yerr=[value.energy_sem, value.expected_error_sem],
                            fmt="none", ecolor="0.15", elinewidth=0.8, capsize=2, zorder=4)
            ax.set(ylim=(0, ymax), xticks=range(len(METHODS)),
                   xticklabels=[LABELS[m] for m in METHODS])
            ax.tick_params(axis="x", labelrotation=30, labelsize=13)
            for label in ax.get_xticklabels():
                label.set_ha("right")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
            ax.grid(axis="x", visible=False)
            ax.grid(axis="y", linewidth=0.4, alpha=0.4)
            if row == 0:
                ax.set_title(horizon)
            ax.text(0.03, 0.95, f"n={counts[split, panel]}", transform=ax.transAxes,
                    ha="left", va="top")
            if column == 0:
                ax.set_ylabel(style.SPLIT_LABELS[split])
    group = "" if panel == style.AVERAGE_PANEL else " · " + style.PANEL_TITLES[panel]
    fig.suptitle(r"$\bf{Energy~score~breakdown:}$ Normalized components on MoveBench" + group,
                 y=0.875)
    legend = [
        Patch(facecolor="none", edgecolor="0.3", label="Expected error"),
        Patch(facecolor="white", edgecolor="0.4", hatch="//", label="Spread adjustment"),
        Patch(facecolor="0.3", edgecolor="0.3", label="Energy score (↓)"),
    ]
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.5, 0.835),
               ncol=3, frameon=False, fontsize=20)
    fig.tight_layout(rect=(0, 0.04, 1, 0.85), w_pad=0, h_pad=0.2)
    fig.subplots_adjust(wspace=0.065)
    column_gap = axes[0, 1].get_position().x0 - axes[0, 0].get_position().x1
    row_gap = column_gap * fig.get_figwidth() / fig.get_figheight()
    panel_height = (fig.subplotpars.top - fig.subplotpars.bottom - row_gap) / 2
    fig.subplots_adjust(hspace=row_gap / panel_height)
    return fig

def main():
    args = arguments("energy_breakdown_removed_groups").parse_args()
    provenance = prepare(args)
    data = pd.read_csv(args.data / "components.csv")
    np.testing.assert_allclose(data.expected_error - data.spread, data.energy, rtol=1e-12, atol=1e-12)
    counts = {(r.split_key, r.panel): int(r.n_individuals)
              for r in pd.read_csv(args.data / "individual_counts.csv").itertuples()}
    sns.set_theme(style="whitegrid", context="talk")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"energy_breakdown_removed_groups_{provenance['run']}"
    with PdfPages(args.output_dir / f"{stem}.pdf") as pdf:
        for panel in [style.AVERAGE_PANEL, *style.PANEL_ORDER[:-1]]:
            fig = removed_portions(data, counts, panel)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    write_json(args.output_dir / f"{stem}.json", provenance)


if __name__ == "__main__":
    main()
