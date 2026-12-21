import json

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, to_rgba
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.patches import FancyArrowPatch
import numpy as np
import pandas as pd

from steppy.artifacts import write_json
from visualizations._common import KEYS, COLORS, arguments, prepare, probability
from visualizations._maps import RasterSources, local_basemap, map_probability_cmap

MODELS = [("steppy", "Sᴛᴇᴘᴘʏ", "#1D51DF"), ("moveformer_full", "MoveFormer", "#669bbc")]


def render(summary, layout, row, probabilities, sources):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "savefig.facecolor": "white"})
    fig = plt.figure(figsize=(14, 5.8))
    curve = fig.add_axes([.07, .32, .345, .50])
    for method, label, color in MODELS:
        values = summary[(summary.timescale == "all") & (summary.method == method)].sort_values("requested_context_steps")
        curve.plot(values.requested_context_steps, values.score, "o-", color=color, label=label, lw=2, ms=4)
        curve.fill_between(values.requested_context_steps, values.score_lower, values.score_upper, color=color, alpha=.12)
    curve.set_title("ES (↓) with increasing context", fontsize=16)
    curve.set_yticks(np.arange(.65, .901, .05))
    curve.tick_params(axis="y", labelsize=12)
    curve.grid(axis="y", alpha=.2)
    curve.spines[["top", "right"]].set_visible(False)
    curve.set_xscale("log", base=2)
    ticks = [2 ** i for i in range(10)]
    curve.set_xticks(ticks, [str(n) for n in ticks], fontsize=12)
    curve.set(xlim=(.8, 640), ylim=(.62, .90))
    curve.set_xlabel("Maximum observations in context", fontsize=14)
    curve.legend(frameon=False, fontsize=14, reverse=True, loc="upper right", borderpad=.2, labelspacing=.2)
    KEY = tuple(layout["key"])
    energy = {(p["method"], p["context_steps"]): p["energy_m"] for p in layout["panels"]}
    grid = fig.add_gridspec(2, 3, left=.46, right=.94, bottom=.205, top=.975, wspace=.08, hspace=.04)
    cmap = map_probability_cmap()
    extent = layout["extent_m"]
    basemap, basemap_metadata = local_basemap(row, KEY, (-extent, -extent, extent, extent), sources=sources)
    images, headings, panels = [], [], []
    for column, count in enumerate([1, 16, 64]):
        history = np.column_stack([row.history_x_m, row.history_y_m])[-count:] / 1000
        for i, (method, label, _) in enumerate(MODELS):
            p = probability(probabilities[f"{method}_{count}"])
            ax = fig.add_subplot(grid[i, column])
            ax.imshow(basemap, origin="upper", cmap="gray", vmin=0, vmax=1, alpha=.3, extent=np.array([-extent, extent, -extent, extent]) / 1000, zorder=-1)
            images.append(ax.imshow(p, origin="upper", cmap=cmap, interpolation="nearest", extent=np.array([-50.5, 50.5, -50.5, 50.5]) * row.pixel_size_m / 1000))
            ax.plot(history[:, 0], history[:, 1], ".-", color=COLORS["history"], lw=.7, ms=3, alpha=.7)
            for start, end in zip(history[:-1][-3:], history[1:][-3:]):
                ax.annotate("", xy=end, xytext=start, arrowprops=dict(arrowstyle="->", color=COLORS["history"], lw=1))
            ax.scatter(0, 0, s=32, c="black", edgecolors="white", lw=.8, zorder=5)
            ax.scatter(row.truth_x_m / 1000, row.truth_y_m / 1000, s=70, marker="X", c=COLORS["truth"], edgecolors="white", lw=.8, zorder=6)
            ax.set(xlim=(-extent / 1000, extent / 1000), ylim=(-extent / 1000, extent / 1000), aspect="equal")
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelbottom=False, labelleft=False, length=0)
            ax.set_ylabel(label if column == 0 else "", fontsize=14, labelpad=2)

            ax.text(.04, .96, f"ES {energy[method, count]:,.0f} m", transform=ax.transAxes, ha="left", va="top", fontsize=14,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": .8, "pad": 2})
            if i == 0:
                headings.append(ax.text(.5, 1.045, f"{count} {'observation' if count == 1 else 'observations'}", transform=ax.transAxes, ha="center", fontsize=12, fontweight="bold"))
                if column == 1:
                    ax.text(.5, 1.18, r"Olive baboon ($\mathit{Papio\ anubis}$) · 1h", transform=ax.transAxes, ha="center", fontsize=12)
    for im in images:
        im.set_norm(LogNorm(*layout["probability_norm"]))
    colorbar = fig.colorbar(images[0], cax=fig.add_axes([.955, .33, .009, .52]))
    colorbar.ax.tick_params(labelsize=12)
    colorbar.set_label("Predicted movement probability", fontsize=14)
    legend = fig.legend(handles=[Line2D([], [], linestyle="none", label="(b)"),
        Line2D([], [], color=COLORS["history"], marker=".", label="Past locations"),
        Line2D([], [], color="black", marker="o", linestyle="none", label="Start point"),
        Line2D([], [], color=COLORS["truth"], marker="X", linestyle="none", label="Ground truth end point")],
        loc="upper center", bbox_to_anchor=(.70, .15), ncol=4, frameon=False, fontsize=12, borderaxespad=0, columnspacing=.8, handlelength=1.5, handletextpad=.4)
    legend.get_texts()[0].set_fontsize(16)
    fig.canvas.draw()
    for left, right in zip(headings, headings[1:]):
        a = left.get_window_extent().transformed(fig.transFigure.inverted())
        b = right.get_window_extent().transformed(fig.transFigure.inverted())
        y = (a.y0 + a.y1) / 2
        fig.add_artist(FancyArrowPatch((a.x1 + .006, y), (b.x0 - .006, y), transform=fig.transFigure, arrowstyle="->", mutation_scale=12, lw=1.2, color="black", shrinkA=0, shrinkB=0))
    label_y = fig.transFigure.inverted().transform(legend.get_texts()[0].get_window_extent().get_points().mean(axis=0))[1]
    curve.set_position(layout["layout"]["performance_bounds"])
    legend.set_bbox_to_anchor((.70, .17), transform=fig.transFigure)
    fig.canvas.draw()
    xlabel_center = curve.xaxis.label.get_window_extent().get_points().mean(axis=0)
    xlabel_y = fig.transFigure.inverted().transform(xlabel_center)[1]
    curve.xaxis.label.set_visible(False)
    for letter, text, y in [("(a)", curve.get_xlabel(), xlabel_y),
                            ("(b)", "Actual observations in context", label_y + .02)]:
        caption = HPacker(children=[TextArea(letter, textprops=dict(fontsize=16)),
                                    TextArea(text, textprops=dict(fontsize=14))],
                          align="baseline", pad=0, sep=6)
        fig.add_artist(AnchoredOffsetbox(loc="center", child=caption, frameon=False, pad=0, borderpad=0,
                                        bbox_to_anchor=(.2425, y), bbox_transform=fig.transFigure))
    legend_label = legend.get_texts()[0]
    position = fig.transFigure.inverted().transform(legend_label.get_transform().transform(legend_label.get_position()))
    legend_label.set_alpha(0)
    fig.text(*position, "(c)", fontsize=16, ha=legend_label.get_ha(), va=legend_label.get_va())
    for rectangle in layout["layout"]["rectangles"]:
        maximum = rectangle["maximum_context_steps"]
        ax = fig.add_axes(rectangle["bounds"])
        for method, label, color in MODELS:
            distribution = next(d for d in layout["observation_histograms"]["distributions"]
                                if d["maximum_context_steps"] == maximum and d["method"] == method)
            bins = np.array(distribution["bin_edges"])
            ax.bar((bins[:-1] + bins[1:]) / 2, distribution["bin_counts"], width=bins[1] - bins[0],
                   facecolor=to_rgba(color, .35), edgecolor=color, linewidth=.8,
                   hatch="//" if method == "moveformer_full" else None, label=label)
        ax.set(xlim=(.5, maximum + .5), ylim=(0, 50000), xticks=[1, maximum // 2, maximum], yticks=[])
        ax.tick_params(axis="x", labelsize=10, length=2, pad=2)
        ax.text(.5, .95, f"max={maximum}", transform=ax.transAxes, ha="center", va="top", fontsize=12)
    return fig


def main():
    args = arguments("fig4").parse_args()
    provenance = prepare(args)
    layout = json.loads((args.data / "layout.json").read_text())
    summary = pd.read_csv(args.data / "summary.csv")
    row = pd.read_parquet(args.data / "case.parquet").set_index(KEYS).loc[tuple(layout["key"])]
    sources = RasterSources(args.data / "rasters.json")
    with np.load(args.data / "probabilities.npz") as probabilities:
        fig = render(summary, layout, row, probabilities, sources)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(args.output_dir / f"fig4.{extension}", dpi=180, bbox_inches="tight", pad_inches=.15)
    write_json(args.output_dir / "fig4.json", dict(inputs=provenance, layout=layout))
    plt.close(fig)


if __name__ == "__main__":
    main()
