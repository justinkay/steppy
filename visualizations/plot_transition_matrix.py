from visualizations._common import KEYS, COLORS, arguments, prepare, probability
from visualizations._maps import RasterSources, local_basemap, map_probability_cmap
from steppy.artifacts import write_json
import json
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns

STATES = ["U", "N", "M", "L"]

EXAMPLES = [
    ("Short → Short · Forward", "12h", "test_individual",
     "Schloesing_a51b51e0_raw_merged", 410, [-900, -900, 900, 900]),
    ("Medium → Medium · Lateral", "12h", "test_individual",
     "Jennings_f577908f_raw_merged", 10644, [-6000, -5000, 4000, 5000]),
    ("Long → Long · Reverse", "12h", "test_temporal",
     "Kleyheeg_64a804f1_raw_merged", 2336, [-4200, -2000, 1800, 4000]),
]


def draw_maps(
    axes, row, maps, limits, *,
    full_history=True, predictions_only=True,
):
    h = np.column_stack([row.history_x_m, row.history_y_m])
    t = np.asarray(row.history_hours)
    s, b = maps
    target = np.array([row.truth_x_m, row.truth_y_m])
    p = row.pixel_size_m
    unit = 1000 if max(limits[2:] - limits[:2]) >= 2000 else 1
    label = "km" if unit == 1000 else "m"
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_under("#ffffff")
    norm = LogNorm(vmin=max(1e-7, max(s.max(), b.max()) * 1e-4), vmax=max(s.max(), b.max()))
    for j, ax in enumerate(axes, start=int(predictions_only)):
        if j:
            ax.imshow([s, b][j - 1], origin="upper", extent=np.array([-50.5 * p, 50.5 * p, -50.5 * p, 50.5 * p]) / unit, cmap=cmap, norm=norm, interpolation="nearest")
        shown = h if j == 0 or full_history else h[-4:]
        ax.plot(shown[:, 0] / unit, shown[:, 1] / unit, ".-", color=COLORS["history"], lw=1 if j == 0 else 0.7, ms=3, alpha=0.7)
        for a, z in zip(shown[-4:-1], shown[-3:]):
            ax.annotate("", xy=z / unit, xytext=a / unit, arrowprops=dict(arrowstyle="->", color=COLORS["history"], lw=1))
        if j == 0:
            ax.plot([0, target[0] / unit], [0, target[1] / unit], "--", lw=1.2, color=COLORS["truth"])
            for i in range(max(0, len(h) - 5), len(h) - 1):
                ax.annotate(f"{t[i]:g}h", h[i] / unit, xytext=(3, 4), textcoords="offset points", fontsize=6)
        ax.scatter(0, 0, s=32, c="black", edgecolors="white", lw=0.8, zorder=5)
        ax.scatter(*(target / unit), s=70, marker="X", c=COLORS["truth"], edgecolors="white", lw=0.8, zorder=6)
        ax.set_xlim(limits[[0, 2]] / unit)
        ax.set_ylim(limits[[1, 3]] / unit)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
        ax.set_xlabel(f"East ({label})", fontsize=8)
        ax.set_ylabel(f"North ({label})", fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        if j:
            e = [row.energy_m, row.moveformer_full][j - 1]
            ax.set_title(f"{['Steppy T10', 'Shared MoveFormer'][j-1]} · ES {e:,.0f} m", fontsize=9)
        else:
            ax.set_title(f"Observed fixes · last {-t[0]:g} h", fontsize=9)
    return limits, norm, unit

def qualitative_panels(fig, grid, cases, maps):
    records = []
    images = []
    for column, (title, timescale, split, study, point, limits) in enumerate(EXAMPLES):
        key = (timescale, split, study, point)
        row = cases.loc[key]
        axes = [fig.add_subplot(grid[i, column]) for i in range(2)]
        _, _, unit = draw_maps(
            axes, row, [probability(maps[f"layout_{column}"]), probability(maps[f"moveformer_full_{column}"])], limits=np.array(limits),
            full_history=True, predictions_only=True,
        )
        for ax, energy in zip(axes, [row.energy_m, row.moveformer_full]):
            ax.set_title("")
            ax.set_ylabel("North" if column == 0 else "", fontsize=12, labelpad=4)
            ax.set_xlabel("East", fontsize=12)
            ax.text(
                0.04, 0.96, f"ES {energy:,.0f} m", transform=ax.transAxes,
                ha="left", va="top", fontsize=14,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 2},
            )
            ax.tick_params(labelbottom=False, labelleft=False, length=0)
            images.append(ax.images[0])
        if column == 0:
            for ax, model in zip(axes, ["Sᴛᴇᴘᴘʏ", "MoveFormer"]):
                ax.text(
                    -0.22, 0.5, model, transform=ax.transAxes,
                    ha="center", va="center", rotation=90, fontsize=14,
                )
        axes[0].set_xlabel("")
        axes[0].text(
            0.5, 1.18,
            title.replace("Medium", "Med").replace(" → ", "→").replace(" · ", " "),
            transform=axes[0].transAxes, ha="center", fontsize=12,
            fontweight="bold",
        )
        axes[0].text(
            0.5, 1.045, f"{row.taxon.strip()} ({timescale})",
            transform=axes[0].transAxes,
            ha="center", fontsize=12, fontstyle="italic",
        )
        records.append({
            key: row[key].item() if isinstance(row[key], np.generic) else row[key]
            for key in ["timescale", "split", "study_id", "point_id_start", "case_index",
                        "taxon", "category", "turn_cosine", "energy_m", "moveformer_full",
                        "history_length", "relative_previous_distance", "relative_distance"]
        })
        records[-1].update(title=title, limits_m=limits,
                           observed_fixes=len(row.history_x_m),
                           es_reduction=float(row.reduction))
    vmax = max(image.get_array().max() for image in images)
    norm = LogNorm(vmin=max(1e-7, vmax * 1e-4), vmax=vmax)
    for image in images:
        image.set_norm(norm)
    colorbar = fig.colorbar(images[0], cax=fig.add_axes([0.955, 0.33, 0.009, 0.52]))
    colorbar.ax.tick_params(labelsize=12)
    colorbar.set_label("Predicted movement probability", fontsize=14)
    handles = [
        Line2D([], [], linestyle="none", label="(c)"),
        Line2D([], [], color=COLORS["history"], marker=".", label="Past locations"),
        Line2D([], [], color="black", marker="o", linestyle="none", label="Start point"),
        Line2D([], [], color=COLORS["truth"], marker="X", linestyle="none", label="Ground truth end point"),
    ]
    legend = fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.70, 0.15),
        ncol=4, frameon=False, fontsize=12, borderaxespad=0,
        columnspacing=0.8, handlelength=1.5, handletextpad=0.4,
    )
    legend.get_texts()[0].set_fontsize(16)
    return records

def main():
    args = arguments("transition_matrix").parse_args()
    provenance = prepare(args)
    sources = RasterSources(args.data / "rasters.json")
    aggregate = json.loads((args.data / "aggregate.json").read_text())
    categories = pd.read_csv(args.data / "layout_categories.csv")
    categories[["Incoming", "Outgoing"]] = categories.category.str.split("→", expand=True)
    matrix = categories.pivot(index="Incoming", columns="Outgoing", values="net_share").reindex(index=STATES, columns=STATES[1:])
    cases = pd.read_parquet(args.data / "cases.parquet").set_index(KEYS, drop=False)
    with np.load(args.data / "probabilities.npz") as saved:
        maps = dict(saved)
    energies = json.loads((args.data / "energies.json").read_text())
    fig = plt.figure(figsize=(14, 5.8))
    left = fig.add_gridspec(
        1, 2, left=0.07, right=0.415, bottom=0.32,
        top=0.82, width_ratios=[1.4, 1], wspace=0.08,
    )
    ax, bar_ax = [fig.add_subplot(cell) for cell in left]
    right = fig.add_gridspec(
        2, 3, left=0.46, right=0.94, bottom=0.205,
        top=0.975, wspace=0.08, hspace=0.04,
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
    shares = pd.Series(aggregate["direction_shares"]).reindex(["Forward", "Reverse", "Lateral", "Unavailable"])
    positions = [0.65, 1.65, 2.65, 3.65]
    bars = bar_ax.barh(
        positions, shares, height=0.38, color=plt.get_cmap("Blues")(0.7)
    )
    bar_ax.bar_label(
        bars, labels=[f"{value:.0%}" for value in shares], fontsize=14, padding=3
    )
    for y, label in zip(positions, shares.index):
        bar_ax.text(
            0, y - 0.25, label, fontsize=12, va="bottom",
            fontstyle="italic" if label == "Unavailable" else "normal",
        )
    bar_ax.set_xlim(0, shares.max() * 1.3)
    bar_ax.set_ylim(4, 0)
    bar_ax.set_xticks([])
    bar_ax.set_yticks([])
    bar_ax.set_xlabel("Turn direction", fontsize=14)
    fig.align_xlabels([ax, bar_ax])
    sns.despine(ax=bar_ax, left=True, bottom=True)

    fig.text(0.2425, 0.87, "Contribution to ES improvement\nvs. MoveFormer",
             ha="center", fontsize=16)
    examples = qualitative_panels(fig, right, cases, maps)
    fig.canvas.draw()
    label_box = fig.legends[0].get_texts()[0].get_window_extent()
    label_y = fig.transFigure.inverted().transform(label_box.get_points().mean(axis=0))[1]
    for panel, label in [(ax, "(a)"), (bar_ax, "(b)")]:
        bounds = panel.get_position()
        fig.text((bounds.x0 + bounds.x1) / 2, label_y, label,
                 ha="center", va="center", fontsize=16)

    for axis in fig.axes:
        axis.set_autoscale_on(False)
    values = np.array([[aggregate["category_shares"][f"{i}→{j}"] for j in STATES[1:]] for i in STATES])
    ax.collections[0].set_array(values)
    for text, value in zip(ax.texts, values.ravel()):
        text.set_text(f"{value:.0%}")
    bar_ax.get_subplotspec().get_gridspec().set_width_ratios([1.2, 1.2])
    for axis, panel in zip(fig.axes[:2], ["(a)", "(b)"]):
        axis.set_position(axis.get_subplotspec().get_position(fig))
        position = axis.get_position()
        next(text for text in fig.texts if text.get_text() == panel).set_x(position.x0 + position.width / 2)
    bar_ax.clear()
    directions = ["Forward", "Reverse", "Lateral", "Unavailable"]
    bar_ax.bar(range(4), [aggregate["direction_shares"][label] for label in directions], width=.82, color=plt.get_cmap("Blues")(.7))
    for x, label in enumerate(directions):
        value = aggregate["direction_shares"][label]
        bar_ax.text(x, value + .012, label, rotation=90, ha="center", va="bottom", fontsize=14,
                    fontstyle="italic" if label == "Unavailable" else "normal")
        bar_ax.text(x, value - .012, f"{value:.0%}", ha="center", va="top", fontsize=12, color="white")
    bar_ax.set(xlim=(-.6, 3.6), ylim=(0, .62), xticks=[], yticks=[])
    bar_ax.set_xlabel("Turn direction", fontsize=14)
    bar_ax.spines[:].set_visible(False)
    for column, (_, timescale, split, study, point, limits) in enumerate(EXAMPLES):
        key = (timescale, split, study, point)
        basemap, _ = local_basemap(cases.loc[key], key, limits, sources=sources)
        ours, baseline = fig.axes[2 + 2 * column:4 + 2 * column]
        ours.images[0].set_data(probability(maps[f"steppy_{column}"]))
        next(t for t in ours.texts if t.get_text().startswith("ES ")).set_text(f"ES {energies[column]:,.0f} m")
        for axis in (ours, baseline):
            axis.images[0].set_cmap(map_probability_cmap())
            axis.imshow(basemap, origin="upper", cmap="gray", vmin=0, vmax=1, alpha=.3,
                        extent=[*axis.get_xlim(), *axis.get_ylim()], zorder=-1)
            axis.set(xlabel="", ylabel="")
    for axis, label in zip(fig.axes[2:4], ["Sᴛᴇᴘᴘʏ", "MoveFormer"]):
        next(text for text in axis.texts if text.get_text() == label).remove()
        axis.set_ylabel(label, fontsize=14, labelpad=2)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"transition_matrix_{provenance['run']}"
    for extension in ("png", "pdf"):
        fig.savefig(args.output_dir / f"{stem}.{extension}", dpi=180, bbox_inches="tight", pad_inches=.15)
    write_json(args.output_dir / f"{stem}.json", dict(inputs=provenance, examples=examples))
    plt.close(fig)


if __name__ == "__main__":
    main()
