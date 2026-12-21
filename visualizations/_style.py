import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, MaxNLocator
from matplotlib.transforms import ScaledTranslation
import numpy as np
import pandas as pd
import seaborn as sns

NORMALIZE_BY = "baseline_nomove"
STEPPY = "steppy"
OURS_METHODS = {STEPPY}
PLOT_METHODS = [
    "baseline_randomwalk",
    "issf_linear",
    "deepssf",
    "moveformer",
    STEPPY,
]
SPLIT_ORDER = ["test_temporal", "test_individual"]
SPLIT_LABELS = {
    "test_temporal": "Temporal Split",
    "test_individual": "Individual Split",
}
TIMESCALE_ORDER = ["1h", "12h", "1d", "7d"]
SHORT_KM = 25.0
LONG_KM = 650.0
AVERAGE_PANEL = "all_average"
PANEL_ORDER = [
    "bird_short_medium",
    "bird_long",
    "mammal_short",
    "mammal_medium_long",
    "marine_all",
    "reptiles_all",
    AVERAGE_PANEL,
]
PANEL_TITLES = {
    "bird_short_medium": "Bird < 650km",
    "bird_long": "Bird > 650km",
    "mammal_short": "Mammal < 25km",
    "mammal_medium_long": "Mammal > 25km",
    "marine_all": "Marine",
    "reptiles_all": "Terrestrial Reptile",
    AVERAGE_PANEL: "All",
}
METHOD_COLORS = {
    "baseline_randomwalk": "#363636",
    "issf_linear": "#c1121f",
    "deepssf": "#003049",
    "moveformer": "#669bbc",
    STEPPY: "#1D51DF",
}

def _method_label(method: str) -> str:
    if method == "issf_linear":
        return "issf"
    if method == STEPPY:
        # Unicode small caps render \textsc{Steppy} without requiring LaTeX.
        return "Sᴛᴇᴘᴘʏ"
    return (
        str(method)
        .replace("baseline", "")
        .replace("_", " ")
        .replace("randomwalk", "crw")
    )

def energy_figure(
    aggregate: pd.DataFrame,
    individual_counts: pd.DataFrame,
    *,
    panel_titles: dict[str, str] | None = None,
    share_y: bool = True,
    show_nomove: bool = True,
    show_percentages: bool = True,
    heading: str = "Main forecasting results",
):
    custom_panels = panel_titles is not None
    panel_order = list(panel_titles) if custom_panels else PANEL_ORDER
    panel_titles = PANEL_TITLES if panel_titles is None else panel_titles
    sns.set_theme(style="whitegrid", context="talk")
    minimum = (
        aggregate["normalized_energy_score_mean"]
        - aggregate["normalized_energy_score_sem"]
    ).min()
    maximum = (
            aggregate["normalized_energy_score_mean"]
            + aggregate["normalized_energy_score_sem"]
        ).max()
    x_index = {timescale: index for index, timescale in enumerate(TIMESCALE_ORDER)}
    limits = (minimum, 0.95 * maximum)
    ticks = [0.7, 1, 2, 4]
    count_map = {
        (row.split_key, row.panel): int(row.n_individuals)
        for row in individual_counts.itertuples(index=False)
    }
    fig, axes = plt.subplots(
        len(SPLIT_ORDER),
        len(panel_order),
        figsize=(17.5, 7.5),
        sharex=True,
        squeeze=False,
    )

    for row_index, split_key in enumerate(SPLIT_ORDER):
        for column_index, panel in enumerate(panel_order):
            ax = axes[row_index, column_index]
            if show_nomove:
                ax.axhline(
                    1.0,
                    color="black",
                    linestyle="--",
                    linewidth=1.0,
                    label="don't move",
                )
            subset = aggregate[
                (aggregate["split_key"] == split_key)
                & (aggregate["panel"] == panel)
            ]
            if not share_y:
                mean = subset["normalized_energy_score_mean"]
                sem = subset["normalized_energy_score_sem"]
                lower, upper = (mean - sem).min(), (mean + sem).max()
                if show_nomove:
                    lower, upper = min(lower, 1.0), max(upper, 1.0)
                padding = 0.25 * np.log(upper / lower)
                limits = (lower * np.exp(-padding), upper * np.exp(padding))
                locator = (
                    MaxNLocator(nbins=3)
                    if limits[1] / limits[0] <= 10
                    else LogLocator(subs=(1, 3), numticks=12)
                )
                ticks = [t for t in locator.tick_values(*limits) if limits[0] <= t <= limits[1]]
            for method in PLOT_METHODS:
                method_rows = subset[subset["method"] == method].copy()
                if method_rows.empty:
                    continue
                method_rows["x"] = method_rows["timescale"].map(x_index)
                method_rows = method_rows.sort_values("x")
                x = method_rows["x"].to_numpy(dtype=float)
                mean = method_rows["normalized_energy_score_mean"].to_numpy(
                    dtype=float
                )
                sem = method_rows["normalized_energy_score_sem"].to_numpy(
                    dtype=float
                )
                ax.plot(
                    x,
                    mean,
                    marker=None if "baseline" in method else "o",
                    linewidth=2.0,
                    color=METHOD_COLORS[method],
                    label=_method_label(method),
                    linestyle="--" if "baseline" in method else None,
                )
                ax.fill_between(
                    x,
                    mean - sem,
                    mean + sem,
                    color=METHOD_COLORS[method],
                    alpha=0.1,
                )

            ax.set_xticks(range(len(TIMESCALE_ORDER)), TIMESCALE_ORDER)

            ax.set_ylim(*limits)

            ax.set_yscale("log")
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(
                FuncFormatter(lambda value, _: f"{value:g}")
            )
            ax.yaxis.set_minor_locator(FixedLocator([]))
            ax.grid(True, linewidth=0.4, alpha=0.4)

            if row_index == 0:
                ax.set_title(panel_titles[panel])
            if column_index != 0 and share_y:
                ax.set_yticks([])
            ax.text(
                0.03,
                0.95,
                f"n={count_map.get((split_key, panel), 0)}",
                transform=ax.transAxes,
                ha="left",
                va="top",
            )
            if show_percentages:
                scores = subset.pivot(
                    index="timescale",
                    columns="method",
                    values="normalized_energy_score_mean",
                )[PLOT_METHODS]
                next_best = scores.drop(columns=STEPPY).min(axis=1)
                if show_nomove:
                    next_best = next_best.clip(upper=1.0)
                relative_change = (scores[STEPPY] / next_best - 1).mean()
                ax.text(
                    0.97,
                    0.05,
                    f"{relative_change:+.0%}",
                    transform=ax.transAxes,
                    ha="right",
                    va="bottom",
                    color=METHOD_COLORS[STEPPY],
                    fontweight="bold" if panel == AVERAGE_PANEL else "normal",
                )
            if column_index == 0:
                ax.set_ylabel(SPLIT_LABELS[split_key])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=6,
        fontsize=20,
        frameon=False,
        bbox_to_anchor=(0.5, 0.835),
    )
    fig.suptitle(
        rf"$\bf{{{heading.replace(' ', '~')}:}}$ Normalized energy score (↓) on MoveBench", y=0.875
    )

    fig.tight_layout(rect=(0, 0.04, 1, 0.85), w_pad=0, h_pad=0.2)
    column_gap = axes[0, 1].get_position().x0 - axes[0, 0].get_position().x1
    row_gap = column_gap * fig.get_figwidth() / fig.get_figheight()
    panel_height = (
        fig.subplotpars.top - fig.subplotpars.bottom
        - (len(SPLIT_ORDER) - 1) * row_gap
    ) / len(SPLIT_ORDER)
    fig.subplots_adjust(hspace=row_gap / panel_height)
    for ax in axes[-1]:
        labels = ax.get_xticklabels()
        for label, offset in ((labels[0], 3), (labels[-1], -3)):
            label.set_transform(
                label.get_transform()
                + ScaledTranslation(offset / 72, 0, fig.dpi_scale_trans)
            )
    fig.canvas.draw()

    if AVERAGE_PANEL in panel_order:
        for average_ax in axes[:, -1]:
            average_ax.set_facecolor("white")
        average_bboxes = [
            ax.get_tightbbox(fig.canvas.get_renderer()).transformed(
                fig.transFigure.inverted()
            )
            for ax in axes[:, -1]
        ]
        pad = 0.01
        background_left = axes[0, -1].get_position().x0 - column_gap / 2
        background_bottom = max(0.0, min(box.y0 for box in average_bboxes) - pad)
        background_right = axes[0, -1].get_position().x1 + column_gap / 2
        background_top = min(1.0, max(box.y1 for box in average_bboxes) + pad)
        average_background_ax = fig.add_axes(
            [
                background_left,
                background_bottom,
                background_right - background_left,
                background_top - background_bottom,
            ],
            zorder=0,
        )
        average_background_ax.set_facecolor("#f2f2f2")
        average_background_ax.set_xticks([])
        average_background_ax.set_yticks([])
        for spine in average_background_ax.spines.values():
            spine.set_visible(False)
        average_background_ax.set_in_layout(False)
        for row_axes in axes:
            for ax in row_axes:
                ax.set_zorder(1)

    return fig
