from visualizations._common import KEYS, arguments, prepare
from visualizations._maps import RasterSources, local_basemap, local_water_distance
from visualizations._prediction_maps import METHOD_BACKGROUND_ALPHA, draw_row, draw_trajectory, draw_width_scale
from steppy.artifacts import write_json

import json
import textwrap
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, to_rgba
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

METHODS = [("baseline_randomwalk", "CRW"), ("issf_linear_alphaearth_only", "iSSF"),
           ("deepssf_alphaearth_only", "deepSSF"), ("moveformer_full", "MoveFormer")]

SPLITS = [("test_temporal", "MoveBench temporal split"), ("test_individual", "MoveBench individual split")]
ROWS_PER_SPLIT = 6
PAGE_HEIGHT = 8.95
DISPLAY_HISTORY_POINTS = 16
EXTENT_HISTORY_POINTS = 8
HORIZONS = {"1h": "1 hour", "12h": "12 hour", "1d": "1 day", "7d": "7 day"}
GROUPS = {
    "bird_short_medium": ("Birds < 650km", "birds_lt650km"),
    "bird_long": ("Birds > 650km", "birds_gt650km"),
    "mammal_short": ("Mammals < 25km", "mammals_lt25km"),
    "mammal_medium_long": ("Mammals > 25km", "mammals_gt25km"),
    "marine_all": ("Marine", "marine"),
    "reptiles_all": ("Terrestrial Reptile", "terrestrial_reptile"),
}
def pad_labels(bounds, row, increment, *, marker_ceiling=0.75, force_top=False):
    width = bounds[2] - bounds[0]
    marker_y = (np.array([0, row.truth_y_m]) - bounds[1]) / width
    if (force_top or marker_y.min() <= 0.8) and marker_y.max() > marker_ceiling:
        # Add space above the markers for top labels, keeping the view square.
        expanded_width = np.ceil(width * marker_y.max() / marker_ceiling / increment) * increment
        bounds[[0, 2]] += np.array([-0.5, 0.5]) * (expanded_width - width)
        bounds[3] = bounds[1] + expanded_width
    return bounds

def trajectory_bounds(row, history_points):
    history = np.column_stack([row.history_x_m, row.history_y_m])[-history_points:]
    points = np.vstack([history, [0, 0], [row.truth_x_m, row.truth_y_m]])
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    width = max(np.ptp(points, axis=0).max() * 1.25, 12 * row.pixel_size_m)
    increment = 10 ** np.floor(np.log10(width))
    width = np.ceil(width / increment) * increment
    return pad_labels(np.r_[center - width / 2, center + width / 2], row, increment)

def draw_page(cases, selection, probability_rows, energy_rows, title, output, *, sources, split_groups=True, formats=("png",), pdf150_output=None):
    """Shared page layout for cached predictions, with optional split headings."""
    for record in selection["rows"]:
        for name, values in record.get("display_history", {}).items():
            cases.at[tuple(record["key"]), name] = np.asarray(values)
    history_views = np.array([trajectory_bounds(cases.loc[tuple(r["key"])], EXTENT_HISTORY_POINTS)
                              for r in selection["rows"]])
    history_widths = history_views[:, 2] - history_views[:, 0]
    prediction_widths = np.array([101 * float(cases.loc[tuple(r["key"])].pixel_size_m)
                                  for r in selection["rows"]])
    needs_inset = history_widths > 1.5 * prediction_widths
    display_views = history_views.copy()
    for i in np.flatnonzero(needs_inset):
        width = prediction_widths[i]
        row = cases.loc[tuple(selection["rows"][i]["key"])]
        display_views[i] = pad_labels(np.array([-width / 2, -width / 2, width / 2, width / 2]),
                                      row,
                                      10 ** np.floor(np.log10(width)))
        history_views[i] = pad_labels(history_views[i], row, 10 ** np.floor(np.log10(history_widths[i])),
                                     marker_ceiling=0.65, force_top=True)
    display_widths = display_views[:, 2] - display_views[:, 0]
    norm = LogNorm(1e-4, 1)
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "savefig.facecolor": "white"})
    fig = plt.figure(figsize=(5.5, PAGE_HEIGHT))
    fig.suptitle(title, fontsize=11, y=0.995)
    # Positions are in inches so every map remains square at the ICLR text width.
    left, cell = 1.10, 0.645 if split_groups else (PAGE_HEIGHT - 0.55) / 14 - 0.015
    gap = 0.665 - cell
    scale = 0.34 * cell / 0.645
    all_axes, display_rows = [], []
    for group, (split, title) in enumerate(SPLITS if split_groups else [(None, "")]):
        top = 8.34 - group * 4.34 if split_groups else 8.55
        heading = top + (0.245 if group == 0 else 0.195)
        if split_groups:
            fig.text(0.5, heading / PAGE_HEIGHT, title, ha="center", fontsize=9)
        indices = sorted((i for i, r in enumerate(selection["rows"]) if split is None or r["key"][1] == split),
                         key=lambda i: display_widths[i])
        for within, i in enumerate(indices):
            record = selection["rows"][i]
            display_rows.append(record)
            key = tuple(record["key"])
            row = cases.loc[key]
            bottom = top - cell - within * (0.66 if split_groups else cell + 0.015)
            axes = [fig.add_axes([(left + c * (cell + gap)) / 5.5, bottom / PAGE_HEIGHT, cell / 5.5, cell / PAGE_HEIGHT]) for c in range(6)]
            all_axes.extend(axes)
            probabilities, energies = probability_rows[i], energy_rows[i]
            history_points = record.get("displayed_history_points", DISPLAY_HISTORY_POINTS)
            connect_history = record.get("connect_history", True)
            time_near = record.get("history_time_near")
            history_bounds = history_views[i]
            bounds = display_views[i]
            half_width = prediction_widths[i] / 2
            inset_needed = needs_inset[i]
            basemap, map_metadata = local_basemap(row, key, bounds, sources=sources, color=True)
            terrain, terrain_metadata = local_basemap(row, key, bounds, sources=sources)
            terrain_metadata["opacity"] = METHOD_BACKGROUND_ALPHA
            distance, water_metadata = local_water_distance(row, key, bounds, sources=sources, timescale=record.get("water_timescale", "1h"))
            water = np.empty((*distance.shape, 4))
            water[:] = to_rgba("#66b3ff")
            water[..., 3] = (np.isfinite(distance) & (distance == 0)) * 0.30
            record.update(bounds_m=history_bounds.tolist(), basemap=map_metadata,
                          prediction_basemap=terrain_metadata,
                          water_overlay=dict(**water_metadata, color="#66b3ff", opacity=0.30))
            display_probabilities = [p / p.max() for p in probabilities]
            im = draw_row(axes, row, display_probabilities, energies, bounds,
                          basemap, terrain, water, norm, scale=scale, history_points=history_points,
                          connect_history=connect_history, history_time_near=time_near)
            record["display_bounds_m"] = bounds.tolist()
            record["display_width_m"] = float(bounds[2] - bounds[0])
            record["display_half_width_m"] = float((bounds[2] - bounds[0]) / 2)
            if inset_needed:
                truth = np.array([row.truth_x_m, row.truth_y_m])
                markers = (np.array([[0, 0], truth]) - bounds[:2]) / (bounds[2:] - bounds[:2])
                size, clearance = 0.40, 0.05
                # Bottom corners avoid the scale label; reject any covering either marker.
                corner = next(np.array(xy) for xy in [(0.565, 0.035), (0.035, 0.035)]
                              if not np.any(np.all((markers >= np.array(xy) - clearance)
                                                   & (markers <= np.array(xy) + size + clearance), axis=1)))
                inset = axes[0].inset_axes([*corner, size, size], zorder=10)
                all_axes.append(inset)
                extent = history_bounds[[0, 2, 1, 3]] / 1000
                history_map, _ = local_basemap(row, key, history_bounds, sources=sources, color=True)
                distance, _ = local_water_distance(row, key, history_bounds, sources=sources, timescale=record.get("water_timescale", "1h"))
                water[..., 3] = (np.isfinite(distance) & (distance == 0)) * 0.30
                inset.imshow(history_map, origin="upper", extent=extent)
                inset.imshow(water, origin="upper", extent=extent, interpolation="nearest")
                history = np.column_stack([row.history_x_m, row.history_y_m])[-history_points:]
                draw_trajectory(inset, history / 1000, truth / 1000, scale=0.23 * cell / 0.645, linewidth=1,
                                connect=connect_history, time_near=time_near)
                inset.add_patch(Rectangle(np.array([-half_width, -half_width]) / 1000, 2 * half_width / 1000, 2 * half_width / 1000,
                                          fill=False, edgecolor="black", linestyle="--", linewidth=0.4))
                inset.set(xlim=history_bounds[[0, 2]] / 1000, ylim=history_bounds[[1, 3]] / 1000,
                          aspect="equal", xticks=[], yticks=[])
                for spine in inset.spines.values():
                    spine.set_linewidth(0.5)
                    spine.set_edgecolor("white")
                draw_width_scale(inset, history_bounds[2] - history_bounds[0], fontsize=3.5, bars=False)
                record["history_inset"] = dict(bounds_m=history_bounds.tolist(), column="Map",
                                                axes_rectangle=[*corner.tolist(), size, size],
                                                marker_clearance_axes=clearance, prediction_region_outlined=True)
            if within == 0:
                for ax, title in zip(axes, ["Map", *[label for _, label in METHODS], "Sᴛᴇᴘᴘʏ"]):
                    ax.set_title(title, fontsize=7.1, fontweight="normal", pad=4)
            scientific = "\n".join(r"$\mathit{" + line.replace(" ", r"\ ") + "}$"
                                   for line in textwrap.wrap(record["taxon"], width=22, break_long_words=False))
            common_name = textwrap.fill(record["common_name"].replace("'S", "'s"), width=22, break_long_words=False, break_on_hyphens=False)
            note = "\n" + record["row_note"] if "row_note" in record else ""
            axes[0].set_ylabel(f"{record['study_name']}\n{common_name}\n({scientific}){note}",
                               fontsize=5.4, labelpad=6, rotation=0, ha="right", va="center")
    colorbar_bounds = [0.931, 0.19, 0.008, 0.56]
    if not split_groups and len(display_rows) < 14:
        height = len(display_rows) * (cell + 0.015) - 0.015
        colorbar_bounds = [0.931, (8.55 - height) / PAGE_HEIGHT, 0.008, height / PAGE_HEIGHT]
    colorbar = fig.colorbar(im, cax=fig.add_axes(colorbar_bounds))
    colorbar.ax.tick_params(labelsize=5, width=0.4, length=2, pad=1)
    colorbar.set_label("Probability relative to panel maximum", fontsize=6, labelpad=1)
    colorbar.outline.set_linewidth(0.4)
    if "footer" in selection:
        fig.text(0.5, 0.006, selection["footer"], ha="center", va="bottom", fontsize=4.5)
    fig.canvas.draw()
    if not split_groups:
        for ax in all_axes:
            label = ax.yaxis.label
            box = label.get_window_extent(fig.canvas.get_renderer())
            if label.get_text() and box.x0 < 4:
                label.set_fontsize(label.get_fontsize() * (box.x1 - 4) / box.width)
            if label.get_text() and "footer" in selection and box.height > ax.bbox.height:
                label.set_fontsize(label.get_fontsize() * ax.bbox.height / box.height)
        fig.canvas.draw()
    assert all(abs(ax.bbox.width - ax.bbox.height) < 1e-6 for ax in all_axes)
    for extension in formats:
        fig.savefig(output.with_suffix(f".{extension}"), dpi=400)
    if pdf150_output is not None:
        pdf150_output.parent.mkdir(parents=True, exist_ok=True)
        # Match the existing compact PDFs: keep forecast grids at native resolution.
        for ax in all_axes:
            for artist in ax.images:
                if artist.get_array().shape == (101, 101):
                    artist.set_interpolation("none")
        fig.savefig(pdf150_output, dpi=150)
    plt.close(fig)
    selection["rows"] = display_rows
    selection["crop_rule"] = f"Square enclosing {EXTENT_HISTORY_POINTS} recent locations, current location and target; 25% padding; minimum 12 pixels; expand upward as needed to keep markers below top labels"
    return dict(
        **selection, figure_inches=[5.5, PAGE_HEIGHT], square_cell_inches=cell,
        iclr_text_area_inches=[5.5, 9.0], rows_per_split=ROWS_PER_SPLIT if split_groups else None,
        displayed_history_points=DISPLAY_HISTORY_POINTS if split_groups else None,
        extent_history_points=EXTENT_HISTORY_POINTS,
        row_order="Ascending displayed main-map width" + (" within each split" if split_groups else "") + "; stable order for ties",
        scale_label="displayed main-map width centered between capped bars; inset width as text only",
        method_background_opacity=METHOD_BACKGROUND_ALPHA,
        view_rule="Use native prediction grid with a map history inset when history-view width exceeds 1.5 times the grid width; expand the main view as needed to keep markers clear of labels",
        normalization=dict(scale="log", reference="per-panel full-grid maximum", transform="p / p.max()",
                           vmin=norm.vmin, vmax=norm.vmax),
    )

def main():
    parser = arguments("prediction_pages")
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--horizon", choices=HORIZONS)
    args = parser.parse_args()
    provenance = prepare(args)
    sources = RasterSources(args.data / "rasters.json")
    cases = pd.read_parquet(args.data / "cases.parquet").set_index(KEYS)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for group in ([args.group] if args.group else GROUPS):
        for horizon in ([args.horizon] if args.horizon else HORIZONS):
            folder = args.data / f"{group}_{horizon}"
            selection = json.loads((folder / "selection.json").read_text())
            energies = json.loads((folder / "energies.json").read_text())
            with np.load(folder / "probabilities.npz") as maps:
                probabilities = [maps[f"row_{i}"] for i in range(len(selection["rows"]))]
            stem = args.output_dir / f"prediction_page_{GROUPS[group][1]}_{horizon}_{provenance['run']}"
            metadata = draw_page(cases.copy(deep=True), selection, probabilities, energies,
                                 f"{GROUPS[group][0]} · {HORIZONS[horizon]} forecast horizon", stem,
                                 sources=sources, pdf150_output=stem.with_suffix(".pdf"))
            write_json(stem.with_suffix(".json"), dict(**metadata, inputs=provenance))
            print(stem.with_suffix(".pdf"), flush=True)


if __name__ == "__main__":
    main()
