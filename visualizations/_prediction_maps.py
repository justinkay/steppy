from visualizations._common import COLORS
from visualizations._maps import map_probability_cmap
import numpy as np
from matplotlib.patches import Rectangle

METHOD_BACKGROUND_ALPHA = 0.15

def draw_width_scale(ax, width_m, fontsize, at_bottom=False, bars=True):
    unit = 1000 if width_m >= 1000 else 1
    distance_unit = "km" if unit == 1000 else "m"
    distance = width_m / unit
    distance_text = f"{distance:,.0f}" if distance >= 1000 else f"{distance:.3g}"
    label = ax.text(0.5, 0.04 if at_bottom else 0.96, f"{distance_text} {distance_unit}",
                    transform=ax.transAxes, ha="center", va="bottom" if at_bottom else "top", fontsize=fontsize, zorder=8)
    if not bars:
        label.set_bbox(dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))
        return
    ax.apply_aspect()
    box = label.get_window_extent(ax.figure.canvas.get_renderer()).transformed(ax.transAxes.inverted())
    ax.add_patch(Rectangle((0.025, box.y0 - 0.02), 0.95, box.height + 0.04,
                           transform=ax.transAxes, facecolor="white", edgecolor="none", alpha=0.8, zorder=7))
    center = (box.y0 + box.y1) / 2
    cap = box.height * 0.25
    for outer, inner in [(0.06, box.x0 - 0.025), (0.94, box.x1 + 0.025)]:
        ax.plot([inner, outer, outer, outer], [center, center, center - cap, center + cap],
                transform=ax.transAxes, color="black", lw=fontsize / 20,
                solid_capstyle="butt", zorder=8)

def draw_trajectory(ax, history, truth, scale=1, linewidth=0.7, connect=True, time_near=None):
    color = COLORS["history"] if time_near is None else "#a0a0a0"
    ax.plot(*history.T, color=color, marker="." if time_near is None else None,
            lw=linewidth * scale if connect else 0, ms=3 * scale, alpha=0.7)
    if time_near is not None:
        time_near = np.asarray(time_near, dtype=bool)
        for selected, point_color, zorder in [(~time_near, "#909090", 2.1), (time_near, "#9400d3", 2.2)]:
            ax.scatter(*history[selected].T, s=55 * scale ** 2, c=point_color,
                       edgecolors="white", lw=0.4 * scale, zorder=zorder)
    for start, end in zip(history[-4:-1], history[-3:]) if connect else []:
        ax.annotate("", xy=end, xytext=start,
                    arrowprops=dict(arrowstyle="->", color=color, lw=scale,
                                    mutation_scale=10 * scale, clip_on=True, clip_path=ax.patch))
    ax.scatter(0, 0, s=32 * scale ** 2, c="black", edgecolors="white", lw=0.8 * scale, zorder=5)
    ax.scatter(*truth, s=70 * scale ** 2, marker="X", c=COLORS["truth"],
               edgecolors="white", lw=0.8 * scale, zorder=6)

def draw_row(axes, row, probabilities, energies, bounds, basemap, terrain, overlay, norm, scale=1, history_points=16, connect_history=True, history_time_near=None):
    history = np.column_stack([row.history_x_m, row.history_y_m])[-history_points:]
    truth = np.array([row.truth_x_m, row.truth_y_m])
    width = bounds[2] - bounds[0]
    labels_at_bottom = min(0, truth[1]) > bounds[1] + 0.8 * width
    unit = 1000 if width >= 2000 else 1
    extent = bounds[[0, 2, 1, 3]] / unit
    box = {"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 2 * scale}
    axes[0].imshow(basemap, origin="upper", extent=extent, zorder=-1)
    if overlay is not None:
        axes[0].imshow(overlay, origin="upper", extent=extent, interpolation="nearest", zorder=-0.5)
    for ax, p, energy in zip(axes[1:], probabilities, energies):
        ax.imshow(terrain, origin="upper", cmap="gray", vmin=0, vmax=1,
                  alpha=METHOD_BACKGROUND_ALPHA, extent=extent, zorder=-1)
        im = ax.imshow(p, origin="upper", interpolation="nearest", cmap=map_probability_cmap(), norm=norm,
                       extent=np.array([-50.5, 50.5, -50.5, 50.5]) * float(row.pixel_size_m) / unit)
        ax.text(0.04, 0.04 if labels_at_bottom else 0.96, f"ES {energy:,.0f} m", transform=ax.transAxes,
                ha="left", va="bottom" if labels_at_bottom else "top", fontsize=18 * scale, bbox=box)
    for ax in axes:
        draw_trajectory(ax, history / unit, truth / unit, scale, linewidth=1 if ax is axes[0] else 0.7,
                        connect=connect_history, time_near=history_time_near)
        ax.set(xlim=bounds[[0, 2]] / unit, ylim=bounds[[1, 3]] / unit,
               aspect="equal", xticks=[], yticks=[])
        ax.spines[["top", "right"]].set_visible(False)
        for spine in ax.spines.values():
            spine.set_linewidth(0.8 * scale)
    axes[0].plot([0, truth[0] / unit], [0, truth[1] / unit], "--", lw=1.2 * scale, color=COLORS["truth"])
    draw_width_scale(axes[0], width, fontsize=18 * scale, at_bottom=labels_at_bottom)
    return im
