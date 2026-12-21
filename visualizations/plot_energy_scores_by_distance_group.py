import pandas as pd

from visualizations import _style as style
from visualizations._common import arguments, prepare, save, update_band


def main():
    args = arguments("energy_scores_by_distance_group").parse_args()
    provenance = prepare(args)
    aggregate = pd.read_csv(args.data / "aggregate.csv")
    layout = pd.read_csv(args.data / "layout.csv")
    counts = pd.read_csv(args.data / "individual_counts.csv")
    fig = style.energy_figure(layout, counts)
    for ax, (split, panel) in zip(fig.axes[:14], [(s, p) for s in style.SPLIT_ORDER for p in style.PANEL_ORDER]):
        ax.set_autoscale_on(False)
        subset = aggregate[(aggregate.split_key == split) & (aggregate.panel == panel)]
        values = subset[subset.method == style.STEPPY].set_index("timescale").loc[style.TIMESCALE_ORDER]
        mean, sem = values.normalized_energy_score_mean, values.normalized_energy_score_sem
        ax.lines[-1].set_ydata(mean)
        update_band(ax, ax.collections[-1], range(4), mean - sem, mean + sem)
        scores = subset.pivot(index="timescale", columns="method", values="normalized_energy_score_mean")[style.PLOT_METHODS]
        baseline = scores.drop(columns=style.STEPPY).min(axis=1).clip(upper=1)
        ax.texts[1].set_text(f"{(scores[style.STEPPY] / baseline - 1).mean():+.0%}")
    save(fig, args.output_dir, f"energy_scores_by_distance_group_{provenance['run']}", provenance)


if __name__ == "__main__":
    main()
