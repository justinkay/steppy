import json
import pandas as pd

from visualizations import _style as style
from visualizations._common import arguments, prepare, save


def main():
    args = arguments("energy_scores_by_scenario").parse_args()
    provenance = prepare(args)
    aggregate = pd.read_csv(args.data / "aggregate.csv")
    counts = pd.read_csv(args.data / "individual_counts.csv")
    panels = json.loads((args.data / "panels.json").read_text())
    fig = style.energy_figure(aggregate, counts, panel_titles=panels,
                             share_y=False, show_nomove=False,
                             show_percentages=True, heading="Movement scenarios")
    save(fig, args.output_dir, f"energy_scores_by_scenario_{provenance['run']}", provenance)


if __name__ == "__main__":
    main()
