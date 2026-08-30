from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


TIMESCALES = ("1h", "12h", "1d", "7d")
SPLITS = ("test_temporal", "test_individual")
DIRECT_METHOD = "ours_direct"
UNIFIED_METHOD = "steppy_unified"
UNIFIED_LABEL = "Ours-unified-1h83750-12h48750-1d58750-7d15000"
METHODS = (
    ("baseline_nomove", "No-move"),
    ("baseline_constvel", "Constant velocity"),
    ("baseline_randomwalk", "CRW"),
    ("issf_linear_alphaearth_only", "iSSF-Linear"),
    ("issf_mlp_alphaearth_only", "iSSF-MLP"),
    ("deepssf_alphaearth_only", "DeepSSF"),
    ("moveformer_alphaearth_only", "MoveFormer"),
    (DIRECT_METHOD, "Ours-direct"),
    (UNIFIED_METHOD, "Ours-unified"),
)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot full MoveBench energy scores.")
    parser.add_argument("summaries", nargs=4, type=Path)
    parser.add_argument("--unified-summaries", nargs=4, type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("visualizations/output/full_energy_scores"),
    )
    parser.add_argument("--marginal-lower-bounds", type=Path)
    parser.add_argument("--contextual-oracle", type=Path)
    parser.add_argument("--model-implied-oracle", type=Path)
    parser.add_argument("--history-reference", type=Path)
    parser.add_argument("--smoothness-lower-bound", type=Path)
    return parser.parse_args()


def load_results(paths):
    results = [json.loads(path.read_text()) for path in paths]
    for timescale, result in zip(TIMESCALES, results):
        if result["timescale"] != timescale:
            raise ValueError(f"expected {timescale}, got {result['timescale']}")
    return results


def main():
    args = parse_args()
    results = load_results(args.summaries)
    unified_results = (
        load_results(args.unified_summaries) if args.unified_summaries else None
    )
    marginal = (
        json.loads(args.marginal_lower_bounds.read_text())
        if args.marginal_lower_bounds
        else None
    )
    contextual = (
        json.loads(args.contextual_oracle.read_text())
        if args.contextual_oracle
        else None
    )
    model_implied = (
        json.loads(args.model_implied_oracle.read_text())
        if args.model_implied_oracle
        else None
    )
    history = (
        json.loads(args.history_reference.read_text())
        if args.history_reference
        else None
    )
    smoothness = (
        json.loads(args.smoothness_lower_bound.read_text())
        if args.smoothness_lower_bound
        else None
    )
    colors = dict(
        zip((method for method, _ in METHODS), plt.get_cmap("tab10").colors)
    )
    figure, axes = plt.subplots(2, 4, figsize=(16, 7), sharey=True)
    maximum = 1.0
    for row, split in enumerate(SPLITS):
        for column, (timescale, result) in enumerate(zip(TIMESCALES, results)):
            methods = dict(result["splits"][split]["common"]["methods"])
            direct_method = "steppy" if "steppy" in methods else "step_lvm"
            methods[DIRECT_METHOD] = methods[direct_method]
            if unified_results:
                methods[UNIFIED_METHOD] = unified_results[column]["splits"][split][
                    "common"
                ]["methods"]["steppy"]
            available = [
                (method, label) for method, label in METHODS if method in methods
            ]
            values = [
                methods[method]["normalized_study_macro_energy"]
                for method, _ in available
            ]
            maximum = max(maximum, *values)
            axis = axes[row, column]
            axis.bar(
                [label for _, label in available],
                values,
                color=[colors[method] for method, _ in available],
            )
            axis.axhline(1.0, color="black", linewidth=0.8, linestyle="--")
            if marginal:
                lower_bound = marginal["timescales"][timescale]["splits"][split][
                    "normalized_study_macro_energy"
                ]
                axis.axhline(
                    lower_bound, color="0.25", linewidth=1.5, linestyle=":"
                )
            if contextual:
                lower_bound = contextual["timescales"][timescale]["splits"][split][
                    "schemes"
                ]["velocity_time"]["16"]["normalized_study_macro_energy"]
                axis.axhline(
                    lower_bound, color="#008b8b", linewidth=1.5, linestyle=":"
                )
            if model_implied:
                lower_bound = model_implied["timescales"][timescale]["splits"][
                    split
                ]["normalized_study_macro_energy"]
                axis.axhline(
                    lower_bound, color="#c51b7d", linewidth=1.5, linestyle=":"
                )
            if history:
                schemes = history["timescales"][timescale]["splits"][split][
                    "schemes"
                ]
                for scheme, color in (
                    ("history", "#6a51a3"),
                    ("individual_history", "#238b45"),
                ):
                    lower_bound = schemes[scheme]["1"]["1"][
                        "normalized_study_macro_energy"
                    ]
                    axis.axhline(
                        lower_bound, color=color, linewidth=1.5, linestyle=":"
                    )
            if smoothness:
                lower_bound = smoothness["timescales"][timescale]["splits"][split][
                    "normalized_study_macro_energy"
                ]
                axis.axhline(
                    lower_bound,
                    color="#e6ab02",
                    linewidth=2,
                    linestyle=":",
                    zorder=5,
                )
            axis.tick_params(axis="x", labelrotation=60)
            if row == 0:
                axis.set_title(timescale)
        axes[row, 0].set_ylabel(
            f"{split}\nNormalized energy score\n(no-move = 1.0)"
        )

    for axis in axes.flat:
        axis.set_ylim(-0.03 if smoothness else 0, maximum * 1.08)
    references = []
    labels = []
    if marginal:
        references.append(
            Line2D([0], [0], color="0.25", linewidth=1.5, linestyle=":")
        )
        labels.append("Marginal oracle (no context)")
    if contextual:
        references.append(
            Line2D([0], [0], color="#008b8b", linewidth=1.5, linestyle=":")
        )
        labels.append("Matched-context reference (k=16)")
    if history:
        for color, label in (
            ("#6a51a3", "Full-history match (1-NN, nonoverlap)"),
            (
                "#238b45",
                "Identity-conditioned match (1-NN, nonoverlap)",
            ),
        ):
            references.append(
                Line2D([0], [0], color=color, linewidth=1.5, linestyle=":")
            )
            labels.append(label)
    if model_implied:
        references.append(
            Line2D([0], [0], color="#c51b7d", linewidth=1.5, linestyle=":")
        )
        labels.append("Ours-implied oracle (self-dispersion)")
    if smoothness:
        references.append(
            Line2D([0], [0], color="#e6ab02", linewidth=2, linestyle=":")
        )
        labels.append("Smoothness lower proxy (95% slope envelope)")
    if references:
        figure.legend(
            references,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=min(3, len(references)),
            frameon=False,
        )
    if unified_results:
        figure.text(
            0.5,
            0.01,
            UNIFIED_LABEL,
            horizontalalignment="center",
        )
    top = 0.9 if len(references) > 3 else 0.95
    figure.tight_layout(
        rect=(0, 0.05 if unified_results else 0, 1, top)
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        figure.savefig(
            args.output_dir / f"movement_only_full_energy_scores.{suffix}",
            dpi=300,
            bbox_inches="tight",
        )
    plt.close(figure)


if __name__ == "__main__":
    main()
