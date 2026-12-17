"""Scalar metrics and run identities in the existing W&B projects."""

from pathlib import Path

import wandb


def start_logging(config, kind, run_id, directory, *, extra=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    run = wandb.init(
        entity=config["logging"]["wandb_entity"],
        project=config["logging"][f"{kind}_project"],
        id=run_id,
        resume="allow",
        dir=str(directory),
        config={**config, **(extra or {})},
    )
    run.define_metric("completed_updates")
    run.define_metric("*", step_metric="completed_updates")
    if kind == "validation":
        run.define_metric("checkpoint_step")
        run.define_metric("validation/*", step_metric="checkpoint_step")
    return run


def validation_metrics(result):
    values = {
        "checkpoint_step": result["step"],
        "validation/mean_normalized_study_macro_energy": result[
            "mean_normalized_study_macro_energy"
        ],
    }
    horizon_means = []
    for horizon, splits in result["groups"].items():
        summaries = []
        for split, group in splits.items():
            studies = list(group["studies"].values())
            summary = {
                "loss": sum(s["count"] * s["mean_nll"] for s in studies)
                / group["count"],
                "study_macro_loss": sum(s["mean_nll"] for s in studies) / len(studies),
                "energy_score_m": sum(s["count"] * s["mean_energy_m"] for s in studies)
                / group["count"],
                "normalized_study_macro_energy": group["normalized_study_macro_energy"],
            }
            summaries.append(summary)
            values.update(
                {
                    f"validation/{horizon}/{split}_{key}": value
                    for key, value in summary.items()
                }
            )
        means = {
            key: sum(summary[key] for summary in summaries) / len(summaries)
            for key in summaries[0]
        }
        horizon_means.append(means)
        values.update(
            {f"validation/{horizon}/mean_{key}": value for key, value in means.items()}
        )
    for key in ("loss", "study_macro_loss"):
        values[f"validation/mean_{key}"] = sum(
            means[key] for means in horizon_means
        ) / len(horizon_means)
    return values


def log_evaluation(run, result):
    values = {"completed_updates": result["step"]}
    if "mean_normalized_study_macro_energy" in result:
        values["mean_normalized_study_macro_energy"] = result[
            "mean_normalized_study_macro_energy"
        ]
        values.update(validation_metrics(result))
    for horizon, splits in result.get("groups", {}).items():
        for split, group in splits.items():
            for key in ("count", "normalized_study_macro_energy"):
                if group[key] is not None:
                    values[f"{horizon}/{split}/{key}"] = group[key]
            for study, metrics in group["studies"].items():
                for key in ("mean_energy_m", "normalized_energy"):
                    values[f"{horizon}/{split}/study/{study}/{key}"] = metrics[key]
    run.log(values)
