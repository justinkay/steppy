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
    return run


def log_evaluation(run, result):
    values = {"completed_updates": result["step"]}
    if "mean_normalized_study_macro_energy" in result:
        values["mean_normalized_study_macro_energy"] = result[
            "mean_normalized_study_macro_energy"
        ]
    for horizon, splits in result.get("groups", {}).items():
        for split, group in splits.items():
            for key in ("count", "normalized_study_macro_energy"):
                if group[key] is not None:
                    values[f"{horizon}/{split}/{key}"] = group[key]
            for study, metrics in group["studies"].items():
                for key in ("mean_energy_m", "normalized_energy"):
                    values[f"{horizon}/{split}/study/{study}/{key}"] = metrics[key]
    run.log(values)
