import fcntl
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import wandb


def collect_validation_previews(previews, batch, out):
    remaining = 8 - len(previews)
    if remaining <= 0:
        return

    final_indices = batch["real_mask"].sum(dim=1).long() - 1
    height, width = batch["x"].shape[-2:]
    for index, timestep in enumerate(final_indices[:remaining].tolist()):
        logits = out["next_step_logits"][index, timestep]
        previews.append(
            {
                "input": batch["x"][index, timestep, 0].clone().numpy(),
                "valid": batch["map_valid"][index, timestep, 0].clone().numpy(),
                "log_probs": logits.detach()
                .float()
                .log_softmax(dim=0)
                .reshape(height, width)
                .cpu()
                .numpy(),
                "target": int(batch["target_loc_rowmajor"][index, timestep]),
                "meters_per_pixel": float(batch["scale_features"][index].exp()),
                "id": (
                    f"{batch['study_id'][index]}/{int(batch['point_id_start'][index])}"
                ),
                "band_id": batch["band_ids"][0],
            }
        )


def _validation_image(split, examples, step):
    count = len(examples)
    height, width = examples[0]["input"].shape
    input_values = np.concatenate(
        [
            example["input"][example["valid"]]
            for example in examples
        ]
    )
    input_min, input_max = np.percentile(input_values, (2, 98))
    input_cmap = plt.get_cmap("gray").copy()
    input_cmap.set_bad("lightgray")
    figure, axes = plt.subplots(
        2,
        count,
        figsize=(2.8 * count, 6.5),
        squeeze=False,
        constrained_layout=True,
    )
    try:
        for column, example in enumerate(examples):
            input_image = axes[0, column].imshow(
                np.ma.masked_where(
                    ~example["valid"], example["input"]
                ),
                cmap=input_cmap,
                vmin=input_min,
                vmax=input_max,
            )
            prediction_image = axes[1, column].imshow(
                example["log_probs"],
                cmap="magma",
                vmin=-np.log(height * width),
                vmax=0,
            )
            target = divmod(example["target"], width)
            prediction = divmod(
                int(example["log_probs"].argmax()), width
            )
            prediction_axis = axes[1, column]
            prediction_axis.plot(
                (width - 1) / 2, (height - 1) / 2, "c+"
            )
            prediction_axis.plot(
                target[1],
                target[0],
                "o",
                mfc="none",
                mec="lime",
            )
            prediction_axis.plot(
                prediction[1], prediction[0], "rx"
            )
            axes[0, column].set_title(str(column + 1))
            half_width_km = (
                (width - 1) * example["meters_per_pixel"] / 2000
            )
            prediction_axis.set_xlabel(
                f"{example['meters_per_pixel']:.1f} m/px\n"
                f"±{half_width_km:.1f} km"
            )
            for axis in axes[:, column]:
                axis.set(xticks=[], yticks=[])
        axes[0, 0].set_ylabel("Input")
        axes[1, 0].set_ylabel("Prediction")
        figure.colorbar(
            input_image,
            ax=axes[0, :].tolist(),
            label=examples[0]["band_id"],
        )
        figure.colorbar(
            prediction_image,
            ax=axes[1, :].tolist(),
            label="log cell probability",
        )
        figure.suptitle(f"{split} predictions — checkpoint step {step}")
        identifiers = ", ".join(
            f"{column + 1}: {example['id']}"
            for column, example in enumerate(examples)
        )
        return wandb.Image(
            figure,
            caption=(
                "Rows: input / prediction. Markers: cyan + = center, "
                "lime circle = target, red x = argmax. "
                f"Columns: {identifiers}"
            ),
        )
    finally:
        plt.close(figure)


def new_run_id():
    return wandb.util.generate_id()


def init_training_run(entity, project, name, config):
    if not project:
        return None
    return wandb.init(entity=entity, project=project, name=name, config=config)


def log_validation_result(config, result, lock_path, previews):
    project = config.get("wandb_project")
    if not project:
        return
    try:
        lock_path = Path(lock_path)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with wandb.init(
                entity=config.get("wandb_entity"),
                project=project,
                id=config["validation_wandb_id"],
                resume="allow",
                name=f"{Path(config['run_dir']).name}-validation",
                job_type="validation",
            ) as run:
                run.define_metric("checkpoint_step")
                run.define_metric("validation/*", step_metric="checkpoint_step")
                metrics = {
                    "checkpoint_step": result["step"],
                    "validation/mean_loss": result["mean_loss"],
                    **{
                        f"validation/{split}_loss": loss
                        for split, loss in result["losses"].items()
                    },
                }
                if "energy_scores_m" in result:
                    metrics["validation/mean_energy_score_m"] = (
                        result["mean_energy_score_m"]
                    )
                    for split, score in result["energy_scores_m"].items():
                        metrics[f"validation/{split}_energy_score_m"] = score
                    for split, scores in result["baseline_energy_scores_m"].items():
                        for baseline, score in scores.items():
                            metrics[
                                f"validation/{split}_{baseline}_energy_score_m"
                            ] = score
                for split, examples in previews.items():
                    if examples:
                        metrics[f"validation/{split}_predictions"] = _validation_image(
                            split, examples, result["step"]
                        )
                run.log(metrics)
    except Exception as exc:
        print(f"W&B validation logging failed: {exc}")
