import fcntl
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import wandb

from steppy.decoder import DecoderFeatures


def collect_validation_previews(previews, batch, out, decoder):
    remaining = 8 - len(previews)
    if remaining <= 0:
        return

    final_indices = batch["real_mask"].sum(dim=1).long() - 1
    height, width = out["next_step_heatmaps"].shape[-2:]
    center = (height // 2) * width + width // 2
    center_count = sum(preview["target"] == center for preview in previews)
    selected = []
    for index, timestep in enumerate(final_indices.tolist()):
        target = int(batch["target_loc_rowmajor"][index, timestep])
        if target == center:
            if center_count:
                continue
            center_count += 1
        selected.append((index, timestep))
        if len(selected) == remaining:
            break
    if not selected:
        return

    batch_indices, final_indices = map(torch.tensor, zip(*selected))
    count = len(final_indices)
    device = out["query_hidden"].device
    with torch.no_grad():
        _, component_log_probs, log_mixture = decoder(
            DecoderFeatures(
                query_hidden=out["query_hidden"][
                    batch_indices.to(device), final_indices.to(device)
                ],
                movement_features=batch["movement_features"][
                    batch_indices, final_indices
                ].to(device),
                log_meters_per_pixel=batch["scale_features"][
                    batch_indices
                ].to(device),
            ),
            return_components=True,
        )
    component_log_probs = (
        component_log_probs.detach()
        .float()
        .reshape(count, -1, height, width)
        .cpu()
        .numpy()
    )
    log_mixture = log_mixture.detach().float().cpu().numpy()

    loss_logits = out.get("loss_logits")
    endpoint_rows = (
        None
        if loss_logits is None
        else (out["loss_mask"].sum(1).cumsum(0) - 1).tolist()
    )
    for preview_index, (index, timestep) in enumerate(selected):
        logits = (
            loss_logits[endpoint_rows[index]]
            if loss_logits is not None
            else out["next_step_logits"][index, timestep]
        )
        previews.append(
            {
                "log_probs": logits.detach()
                .float()
                .log_softmax(dim=0)
                .reshape(height, width)
                .cpu()
                .numpy(),
                "target": int(batch["target_loc_rowmajor"][index, timestep]),
                "meters_per_pixel": float(
                    batch["scale_features"][index].exp()
                ),
                "id": (
                    f"{batch['study_id'][index]}/"
                    f"{int(batch['point_id_start'][index])}"
                ),
                "component_log_probs": component_log_probs[preview_index],
                "log_mixture": log_mixture[preview_index],
            }
        )


def _plot_markers(axis, log_probs, target):
    height, width = log_probs.shape
    target = divmod(target, width)
    axis.plot((width - 1) / 2, (height - 1) / 2, "c+")
    axis.plot(target[1], target[0], "rx")


def _movement_validation_image(split, examples, step):
    count = len(examples)
    num_components, height, width = examples[0]["component_log_probs"].shape
    rows = num_components + 1
    figure, axes = plt.subplots(
        rows,
        count,
        figsize=(2.8 * count, 3.0 * rows),
        squeeze=False,
        constrained_layout=True,
    )
    try:
        for column, example in enumerate(examples):
            order = np.argsort(-example["log_mixture"], kind="stable")
            surfaces = [
                *example["component_log_probs"][order],
                example["log_probs"],
            ]
            for row, surface in enumerate(surfaces):
                axis = axes[row, column]
                prediction_image = axis.imshow(
                    surface,
                    cmap="magma",
                    vmin=-np.log(height * width),
                    vmax=0,
                )
                _plot_markers(axis, surface, example["target"])
                axis.set(xticks=[], yticks=[])
                if row < num_components:
                    axis.text(
                        0.03,
                        0.97,
                        f"π={np.exp(example['log_mixture'][order[row]]):.2f}",
                        transform=axis.transAxes,
                        ha="left",
                        va="top",
                        color="white",
                        bbox={
                            "facecolor": "black",
                            "alpha": 0.5,
                            "edgecolor": "none",
                        },
                    )
            axes[0, column].set_title(str(column + 1))
            half_width_km = (
                (width - 1) * example["meters_per_pixel"] / 2000
            )
            axes[-1, column].set_xlabel(
                f"{example['meters_per_pixel']:.1f} m/px\n"
                f"±{half_width_km:.1f} km"
            )
        for row in range(num_components):
            axes[row, 0].set_ylabel(f"Kernel {row + 1}")
        axes[-1, 0].set_ylabel("Final mixture")
        figure.colorbar(
            prediction_image,
            ax=axes.ravel().tolist(),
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
                f"Rows: {num_components} movement kernels / final mixture. "
                "Kernel annotations are mixture weights. Markers: cyan + = center, "
                "red x = target. "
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
        manifest_sha256 = result.get("validation_manifest_sha256")
        manifest_id = manifest_sha256[:8] if manifest_sha256 else None
        manifest_suffix = f"-{manifest_id}" if manifest_id else ""
        tags = ["validation"]
        if config.get("validation_manifest"):
            tags.append(Path(config["validation_manifest"]).stem)
        if manifest_id:
            tags.append(f"manifest-{manifest_id}")
        lock_path = Path(lock_path)
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with wandb.init(
                entity=config.get("wandb_entity"),
                project=f"{project}-validation",
                id=f"{config['validation_wandb_id']}{manifest_suffix}",
                resume="allow",
                name=f"{Path(config['run_dir']).name}-validation{manifest_suffix}",
                job_type="validation",
                tags=tags,
                config={
                    "model": Path(config["run_dir"]).name,
                    "timescale": config.get("timescale"),
                    "timescales": config.get("timescales"),
                    "validation_manifest": config.get("validation_manifest"),
                    "validation_manifest_sha256": manifest_sha256,
                },
            ) as run:
                run.define_metric("checkpoint_step")
                metrics = {"checkpoint_step": result["step"]}
                if "timescales" in result:
                    run.define_metric(
                        "validation/mean_loss", step_metric="checkpoint_step"
                    )
                    metrics["validation/mean_loss"] = result["mean_loss"]
                    if "mean_study_macro_loss" in result:
                        for name in (
                            "mean_study_macro_loss",
                            "mean_normalized_study_macro_energy",
                        ):
                            run.define_metric(
                                f"validation/{name}",
                                step_metric="checkpoint_step",
                            )
                            metrics[f"validation/{name}"] = result[name]
                    for timescale, section in result["timescales"].items():
                        prefix = f"validation/{timescale}"
                        run.define_metric(
                            f"{prefix}/*", step_metric="checkpoint_step"
                        )
                        metrics[f"{prefix}/mean_loss"] = section["mean_loss"]
                        metrics.update(
                            {
                                f"{prefix}/{split}_loss": loss
                                for split, loss in section["losses"].items()
                            }
                        )
                        if "study_macro_losses" in section:
                            metrics[f"{prefix}/mean_study_macro_loss"] = section[
                                "mean_study_macro_loss"
                            ]
                            metrics.update(
                                {
                                    f"{prefix}/{split}_study_macro_loss": loss
                                    for split, loss in section[
                                        "study_macro_losses"
                                    ].items()
                                }
                            )
                        if "energy_scores_m" in section:
                            metrics[f"{prefix}/mean_energy_score_m"] = section[
                                "mean_energy_score_m"
                            ]
                            for split, score in section[
                                "energy_scores_m"
                            ].items():
                                metrics[f"{prefix}/{split}_energy_score_m"] = score
                            if (
                                "normalized_study_macro_energy_scores"
                                in section
                            ):
                                metrics[
                                    f"{prefix}/mean_normalized_study_macro_energy"
                                ] = section["mean_normalized_study_macro_energy"]
                                for split, score in section[
                                    "normalized_study_macro_energy_scores"
                                ].items():
                                    metrics[
                                        f"{prefix}/{split}_normalized_study_macro_energy"
                                    ] = score
                        if config.get("wandb_visualizations"):
                            for split, examples in previews[timescale].items():
                                if examples:
                                    metrics[f"{prefix}/{split}_predictions"] = (
                                        _movement_validation_image(
                                            split, examples, result["step"]
                                        )
                                    )
                else:
                    prefix = (
                        f"validation/{config['timescale']}"
                        if config.get("wandb_timescale_metrics")
                        else "validation"
                    )
                    run.define_metric(
                        f"{prefix}/*", step_metric="checkpoint_step"
                    )
                    metrics.update(
                        {
                            f"{prefix}/mean_loss": result["mean_loss"],
                            **{
                                f"{prefix}/{split}_loss": loss
                                for split, loss in result["losses"].items()
                            },
                        }
                    )
                    if "study_macro_losses" in result:
                        metrics[f"{prefix}/mean_study_macro_loss"] = result[
                            "mean_study_macro_loss"
                        ]
                        metrics.update(
                            {
                                f"{prefix}/{split}_study_macro_loss": loss
                                for split, loss in result[
                                    "study_macro_losses"
                                ].items()
                            }
                        )
                    if "energy_scores_m" in result:
                        metrics[f"{prefix}/mean_energy_score_m"] = result[
                            "mean_energy_score_m"
                        ]
                        for split, score in result["energy_scores_m"].items():
                            metrics[f"{prefix}/{split}_energy_score_m"] = score
                        if "normalized_study_macro_energy_scores" in result:
                            metrics[
                                f"{prefix}/mean_normalized_study_macro_energy"
                            ] = result["mean_normalized_study_macro_energy"]
                            for split, score in result[
                                "normalized_study_macro_energy_scores"
                            ].items():
                                metrics[
                                    f"{prefix}/{split}_normalized_study_macro_energy"
                                ] = score
                    if config.get("wandb_visualizations"):
                        for split, examples in previews.items():
                            if examples:
                                metrics[f"{prefix}/{split}_predictions"] = (
                                    _movement_validation_image(
                                        split, examples, result["step"]
                                    )
                                )
                run.log(metrics)
    except Exception as exc:
        print(f"W&B validation logging failed: {exc}")


def log_full_evaluation_result(config, result, lock_path):
    project = config.get("wandb_project")
    if not project:
        return
    cohorts = {
        split: {
            key: split_result["common"][key]
            for key in (
                "num_points",
                "num_studies",
                "cohort_sha256",
                "source_metrics_sha256",
            )
        }
        for split, split_result in result["splits"].items()
    }
    evaluation_set_id = hashlib.sha256(
        json.dumps(
            {
                "version": result["version"],
                "geometry": result["geometry"],
                "timescale": result["timescale"],
                "cohorts": cohorts,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()[:16]
    manifest_sha256 = result["validation_manifest_sha256"]
    model_name = Path(config["run_dir"]).name
    common_config = {
        "timescale": result["timescale"],
        "evaluation_set_id": evaluation_set_id,
        "evaluation_cohorts": cohorts,
        "full_evaluation_version": result["version"],
        "geometry": result["geometry"],
    }
    methods = next(iter(result["splits"].values()))["common"]["methods"]
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for method in methods:
            is_model = method == "steppy"
            run_id = hashlib.sha256(
                (
                    f"model:{config['validation_wandb_id']}:"
                    f"{result['checkpoint_sha256']}:{evaluation_set_id}"
                    if is_model
                    else f"baseline:{method}:{evaluation_set_id}"
                ).encode()
            ).hexdigest()[:16]
            name = (
                f"{model_name}-{result['timescale']}"
                if is_model and config.get("timescales")
                else model_name if is_model else f"{method}-{result['timescale']}"
            )
            tags = [
                "final",
                f"timescale-{result['timescale']}",
                f"evaluation-set-{evaluation_set_id[:8]}",
            ]
            run_config = {
                **common_config,
                "method": method,
                "model_variant": (
                    "unified"
                    if is_model and config.get("timescales")
                    else "specialist" if is_model else "baseline"
                ),
            }
            if is_model:
                tags.extend(
                    (
                        Path(config["validation_manifest"]).stem,
                        f"manifest-{manifest_sha256[:8]}",
                    )
                )
                run_config.update(
                    {
                        "model": model_name,
                        "checkpoint_step": result["step"],
                        "checkpoint_sha256": result["checkpoint_sha256"],
                        "validation_mean_loss": result["mean_loss"],
                        "validation_manifest": config.get("validation_manifest"),
                        "validation_manifest_sha256": manifest_sha256,
                    }
                )
            else:
                tags.append("baseline")
                run_config.update(
                    {
                        "model": method,
                        "baseline_source": result["baseline_sources"][method],
                    }
                )
            metrics = {
                f"final/{split}/normalized_energy": split_result["common"][
                    "methods"
                ][method]["normalized_study_macro_energy"]
                for split, split_result in result["splits"].items()
            }
            try:
                with wandb.init(
                    entity=config.get("wandb_entity"),
                    project=f"{project}-results",
                    id=run_id,
                    resume="never",
                    name=name,
                    group=evaluation_set_id,
                    job_type=("final-evaluation" if is_model else "final-baseline"),
                    tags=tags,
                    config=run_config,
                ) as run:
                    run.log(metrics)
            except Exception as exc:
                print(f"W&B full-evaluation logging failed for {method}: {exc}")
