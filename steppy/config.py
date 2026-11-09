"""One explicit configuration schema. Relative paths are repository-relative."""

from copy import deepcopy
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
FIELDS = {
    "data": set(
        "train_dataset evaluation_dataset validation_manifest taxonomy_csv context_length horizon_min_hours horizon_max_hours horizon_power study_sampling_alpha target_time_tolerance_factor".split()
    ),
    "model": set(
        "d_model n_layers n_heads mlp_ratio dropout rope_temporal_dim rope_spatial_base rope_temporal_base decoder_hidden_dim fourier_num_frequencies fourier_sigma fourier_seed".split()
    ),
    "training": set(
        "seed batch_size num_workers pin_memory persistent_workers prefetch_factor learning_rate weight_decay ema_decay max_steps validation_interval validation_mode validation_slurm_profile validation_batch_size log_interval timing_interval".split()
    ),
    "evaluation": set("horizons splits full_normalizers".split()),
    "logging": set(
        "wandb_entity training_project validation_project full_evaluation_project".split()
    ),
}
PATHS = {
    "data": (
        "train_dataset",
        "evaluation_dataset",
        "validation_manifest",
        "taxonomy_csv",
    ),
    "evaluation": ("full_normalizers",),
    "training": ("validation_slurm_profile",),
}


def resolve_path(path):
    path = Path(path)
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def validate_config(payload):
    config = deepcopy(payload)
    if (
        set(config) != {"schema_version", *FIELDS}
        or type(config["schema_version"]) is not int
        or config["schema_version"] != 1
    ):
        raise ValueError(
            "expected configuration schema_version 1 and exactly the current sections"
        )
    for section, keys in FIELDS.items():
        if not isinstance(config[section], dict) or set(config[section]) != keys:
            raise ValueError(
                f"{section}: missing or unknown configuration fields: {set(config[section]) ^ keys}"
            )
    d, m, t = config["data"], config["model"], config["training"]
    for section, keys in (
        (d, ("context_length",)),
        (
            m,
            (
                "d_model",
                "n_layers",
                "n_heads",
                "rope_temporal_dim",
                "decoder_hidden_dim",
                "fourier_num_frequencies",
            ),
        ),
        (
            t,
            (
                "batch_size",
                "prefetch_factor",
                "max_steps",
                "validation_interval",
                "validation_batch_size",
                "log_interval",
                "timing_interval",
            ),
        ),
    ):
        for key in keys:
            if type(section[key]) is not int or section[key] <= 0:
                raise ValueError(f"{key} must be a positive integer")
    for section, keys in (
        (d, ("horizon_min_hours", "horizon_max_hours", "target_time_tolerance_factor")),
        (m, ("mlp_ratio", "rope_spatial_base", "rope_temporal_base", "fourier_sigma")),
        (t, ("learning_rate",)),
    ):
        for key in keys:
            if (
                isinstance(section[key], bool)
                or not isinstance(section[key], (int, float))
                or not math.isfinite(section[key])
                or section[key] <= 0
            ):
                raise ValueError(f"{key} must be finite and positive")
    for section, key in (
        (d, "horizon_power"),
        (d, "study_sampling_alpha"),
        (t, "weight_decay"),
    ):
        if (
            not isinstance(section[key], (float, int))
            or isinstance(section[key], bool)
            or not math.isfinite(section[key])
            or section[key] < 0
        ):
            raise ValueError(f"invalid {key}")
    for section, key in ((t, "seed"), (t, "num_workers"), (m, "fourier_seed")):
        if type(section[key]) is not int or section[key] < 0:
            raise ValueError(f"invalid {key}")
    for key in ("pin_memory", "persistent_workers"):
        if type(t[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    if not 0 <= m["dropout"] < 1 or not 0 <= t["ema_decay"] < 1:
        raise ValueError("dropout and ema_decay must be in [0, 1)")
    if d["horizon_max_hours"] <= d["horizon_min_hours"] or m["d_model"] % m["n_heads"]:
        raise ValueError("invalid horizon range or head width")
    spatial = m["d_model"] // m["n_heads"] - m["rope_temporal_dim"]
    if spatial <= 0 or spatial % 4 or m["rope_temporal_dim"] % 2:
        raise ValueError("invalid rotary dimensions")
    if t["validation_mode"] not in ("inline", "async_slurm"):
        raise ValueError("validation_mode must be inline or async_slurm")
    if config["evaluation"]["horizons"] != ["1h", "12h", "1d", "7d"] or config[
        "evaluation"
    ]["splits"] != ["test_temporal", "test_individual"]:
        raise ValueError("evaluation requires the four pinned horizons and both splits")
    for section, keys in PATHS.items():
        for key in keys:
            if not isinstance(config[section][key], str) or not config[section][key]:
                raise ValueError(f"{key} requires an explicit path")
            config[section][key] = str(resolve_path(config[section][key]))
    for value in config["logging"].values():
        if not isinstance(value, str) or not value:
            raise ValueError("logging identities must be nonempty strings")
    return config


def load_config(path):
    return validate_config(yaml.safe_load(resolve_path(path).read_text()))
