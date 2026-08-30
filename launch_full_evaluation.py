from __future__ import annotations

import argparse
import json
from pathlib import Path

from movebench.geometry import LOCAL_GEOMETRY

from full_evaluate import REPO_DIR, VERSION, model_output_dir, prepare_model
from launch_slurm import (
    MOVEBENCH2_ENV,
    load_slurm_defaults,
    render_script,
    submit_script,
)
from steppy import defaults as step_defaults


CPU_CONFIG = REPO_DIR / "configs/slurm/full-evaluation-cpu.yaml"
MAX_PARALLEL = 16


def parse_args():
    parser = argparse.ArgumentParser(description="Launch full energy evaluation.")
    commands = parser.add_subparsers(dest="command", required=True)
    model = commands.add_parser("model")
    model.add_argument("--run-dir", type=Path, required=True)
    model.add_argument("--dry-run", action="store_true")
    model.add_argument(
        "--timescales", nargs="+", choices=step_defaults.TIMESCALES
    )
    model.add_argument("--exclude")
    model.add_argument("--step", type=int)
    return parser.parse_args()


def array_script(defaults, job_name, count, command, output):
    defaults = dict(defaults)
    defaults["array"] = f"0-{count - 1}%{MAX_PARALLEL}"
    return render_script(REPO_DIR, defaults, job_name, command, output)


def launch_pair(array, aggregate, dry_run):
    if dry_run:
        print(array)
        print(aggregate)
        return
    array_job = submit_script(array).split(";")[0]
    aggregate_job = submit_script(
        aggregate, f"--dependency=afterok:{array_job}"
    ).split(";")[0]
    print(f"shards: {array_job}")
    print(f"aggregate: {aggregate_job}")


def launch_model_timescale(
    config, run_dir, dry_run, timescale, exclude=None, step=None
):
    manifest = prepare_model(run_dir, step=step, timescale=timescale)
    output_dir = model_output_dir(manifest)
    summary_path = output_dir / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        if (
            summary.get("version") == VERSION
            and summary.get("geometry") == LOCAL_GEOMETRY
            and summary["checkpoint_sha256"] == manifest["checkpoint_sha256"]
        ):
            print(f"model result already complete: {summary_path}")
            return
    slurm_defaults = load_slurm_defaults(Path(config["validation_slurm_config"]))
    if exclude:
        slurm_defaults["exclude"] = exclude
    cpu_defaults = load_slurm_defaults(CPU_CONFIG)
    logs = output_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    python = MOVEBENCH2_ENV / "bin/python"
    suffix = f"-{timescale}" if manifest.get("unified") else ""
    name = f"full-{Path(manifest['run_dir']).name}{suffix}"[:100]
    base_command = [
        python,
        REPO_DIR / "full_evaluate.py",
        "--run-dir",
        manifest["run_dir"],
        "--step",
        str(manifest["step"]),
        "--timescale",
        timescale,
    ]
    array = array_script(
        slurm_defaults,
        name,
        len(manifest["studies"]),
        [*base_command[:2], "model-study", *base_command[2:]],
        logs / "%A_%a.out",
    )
    aggregate = render_script(
        REPO_DIR,
        cpu_defaults,
        f"{name}-agg",
        [*base_command[:2], "model-aggregate", *base_command[2:]],
        logs / "aggregate-%j.out",
    )
    launch_pair(array, aggregate, dry_run)


def launch_model(run_dir, dry_run, timescales=None, exclude=None, step=None):
    config = json.loads((Path(run_dir) / "config.json").read_text())
    available = tuple(config.get("timescales") or (config["timescale"],))
    selected = tuple(timescales or available)
    unavailable = set(selected) - set(available)
    if unavailable:
        raise ValueError(
            f"timescales are not configured for this model: {sorted(unavailable)}"
        )
    if len(set(selected)) != len(selected):
        raise ValueError("--timescales must not contain duplicates")
    for timescale in selected:
        launch_model_timescale(
            config, run_dir, dry_run, timescale, exclude, step
        )


def main():
    args = parse_args()
    launch_model(
        args.run_dir,
        args.dry_run,
        args.timescales,
        args.exclude,
        args.step,
    )


if __name__ == "__main__":
    main()
