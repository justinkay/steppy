from __future__ import annotations

import argparse
import json
from pathlib import Path

from movebench.geometry import METRIC_GEOMETRY

from full_evaluate import REPO_DIR, VERSION, prepare_model
from launch_slurm import (
    MOVEBENCH2_ENV,
    load_slurm_defaults,
    render_script,
    submit_script,
)


CPU_CONFIG = REPO_DIR / "configs/slurm/full-evaluation-cpu.yaml"
MAX_PARALLEL = 16


def parse_args():
    parser = argparse.ArgumentParser(description="Launch full energy evaluation.")
    commands = parser.add_subparsers(dest="command", required=True)
    model = commands.add_parser("model")
    model.add_argument("--run-dir", type=Path, required=True)
    model.add_argument("--dry-run", action="store_true")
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


def launch_model(run_dir, dry_run):
    manifest = prepare_model(run_dir)
    output_dir = (
        Path(manifest["run_dir"])
        / "full_evaluation"
        / f"step_{manifest['step']}"
    )
    summary_path = output_dir / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        if (
            summary.get("version") == VERSION
            and summary.get("metric_geometry") == METRIC_GEOMETRY
            and summary["checkpoint_sha256"] == manifest["checkpoint_sha256"]
        ):
            print(f"model result already complete: {summary_path}")
            return
    config = json.loads((Path(manifest["run_dir"]) / "config.json").read_text())
    defaults = load_slurm_defaults(Path(config["validation_slurm_config"]))
    cpu_defaults = load_slurm_defaults(CPU_CONFIG)
    logs = output_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    python = MOVEBENCH2_ENV / "bin/python"
    name = f"full-{Path(manifest['run_dir']).name}"[:100]
    base_command = [
        python,
        REPO_DIR / "full_evaluate.py",
        "--run-dir",
        manifest["run_dir"],
        "--step",
        str(manifest["step"]),
    ]
    array = array_script(
        defaults,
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


def main():
    args = parse_args()
    launch_model(args.run_dir, args.dry_run)


if __name__ == "__main__":
    main()
