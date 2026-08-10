from __future__ import annotations

import argparse
import json
from pathlib import Path

from movebench.study import resolve_study_selection

from full_evaluate import (
    REPO_DIR,
    TIMESCALES,
    baseline_context,
    find_baseline_result,
    prepare_model,
)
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
    baseline = commands.add_parser("baselines")
    baseline.add_argument("--timescale", required=True, choices=TIMESCALES)
    baseline.add_argument("--dry-run", action="store_true")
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


def launch_baselines(timescale, dry_run):
    _, _, source_key, _ = baseline_context(timescale)
    complete = find_baseline_result(timescale, source_key)
    if complete is not None:
        print(f"baseline result already complete: {complete}")
        return
    defaults = load_slurm_defaults(CPU_CONFIG)
    logs = REPO_DIR / "runs/full_evaluation/logs"
    logs.mkdir(parents=True, exist_ok=True)
    python = MOVEBENCH2_ENV / "bin/python"
    array = array_script(
        defaults,
        f"fullbase-{timescale}",
        len(resolve_study_selection("all")),
        [
            python,
            REPO_DIR / "full_evaluate.py",
            "baseline-study",
            "--timescale",
            timescale,
        ],
        logs / f"baseline-{timescale}-%A_%a.out",
    )
    aggregate = render_script(
        REPO_DIR,
        defaults,
        f"fullbase-{timescale}-agg",
        [
            python,
            REPO_DIR / "full_evaluate.py",
            "baseline-aggregate",
            "--timescale",
            timescale,
        ],
        logs / f"baseline-{timescale}-aggregate-%j.out",
    )
    launch_pair(array, aggregate, dry_run)


def launch_model(run_dir, dry_run):
    manifest = prepare_model(run_dir)
    _, _, source_key, _ = baseline_context(manifest["timescale"])
    baseline_dir = find_baseline_result(manifest["timescale"], source_key)
    if baseline_dir is None:
        raise FileNotFoundError(
            f"full baselines are not complete for {manifest['timescale']}"
        )
    baseline = json.loads((baseline_dir / "summary.json").read_text())
    output_dir = (
        Path(manifest["run_dir"])
        / "full_evaluation"
        / f"step_{manifest['step']}"
    )
    summary_path = output_dir / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        if (
            summary["checkpoint_sha256"] == manifest["checkpoint_sha256"]
            and summary["baseline_cohort_sha256"] == baseline["cohort_sha256"]
            and summary.get("baseline_result_sha256")
            == baseline["result_sha256"]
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
    if args.command == "baselines":
        launch_baselines(args.timescale, args.dry_run)
    else:
        launch_model(args.run_dir, args.dry_run)


if __name__ == "__main__":
    main()
