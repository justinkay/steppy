"""Pin once, submit one study array per horizon, then afterok aggregation."""

import argparse
from pathlib import Path

import yaml

from full_evaluate import prepare, read_manifest
from steppy.artifacts import write_json
from steppy.config import ROOT, resolve_path
from steppy.slurm import submit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--run-dir", type=Path)
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--profile", default="configs/slurm/full-evaluation.yaml")
    parser.add_argument(
        "--aggregate-profile", default="configs/slurm/full-evaluation-cpu.yaml"
    )
    parser.add_argument("--python", type=Path, default=ROOT / ".venv/bin/python")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    manifest_path = args.manifest.resolve() if args.manifest else prepare(args.run_dir)
    manifest, _ = read_manifest(manifest_path)
    profile = yaml.safe_load(resolve_path(args.profile).read_text())
    cap = profile["concurrency_per_horizon"]
    if type(cap) is not int or cap <= 0:
        raise ValueError("concurrency_per_horizon must be a positive integer")
    print(
        f'{len(manifest["horizons"])} horizons × {cap} workers = {len(manifest["horizons"]) * cap} potential concurrent GPU workers'
    )
    jobs = {}
    aggregates = []
    for horizon in manifest["horizons"]:
        directory = manifest_path.parent / "launch"
        directory.mkdir(exist_ok=True)
        command = [
            str(args.python.resolve()),
            str(ROOT / "full_evaluate.py"),
            "score",
            "--manifest",
            str(manifest_path),
            "--horizon",
            horizon,
            "--array-task",
        ]
        score_job = submit(
            command,
            args.profile,
            directory / f"score-{horizon}.slurm",
            name=f"steppy-score-{horizon}",
            log=directory / f"score-{horizon}-%A-%a.out",
            array=f'0-{len(manifest["study_order"])-1}%{cap}',
            dry_run=args.dry_run,
        )
        aggregate_job = submit(
            [
                str(args.python.resolve()),
                str(ROOT / "full_evaluate.py"),
                "aggregate",
                "--manifest",
                str(manifest_path),
                "--horizon",
                horizon,
            ],
            args.aggregate_profile,
            directory / f"aggregate-{horizon}.slurm",
            name=f"steppy-aggregate-{horizon}",
            log=directory / f"aggregate-{horizon}-%j.out",
            dependency=score_job or f"SCORE_{horizon}",
            dry_run=args.dry_run,
        )
        jobs[horizon] = {"score_array": score_job, "aggregate": aggregate_job}
        aggregates.append(aggregate_job or f"AGGREGATE_{horizon}")
    summary_job = submit(
        [
            str(args.python.resolve()),
            str(ROOT / "full_evaluate.py"),
            "summarize",
            "--manifest",
            str(manifest_path),
        ],
        args.aggregate_profile,
        directory / "summary.slurm",
        name="steppy-summary",
        log=directory / "summary-%j.out",
        dependency=":".join(aggregates),
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        write_json(
            directory / "jobs.json",
            {"horizons": jobs, "summary": summary_job, "concurrency_per_horizon": cap},
        )


if __name__ == "__main__":
    main()
