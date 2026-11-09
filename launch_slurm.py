"""Submit one fresh or resumed training run using an explicit Python environment."""

import argparse
from pathlib import Path

from steppy.config import ROOT, load_config
from steppy.slurm import submit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--config")
    source.add_argument("--resume", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--profile", default="configs/slurm/beery-a100.yaml")
    parser.add_argument("--python", type=Path, default=ROOT / ".venv/bin/python")
    parser.add_argument("--validation-mode", choices=["inline", "async_slurm"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    command = [str(args.python.resolve()), str(ROOT / "train.py")]
    if args.config:
        load_config(args.config)
        if args.run_dir is None:
            parser.error("fresh training requires --run-dir")
        if args.validation_mode:
            parser.error("fresh validation mode belongs in the configuration")
        directory = args.run_dir.resolve()
        command += [
            "--config",
            str(Path(args.config).resolve()),
            "--run-dir",
            str(directory),
        ]
    else:
        directory = args.resume.resolve().parent.parent
        command += ["--resume", str(args.resume.resolve())]
        if args.validation_mode:
            command += ["--validation-mode", args.validation_mode]
    # Keep launcher outputs outside a fresh run directory; trainer creates it exclusively.
    launch_dir = directory.parent / "launches"
    launch_dir.mkdir(parents=True, exist_ok=True)
    job = submit(
        command,
        args.profile,
        launch_dir / f"{directory.name}.slurm",
        name=directory.name,
        log=launch_dir / f"{directory.name}-%j.out",
        dry_run=args.dry_run,
    )
    if job:
        print(job)


if __name__ == "__main__":
    main()
